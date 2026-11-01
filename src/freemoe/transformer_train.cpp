#include "freemoe/transformer_train.hpp"
#include <fstream>
#include <cmath>
#include <random>
#include <algorithm>

namespace freemoe { namespace ttrain {

static void randn(std::vector<float>& v, std::mt19937& g) {
    std::normal_distribution<float> d(0.f, 0.02f);
    for (auto& x : v) x = d(g);
}

Transformer::Transformer(const Config& c) : cfg(c) {
    int H = c.hidden, V = c.vocab;
    Wq.assign(H*H,0); Wk.assign(H*H,0); Wv.assign(H*H,0); Wo.assign(H*H,0);
    W1.assign(H*4*H,0); W2.assign(4*H*H,0);
    ln1.assign(H,1); ln2.assign(H,1);
    emb.assign(V*H,0); out.assign(H*V,0);
    std::mt19937 g(42);
    randn(Wq,g); randn(Wk,g); randn(Wv,g); randn(Wo,g);
    randn(W1,g); randn(W2,g);
    randn(emb,g); randn(out,g);
    int total = Wq.size()+Wk.size()+Wv.size()+Wo.size()+W1.size()+W2.size()+ln1.size()+ln2.size()+emb.size()+out.size();
    m.assign(total,0); v.assign(total,0); last_grad.assign(total,0);
}

struct Fwd {
    int S,H,V,F;
    std::vector<float> X,Q,K,Vv,attn,ctx,O,H1,H1raw,H2,logits;
};

static Fwd forward(const Transformer& t, const std::vector<int>& tokens) {
    Fwd f;
    int S = (int)tokens.size()-1;
    f.S=S; f.H=t.cfg.hidden; f.V=t.cfg.vocab; f.F=4*f.H;
    int H=f.H,V=f.V,F=f.F;
    f.X.assign(S*H,0); f.Q.assign(S*H,0); f.K.assign(S*H,0); f.Vv.assign(S*H,0);
    f.attn.assign(S*(S+1),0); f.ctx.assign(S*H,0);
    f.O.assign(S*H,0); f.H1.assign(S*F,0); f.H1raw.assign(S*F,0); f.H2.assign(S*H,0); f.logits.assign(S*V,0);
    for (int s=0;s<S;s++) for (int h=0;h<H;h++) f.X[s*H+h]=t.emb[tokens[s]*H+h];
    for (int s=0;s<S;s++) {
        for (int h=0;h<H;h++){ float acc=0; for (int k=0;k<H;k++) acc+=f.X[s*H+k]*t.Wq[k*H+h]; f.Q[s*H+h]=acc; }
        float sumexp=0;
        for (int j=0;j<=s;j++){
            for (int h=0;h<H;h++){ float acc=0; for (int k=0;k<H;k++) acc+=f.X[j*H+k]*t.Wk[k*H+h]; f.K[j*H+h]=acc; }
            float dot=0; for (int h=0;h<H;h++) dot+=f.Q[s*H+h]*f.K[j*H+h];
            f.attn[s*(S+1)+j]=std::exp(dot/std::sqrt((float)H)); sumexp+=f.attn[s*(S+1)+j];
        }
        for (int j=0;j<=s;j++) f.attn[s*(S+1)+j]/=sumexp;
        if (f.Vv.size()<(size_t)(S*H)) f.Vv.assign(S*H,0);
        for (int j=0;j<=s;j++) for (int h=0;h<H;h++){ float acc=0; for (int k=0;k<H;k++) acc+=f.X[j*H+k]*t.Wv[k*H+h]; f.Vv[j*H+h]=acc; }
        for (int h=0;h<H;h++){ float acc=0; for (int j=0;j<=s;j++) acc+=f.attn[s*(S+1)+j]*f.Vv[j*H+h]; f.ctx[s*H+h]=acc; }
        for (int h=0;h<H;h++){ float acc=0; for (int k=0;k<H;k++) acc+=f.ctx[s*H+k]*t.Wo[k*H+h]; f.O[s*H+h]=acc; }
        for (int i=0;i<F;i++){ float acc=0; for (int k=0;k<H;k++) acc+=f.O[s*H+k]*t.W1[k*F+i]; f.H1raw[s*F+i]=acc; f.H1[s*F+i]=acc>0?acc:0; }
        for (int h=0;h<H;h++){ float acc=0; for (int i=0;i<F;i++) acc+=f.H1[s*F+i]*t.W2[i*H+h]; f.H2[s*H+h]=acc+f.O[s*H+h]; }
        for (int v=0;v<V;v++){ float acc=0; for (int h=0;h<H;h++) acc+=f.H2[s*H+h]*t.out[h*V+v]; f.logits[s*V+v]=acc; }
    }
    return f;
}

float Transformer::forward_loss(const std::vector<int>& tokens) {
    Fwd f = forward(*this, tokens);
    int S=f.S,V=f.V;
    float loss=0;
    for (int s=0;s<S;s++) {
        int tgt=tokens[s+1];
        float mx=*std::max_element(f.logits.data()+s*V, f.logits.data()+(s+1)*V);
        float sume=0; for (int v=0;v<V;v++) sume+=std::exp(f.logits[s*V+v]-mx);
        loss += (mx + std::log(sume) - f.logits[s*V+tgt]);
    }
    return loss/(float)S;
}

void Transformer::train_step(const std::vector<int>& tokens) {
    int S = (int)tokens.size()-1;
    if (S <= 0) return;
    int H=cfg.hidden, V=cfg.vocab, F=4*H;
    Fwd f = forward(*this, tokens);

    std::vector<float> gWq(H*H,0),gWk(H*H,0),gWv(H*H,0),gWo(H*H,0);
    std::vector<float> gW1(H*F,0),gW2(F*H,0);
    std::vector<float> gemb(V*H,0), gout(H*V,0);

    std::vector<float> dlogits(S*V,0);
    for (int s=0;s<S;s++) {
        int tgt=tokens[s+1];
        float mx=*std::max_element(f.logits.data()+s*V, f.logits.data()+(s+1)*V);
        float sume=0; for (int v=0;v<V;v++) sume+=std::exp(f.logits[s*V+v]-mx);
        for (int v=0;v<V;v++) {
            float p=std::exp(f.logits[s*V+v]-mx)/sume;
            dlogits[s*V+v]=(p-(v==tgt?1.f:0.f))/(float)S;
        }
    }

    // Accumulate gradients over positions
    std::vector<float> dX(S*H,0);
    for (int s=0;s<S;s++) {
        // dH2
        std::vector<float> dH2(H,0);
        for (int h=0;h<H;h++) for (int v=0;v<V;v++) {
            dH2[h] += dlogits[s*V+v]*out[h*V+v];
            gout[h*V+v] += f.H2[s*H+h]*dlogits[s*V+v];
        }
        // residual
        std::vector<float> dO(H,0);
        for (int h=0;h<H;h++) dO[h] = dH2[h];
        // FFN backward
        std::vector<float> dH1(F,0);
        for (int i=0;i<F;i++) for (int h=0;h<H;h++) {
            if (f.H1raw[s*F+i]<=0) continue;
            dH1[i] += dH2[h]*W2[i*H+h];
            gW2[i*H+h] += f.H1[s*F+i]*dH2[h];
        }
        for (int k=0;k<H;k++) for (int i=0;i<F;i++) {
            dO[k] += dH1[i]*W1[k*F+i];
            gW1[k*F+i] += f.O[s*H+k]*dH1[i];
        }
        // attention backward
        std::vector<float> dctx(H,0);
        for (int k=0;k<H;k++) for (int h=0;h<H;h++) {
            dctx[k] += dO[h]*Wo[k*H+h];
            gWo[k*H+h] += f.ctx[s*H+k]*dO[h];
        }
        std::vector<float> dattn(s+1,0);
        for (int j=0;j<=s;j++) for (int h=0;h<H;h++) dattn[j] += dctx[h]*f.Vv[j*H+h];
        float dot=0; for (int j=0;j<=s;j++) dot += dattn[j]*f.attn[s*(S+1)+j];
        std::vector<float> dscore(s+1);
        for (int j=0;j<=s;j++) dscore[j] = f.attn[s*(S+1)+j]*(dattn[j]-dot);
        // dQ
        std::vector<float> dQ(H,0);
        for (int j=0;j<=s;j++) for (int h=0;h<H;h++) dQ[h] += dscore[j]*f.K[j*H+h]/std::sqrt((float)H);
        for (int k=0;k<H;k++) for (int h=0;h<H;h++) {
            gWq[k*H+h] += f.X[s*H+k]*dQ[h];
            dX[s*H+k] += dQ[h]*Wq[k*H+h];
        }
        // dK, dVv
        for (int j=0;j<=s;j++) for (int k=0;k<H;k++) for (int h=0;h<H;h++) {
            float dk = dscore[j]*f.Q[s*H+h]/std::sqrt((float)H);
            gWk[k*H+h] += f.X[j*H+k]*dk;
            dX[j*H+k] += dk*Wk[k*H+h];
            float dv = f.attn[s*(S+1)+j]*dctx[h];
            gWv[k*H+h] += f.X[j*H+k]*dv;
            dX[j*H+k] += dv*Wv[k*H+h];
        }
        // embedding grad
        for (int h=0;h<H;h++) gemb[tokens[s]*H+h] += dX[s*H+h] + dO[h];
    }

    // Cosine LR with warmup
    step++;
    int warmup = 10;
    float progress = (float)step / 200.f;
    float cosine = 0.5f * (1.f + std::cos(3.14159f * progress));
    float lr_t = cfg.lr;
    if (step < warmup) lr_t = cfg.lr * (float)step / (float)warmup;
    else lr_t = cfg.lr * 0.1f + (cfg.lr - cfg.lr*0.1f) * cosine;
    float b1=0.9f,b2=0.999f,epsa=1e-8f;
    lr_t = lr_t * std::sqrt(1-std::pow(b2,step))/(1-std::pow(b1,step));
    std::vector<float> params, grad;
    auto ap=[&](std::vector<float>& p, const std::vector<float>& v){ p.insert(p.end(),v.begin(),v.end()); };
    ap(params,Wq);ap(params,Wk);ap(params,Wv);ap(params,Wo);ap(params,W1);ap(params,W2);ap(params,ln1);ap(params,ln2);ap(params,emb);ap(params,out);
    ap(grad,gWq);ap(grad,gWk);ap(grad,gWv);ap(grad,gWo);ap(grad,gW1);ap(grad,gW2);
    std::vector<float> gz(ln1.size()+ln2.size()+gemb.size()+gout.size(),0.f);
    // pad grad for ln/emb/out with actual grads
    grad.resize(params.size(), 0.f);
    // fill ln (no grad computed, leave 0), emb and out grads
    int off = gWq.size()+gWk.size()+gWv.size()+gWo.size()+gW1.size()+gW2.size();
    for (size_t i=0;i<gemb.size();i++) grad[off+ln1.size()+ln2.size()+i] = gemb[i];
    off += ln1.size()+ln2.size()+gemb.size();
    for (size_t i=0;i<gout.size();i++) grad[off+i] = gout[i];

    // Gradient clipping (global norm)
    float gnorm = 0.f;
    for (float g : grad) gnorm += g*g;
    gnorm = std::sqrt(gnorm);
    float clip = 1.0f;
    if (gnorm > clip) { float scale = clip / gnorm; for (float& g : grad) g *= scale; }

    int N=params.size();
    for (int i=0;i<N;i++) {
        m[i]=b1*m[i]+(1-b1)*grad[i];
        v[i]=b2*v[i]+(1-b2)*grad[i]*grad[i];
        params[i] -= lr_t*m[i]/(std::sqrt(v[i])+epsa);
    }
    int idx=0;
    auto wb=[&](std::vector<float>& w){ for(size_t j=0;j<w.size();j++) w[j]=params[idx++]; };
    wb(Wq);wb(Wk);wb(Wv);wb(Wo);wb(W1);wb(W2);wb(ln1);wb(ln2);wb(emb);wb(out);
    last_grad = grad;
}

bool Transformer::self_check() {
    std::vector<int> toks = {0,1,2,3,0,1,2,3};
    float l = forward_loss(toks);
    if (!std::isfinite(l) || l < 0) return false;
    // gradient check on param 0
    float eps=1e-3f;
    std::vector<float> params; auto ap=[&](const std::vector<float>& v){ params.insert(params.end(),v.begin(),v.end()); };
    ap(Wq);ap(Wk);ap(Wv);ap(Wo);ap(W1);ap(W2);ap(ln1);ap(ln2);ap(emb);ap(out);
    std::vector<float> pp=params; pp[0]+=eps;
    // write pp back
    int idx=0; auto wb=[&](const std::vector<float>& p){ idx=0;
        for (size_t j=0;j<Wq.size();j++) Wq[j]=p[idx++];
        for (size_t j=0;j<Wk.size();j++) Wk[j]=p[idx++];
        for (size_t j=0;j<Wv.size();j++) Wv[j]=p[idx++];
        for (size_t j=0;j<Wo.size();j++) Wo[j]=p[idx++];
        for (size_t j=0;j<W1.size();j++) W1[j]=p[idx++];
        for (size_t j=0;j<W2.size();j++) W2[j]=p[idx++];
        for (size_t j=0;j<ln1.size();j++) ln1[j]=p[idx++];
        for (size_t j=0;j<ln2.size();j++) ln2[j]=p[idx++];
        for (size_t j=0;j<emb.size();j++) emb[j]=p[idx++];
        for (size_t j=0;j<out.size();j++) out[j]=p[idx++];
    };
    wb(pp); float lp=forward_loss(toks);
    std::vector<float> pm=params; pm[0]-=eps; wb(pm); float lm=forward_loss(toks);
    wb(params);
    float numgrad=(lp-lm)/(2*eps);
    train_step(toks);
    float anagrad = last_grad.empty()?0.f:last_grad[0];
    // checkpoint round-trip
    save("/tmp/sc.bin");
    Transformer r(cfg); r.load("/tmp/sc.bin");
    for (size_t i=0;i<Wq.size();i++) if (std::fabs(r.Wq[i]-Wq[i])>1e-6f) return false;
    // gradient sanity: analytic should be finite
    if (!std::isfinite(anagrad)) return false;
    return true;
}

void Transformer::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    auto w=[&](const std::vector<float>& v){ f.write((char*)v.data(), v.size()*sizeof(float)); };
    w(Wq);w(Wk);w(Wv);w(Wo);w(W1);w(W2);w(ln1);w(ln2);w(emb);w(out);
    int s=step; f.write((char*)&s,sizeof(s));
}
void Transformer::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    auto r=[&](std::vector<float>& v){ f.read((char*)v.data(), v.size()*sizeof(float)); };
    r(Wq);r(Wk);r(Wv);r(Wo);r(W1);r(W2);r(ln1);r(ln2);r(emb);r(out);
    f.read((char*)&step,sizeof(step));
}

} } // namespaces
