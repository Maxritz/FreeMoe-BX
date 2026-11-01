#include "freemoe/transformer_train.hpp"
#include <iostream>
#include <vector>

int main() {
    freemoe::ttrain::Config cfg;
    cfg.vocab = 16; cfg.hidden = 16; cfg.seq = 8; cfg.lr = 3e-3f;
    freemoe::ttrain::Transformer m(cfg);
    std::cout << "self_check: " << (m.self_check() ? "PASS" : "FAIL") << "\n";
    std::vector<int> toks;
    for (int i = 0; i < 32; i++) toks.push_back(i % cfg.vocab);
    std::cout << "initial loss: " << m.forward_loss(toks) << "\n";
    for (int i = 0; i < 200; i++) {
        m.train_step(toks);
        if (i % 20 == 19) std::cout << "step " << (i+1) << " loss: " << m.forward_loss(toks) << "\n";
    }
    m.save("transformer_ckpt.bin");
    std::cout << "checkpoint saved\n";
    return 0;
}
