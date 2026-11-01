#include "freemoe/tiny_train.hpp"
#include <iostream>
#include <vector>

int main() {
    freemoe::train::TinyModel m;
    m.lr = 0.01f;
    std::vector<float> x = {-2,-1,0,1,2};
    std::vector<float> t = {-3,-1,1,3,5}; // y = 2x+1
    std::cout << "initial loss: " << m.loss_mse(x, t) << "\n";
    for (int i = 0; i < 1000; i++) m.step(x, t);
    std::cout << "after 1000 steps: loss=" << m.loss_mse(x, t) << " w=" << m.w << " b=" << m.b << "\n";
    m.save("tiny_ckpt.bin");
    std::cout << "checkpoint saved\n";
    // resume test
    freemoe::train::TinyModel m2;
    m2.load("tiny_ckpt.bin");
    std::cout << "resumed: w=" << m2.w << " b=" << m2.b << " loss=" << m2.loss_mse(x,t) << "\n";
    return 0;
}