#include "moefs/cache/cache.hpp"
#include <cassert>
#include <iostream>

int main() {
    moefs::cache::AdaptiveCache c(1024);
    // insert
    assert(c.insert(1, 256, 1));
    assert(c.insert(2, 256, 1));
    assert(c.insert(3, 256, 1));
    assert(c.insert(4, 256, 1));
    // budget exceeded -> evict
    assert(c.insert(5, 256, 1)); // should evict one
    // pinned can't be evicted
    c.pin(5);
    // fill to force eviction of unpinned
    for (int i = 6; i < 20; i++) c.insert(i, 256, 1);
    // 5 should still be resident (pinned)
    auto f = c.find(5);
    assert(f.has_value());
    c.unpin(5);
    std::cout << "cache tests passed, used=" << c.used_bytes() << "/" << c.budget() << "\n";
    return 0;
}