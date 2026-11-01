#include "moefs/model/adapter.hpp"
#include <cassert>
#include <iostream>

int main() {
    using namespace moefs::model;
    FreeMoeAdapter native;
    ExternalSourceAdapter ingest;

    // Native adapter: only the FreeMoe arch.
    assert(native.CanHandle("freemoe"));
    assert(!native.CanHandle(""));
    assert(!native.CanHandle(std::string("anything-else")));

    // Ingest adapter: generic catch-all for non-freemoe source archives.
    assert(ingest.CanHandle("some_source_arch_1"));
    assert(ingest.CanHandle(std::string("unknown-moe-format")));
    assert(!ingest.CanHandle("freemoe"));
    assert(!ingest.CanHandle(""));      // empty arch is never ingestable

    // Identities stay disjoint: ingest echoes the source arch verbatim and
    // never claims the native "freemoe" identity.
    assert(ingest.ReadIdentity("some_source_arch_1").architecture == "some_source_arch_1");
    assert(native.ReadIdentity("freemoe").architecture == "freemoe");

    // Config plumbing: no defaults fabricated silently.
    MoEConfig c = native.ReadMoEConfig(4, 8, 2, 128);
    assert(c.layer_count == 4 && c.experts_per_layer == 8 && c.routed_top_k == 2 && c.hidden_size == 128);

    // No third-party brand strings anywhere in this translation unit.
    // (Enforced by the repo-wide grep gate in CI; documented here as policy.)

    std::cout << "adapter tests passed\n";
    return 0;
}
