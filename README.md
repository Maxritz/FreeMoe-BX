# FreeMoe

Native C++ model-construction system and demand-paged sparse-MoE runtime for
Windows x64. No mandatory PyTorch dependency. No third-party brand names
anywhere in the product — the model's own architecture string is `freemoe`.

## Final design (excerpt)

- **Governor:** small standard GGUF; orchestrates tasks, calls allow-listed
  tools, proposes training jobs (read-only).
- **Target:** sparse MoE — top-K routed experts with SwiGLU FFNs — or a dense
  model; indexed by MoEFS and demand-paged per expert.
- **Storage:** GGUF remains the source of truth. The MoEFS sidecar
  (`.moefs`, magic `MOEFSIDX`) binds to the source's SHA-256 fingerprint and
  carries tensor / expert / chunk records for demand paging.
- **Runtime I/O:** buffered and unbuffered overlapped I/O; adaptive expert
  cache with tick-based scoring; Vulkan residency + staging-copy upload
  pipeline; history-based prefetch interface.
- **Training:** native C++20 trainer — analytic backprop (attention, FFN,
  embeddings), Adam with bias correction, cosine LR + warmup, gradient
  clipping, checkpoint/resume; verified by learning and self-check gates.
- **Tokenizer handoff:** `gigatoken` (Python only at the edge) writes
  `tokens.bin` (uint32); the C++ trainer consumes it directly.
- **Knowledge store:** DeltaNet-backed KV, Q8-quantised, ~100 MB target.
- **In-weights CPU:** RISC-V RV32IM control core + 4 matrix accelerators +
  DeltaNet FS — arithmetic carried inside the weights, no host tool
  execution at runtime.
- **Vision:** schema-level vision-encoder block; OpenCV/DNN-backed stub
  encoder registered in the multimodal harness.

## Build (Windows x64, clang++)

```powershell
cmake -S . -B build -DCMAKE_CXX_COMPILER=clang++
cmake --build build
ctest --test-dir build
```

## Tools

- `moefs-index --input model.gguf --output model.moefs`
- `moefs-verify --model model.gguf --index model.moefs`
- `moefs-inspect --model model.gguf [--index model.moefs]`
- `moefs-bench --model model.gguf [--io buffered]`
- `moefs-train` (tiny linear model + checkpoint/resume)
- `moefs-train-transformer` (tiny transformer + self-check)
- `moefs-shatest` (SHA-256 sanity check)

## Documentation

| Document | Role |
|---|---|
| [`docs/FreeMoe_Final_Solution_and_Build_Plan.md`](docs/FreeMoe_Final_Solution_and_Build_Plan.md) | **Master build plan** — gates, phases, build order |
| [`docs/FreeMOe_DRaft-2.md`](docs/FreeMOe_DRaft-2.md) | System design spec — final architecture |
| [`docs/BLOB_FORMAT.md`](docs/BLOB_FORMAT.md) | Blob/archive format notes |
| [`docs/IMPLEMENTATION_GATES.md`](docs/IMPLEMENTATION_GATES.md) | Implementation gates |
| [`docs/RISKS_AND_BASELINES.md`](docs/RISKS_AND_BASELINES.md) | Risks and baselines |

Doxygen: `cmake --build build --target docs`
