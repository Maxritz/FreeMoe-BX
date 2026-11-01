# FreeMoe / MoEFS

Native C++ tensor storage, demand-paged sparse-MoE runtime, and training tools for Windows x64. No mandatory PyTorch dependency.

## Build (Windows, clang++)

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
- `moefs-train` (tiny linear model + checkpoint)
- `moefs-train-transformer` (tiny transformer + self-check)
- `moefs-shatest` (SHA-256 sanity check)

## Doxygen

```powershell
cmake --build build --target docs
```

## Notes

- GGUF is the source of truth; sidecar index (`.moefs`) binds to source SHA-256.
- Buffered + (planned) unbuffered overlapped I/O via IOCP.
- Vulkan 1.4 residency manager for VRAM.
- In-weights CPU design: RISC-V control core + 4 matrix accelerators + DeltaNet FS (Q8).
- See `FreeMOe_DRaft-2.md` for full specification.
