# FreeMoe Draft 2 — Complete System Specification

**Status:** Draft 2 (integrated)
**Platform:** Windows 11 x64
**Languages:** C++20/23, CMake, Ninja, MSVC/Clang-cl
**GPU:** Vulkan 1.4 (AMD), optional ROCm
**Model budget:** 4 GB total
**Core constraint:** No mandatory PyTorch dependency in core

---

## 1. Vision

FreeMoe is a **self-contained model system**: weights + compute + memory + storage + knowledge + orchestration in one artifact. No external DB, no host tool execution at runtime, no company-branded base model. The final model carries no third-party brand names anywhere — weights, runtime, docs, or training pipeline.

## 2. Roles

| Role | Component | Description |
|------|-----------|-------------|
| Governor | Small standard GGUF (e.g., MiniCPM5-1B class) | Orchestrates tasks, calls allow-listed tools, proposes training jobs. Read-only. |
| Target | Sparse MoE (top-K routed experts) or dense model | Indexed by MoEFS, demand-paged, trainable/adaptable. |
| Blob store | FreeMoe Blob (FMPB) | Native tensor storage with checksums, versioning, recovery. |
| Training engine | Native C++ (tiny → transformer) | Gradients, Adam, checkpoint/resume. No PyTorch. |
| MCP server | Later (after stable APIs) | Structured tool exposure. |
| In-weights CPU | RISC-V control core + 4 matrix accelerators | Exact arithmetic, in-weights, DeltaNet RAM. |
| Knowledge store | DeltaNet-backed (Q8) | LMDB-like KV, 100 MB, Q8 quantized. |

## 3. In-Weights CPU Design

- **Control core:** RISC-V (RV32IM) — simple, exact, compact decode.
- **Math:** 4 matrix accelerator cores (systolic arrays) for parallel GEMM.
- **RAM/FS/Knowledge:** Gated DeltaNet state serves as unified memory:
  - CPU registers, PC, stack
  - In-weight filesystem (up to 512 files / ~53k tokens)
  - Knowledge store (Q8, ~100 MB budget)
  - KV cache (Q8)
- All DeltaNet state quantized to **Q8** for the knowledge/KV store (100 MB fits easily).

## 4. Memory Budget (4 GB)

| Component | Size |
|-----------|------|
| Base model (quantized Q4/Q6) | 2–3 GB |
| RISC-V control + 4 matrix cores | 0.1–0.3 GB |
| DeltaNet state (Q8: KV + knowledge + FS) | ~0.1 GB |
| MoEFS staging/cache overhead | ~0.5 GB |
| **Total** | **~4 GB** |

## 5. MoEFS Runtime (Sparse MoE Inference)

Per `MoEFS_Implementation_Specification_v0.2.md`:

- **Source of truth:** Original GGUF (read-only).
- **Sidecar index** (`model.moefs`): maps layers/experts/tensors/chunks to GGUF offsets. Bound to source fingerprint.
- **I/O:** Buffered + unbuffered overlapped I/O via IOCP. Both benchmarked.
- **Cache:** Adaptive expert-aware RAM cache with pinning, generation tracking, coalescing.
- **Vulkan:** VRAM residency manager (allocate/upload/evict), device-local, budget-enforced.
- **Execution:** Native router (authoritative), top-K, expert dispatch, quantized GEMM, KV cache.
- **Prefetch:** Speculative only, never changes outputs. History-based → lightweight predictor.
- **No dense fallback.** Sparse MoE only.

## 6. Training Pipeline

### 6.1 Data
- Tokenize with **gigatoken** (Python, GB/s) → `tokens.bin` (uint32).
- FreeMoe C++ trainer reads via `data_loader.hpp`.

### 6.2 Training
- **Native C++ trainer** (no PyTorch): tiny linear → transformer.
- Gate 5: tiny model, gradients, checkpoint/resume. ✅
- Gate 7: transformer trainer (attention backward, Adam, LR schedule). 🔄
- **Unsloth** (optional): for standard-arch checkpoints; FreeMoe native for independence.

### 6.3 Checkpointing
- Blob store (FMPB): versioned, checksummed, staging writes, recovery.
- Never overwrite last-known-good. Keep previous generation.

### 6.4 Governor
- Proposes training jobs, calls allow-listed tools (`create_training_job`, `checkpoint`, `resume_job`, `run_evaluation`).
- Enforces policy in deterministic code. No arbitrary shell/paths.

## 7. Feature: Speculative Decoding + Prefetch

- **Speculative decoding:** draft model proposes K tokens; target verifies; accept/reject. Model-level, not CPU-level.
- **Prefetch (MoEFS):** predictor prefetches likely experts; native router authoritative; never changes outputs.
- **In-weights:** 2 RISC-V cores can handle prefetch scheduling + exact calc.

## 8. Feature: In-Weight Filesystem (DeltaNet FS)

- Files stored in DeltaNet heads (8 tokens/row), up to 512 files / ~53k tokens.
- Persisted across sessions (save/load heads).
- RISC-V core accesses for storage/retrieval.

## 9. Feature: Knowledge Store (Q8 DeltaNet)

- LMDB-like KV embedded in DeltaNet state.
- Q8 quantized, ~100 MB budget.
- Used for inference retrieval and during learning.
- RISC-V can read/write during inference.

## 10. Feature: Speculative Execution

- Speculative decoding at model level (draft + verify).
- Speculative prefetch at I/O level (MoEFS).
- Both are correctness-preserving (native router authoritative).

## 11. CLI Surface

```
freemoe version
freemoe self-test
freemoe inspect-gguf --model <path>
freemoe blob-import --model <path> --out <path>
freemoe blob-verify --model <path>
freemoe model-validate --definition <path>
freemoe train --model <def> --dataset <path>
freemoe resume --checkpoint <path>
freemoe evaluate --run <path>
moefs-index   --input model.gguf --output model.moefs
moefs-inspect --model model.gguf --index model.moefs
moefs-verify  --model model.gguf --index model.moefs
moefs-bench   --model model.gguf --index model.moefs --io buffered|unbuffered
moefs-trace   --model model.gguf --index model.moefs --output routing.trace
moefs-run     --model model.gguf --index model.moefs --io buffered|unbuffered
```

## 12. Implementation Status

| Gate | Description | Status |
|------|-------------|--------|
| 0 | Repo recon + clean build | N/A (no code originally) |
| 1 | GGUF inspection | ✅ Implemented |
| 2 | Blob store + round-trip | ✅ Implemented (FMPB) |
| 3 | Inference parity | ⏳ Pending |
| 4 | Transactional recovery | ✅ (checksums, staging) |
| 5 | Tiny training + resume | ✅ (linear, checkpoint) |
| 6 | Governor + MCP tools | ⏳ Pending |
| 7 | Transformer trainer | 🔄 In progress (self-checking) |
| 8 | MoE + Vulkan | ⏳ Pending |

## 13. Built Components (Code)

- `include/moefs/` — GGUF reader, sidecar index, storage reader, cache, Vulkan residency, data loader, tiny/transformer trainer.
- `src/` — implementations.
- `tools/` — moefs-index, moefs-verify, moefs-inspect, moefs-bench, moefs-train, moefs-train-transformer.
- `llama.cpp/` (forked) — FreeMoe model arch registered.
- `scripts/tokenize_gigatoken.py` — gigatoken data prep.
- `examples/` — tiny-model.json, blank-model.json, model-2b.json.

## 14. Doxygen

All public headers use Doxygen-style comments (`///` or `/** */`). Run `doxygen Doxyfile` to generate API docs.

## 15. Definition of Done

A supported sparse MoE GGUF can be indexed, verified, opened read-only and executed through a demand-paged Windows/Vulkan runtime using either buffered or unbuffered async I/O. The paged run matches the fully resident reference within defined numerical tolerances, maintains bounded RAM/VRAM use, and produces reproducible benchmarks. The model is fully self-contained (weights + CPU + FS + knowledge + governor) with no external dependencies at runtime.

---

*End of FreeMoe Draft 2*
PYEOF