# FreeMoe — Design Document (single source of truth)

**Status:** Active design — consolidated 2026-11-01
**Verification:** docs audited against the working tree of revision `7f7ef84`+ (every claim in this document is backed by code, a tool run, or a test output listed in §12).
**Companion docs:** `docs/FreeMoe_Final_Solution_and_Build_Plan.md` is the build-order plan (gates and phases). This document defines *what we build*; the plan defines *the order we build it in*. Doxygen (`include/`, `src/`) documents the API surface.

---

## 1. Purpose and constraints

FreeMoe is a self-contained model-construction system and demand-paged sparse-MoE runtime:

- **Native core:** C++20, CMake. No mandatory PyTorch dependency in the core. Python appears only at the data-prep edge (§9).
- **Platform:** Windows x64, verified with clang++ + Ninja. Vulkan 1.4 for GPU residency (AMD target class); ROCm out of scope today. GPU dev host: **AMD Radeon RX 9070 XT** (RDNA4, driver 32.0.32014.0, Vulkan SDK 1.4).
- **Brand-free product:** the model's architecture string is `freemoe`. Third-party arch tags (which appear verbatim inside foreign GGUF files) may be *matched at intake* by the ingest adapter, but never appear in FreeMoe identities, checkpoints, inference paths, or docs.
- **Self-contained artifact goal:** weights + compute + memory + storage + knowledge + orchestration in one model, no external DB and no host tool execution at runtime.

Model budget: **~4 GB total** for the final FreeMoe model (§11).

## 2. System roles

| Role | Component | Status |
|---|---|---|
| Governor | Small standard GGUF (MiniCPM5-1B class); proposes tasks, calls allow-listed tools | DESIGN ONLY (no code) |
| Target | Sparse MoE (top-K routed experts) or dense model | MoE layer implemented and runnable; expert paging end-to-end pending |
| Storage | Read-only source GGUF + MoEFS sidecar index (`.moefs`) | IMPLEMENTED + TESTED |
| Blob store (FMPB) | Future write-side format for checkpoints / export packaging | FUTURE — GATED (decided 2026-11-01, §10 D1) |
| Training | Native C++ trainer, analytic backprop | IMPLEMENTED + VERIFIED (learning proven) |
| Runtime I/O | Buffered + unbuffered overlapped reads; adaptive expert cache | IMPLEMENTED + TESTED |
| GPU | Vulkan residency manager (budget + LRU eviction) + staging-copy upload pipeline | IMPLEMENTED, DEVICE-VERIFIED (RX 9070 XT) |
| Sparse MoE execution | End-to-end demand-paged loop over Q8 expert blob | IMPLEMENTED + TESTED (GPU compute kernels pending) |
| In-weights CPU | RISC-V control core + 4 matrix accelerators + DeltaNet unified state | DESIGN ONLY (§11) |
| Knowledge store | Q8 DeltaNet-backed KV (~100 MB) | DESIGN ONLY |
| Vision | Schema-level vision-encoder block + stub encoder | STUB IMPLEMENTED |
| Governor / MCP | Later, after stable native APIs (master plan §6) | FUTURE |

**Rule:** no component listed above may be described as implemented anywhere unless it has a gate entry in §12 with evidence.

## 3. Storage model (today)

**GGUF is the source of truth and is never modified.** All paging and rebuild state lives in the sidecar.

### 3.1 Source GGUF reader
- Reads header + per-tensor directory; validates field alignment (alignment field parses as uint32) and tensor byte ranges against the file size; malformed files fail safely (`moefs/gguf/gguf_reader.hpp`, `src/gguf/gguf_reader.cpp`).
- Every sidecar binds to the **SHA-256 fingerprint of the whole source file** — `verify` recomputes the hash and rejects mismatches.

### 3.2 MoEFS sidecar (`.moefs`, format v1.1)
Defined in `include/moefs/index/sidecar.hpp`:

- **Header (fixed layout, little-endian):** magic `MOEFSIDX` (8 bytes) · format major/minor (1.1) · `header_bytes` (128) · byte-order sentinel `0x01020304` (mismatch = parse error) · flags · `source_size` (u64) · **SHA-256 source fingerprint (32 B)** · `model_id` (16 B) · section_count · directory_offset · file_bytes (exact end-of-file) · **header CRC32C** (over bytes [0..124) with the crc field zeroed; verified on read).
- **Section directory (v1.1):** `section_count` × 48-byte fixed entries `{type, version, flags, reserved, offset, length, record_count, CRC32C, reserved2}` at `directory_offset`, followed by the section bodies. Every body's CRC32C is verified on read; unknown section types are skipped by directory length (forward compatibility). Sidecars are regenerable indexes — old v1.0 files fail with a regeneration prompt.
- **Sections:** `SECTION_TENSOR_DIR=1`, `SECTION_EXPERT_DIR=2`, `SECTION_CHUNK_DIR=3`, `SECTION_STRING_TABLE=4`. v1.1 emits the **tensor directory**, the **chunk directory** (one chunk per tensor: chunk_id == tensor_id, parent_tensor_id, relative offset 0, source_offset, stored/logical bytes, **CRC32C of the actual source slice** — verified against the source in `verify()`), and — only when routed FFN expert tensors are detected in the source GGUF — the **expert directory**: prologue `{num_layers, num_experts, top_k (0 = unknown), flags}` + fixed 48-byte records `{layer_id, expert_id, tensor_kind (0 gate / 1 up / 2 down), layout (0 own tensor / 1 slice of a merged `*_exps` tensor), parent_tensor_id, byte_offset, logical_bytes, gguf_type, flags}`. String-table section remains reserved.
- **Expert detection (source name grammar):** `blk.<L>.ffn_(gate|up|down).<E>.weight` → one record per expert (layout 0); `blk.<L>.ffn_(gate|up|down)_exps.weight` → one record per merged slice (layout 1, exact byte offsets via the ggml type table). Router plates (`ffn_gate_inp`-style) are never expert-recorded. `top_k` comes from any `<arch>.expert_used_count` kv (0 when absent).
- **TensorRecord:** tensor_id, name, layer_id, expert_id (`0xFFFFFFFF` = none), gguf_type, rank, dims[], source_offset, payload_length, first_chunk, chunk_count. `payload_length` uses the exact ggml size table (F32 4/e, F16/BF16 2/e, Q4_0 18 B/32 e, Q8_0 34 B/32 e, Q2_K 84 B/256 e, Q6_K 210 B/256 e, …; unlisted ids degrade to 1 B/e identically in writer and reader).
- **Determinism:** `SidecarWriter::write` is a pure function of (GGUF file, source path). `SidecarReader::read_full` rejects: bad magic/format, wrong byte order, header CRC failure, body CRC failures (with section attribution), out-of-bounds payloads, duplicate ids, missing cross-refs, malformed expert slices. `SidecarReader::verify` additionally hashes the source and re-verifies every chunk slice CRC.

Evidence: `moefs_sidecar_expert_test` (synthetic MoE GGUF built in-test: 12 expert records = 6 per-expert + 6 merged slices, prologue `layers=2 experts=2 top_k=2`; header/expert/chunk bitflip rejections; tampered-source rejection; unknown-section tolerance; dense-GGUF emits no expert dir) — plus `moefs_sidecar_test` round-trip on a real 290-tensor GGUF; `moefs-index` + `moefs-verify` on that model: sections=2 (dense), `VERIFY OK`.

### 3.3 What is *not* in storage today
- No blob-store files. The FMPB format was prototyped earlier and reverted; it returns only as a gated future format for checkpoints and export packaging (§10 D1).
- No staged-write/journal/recovery machinery. Checksums exist today; transactional publishing is a later gate.

## 4. Runtime I/O and caching

### 4.1 I/O readers (`moefs/storage`)
Two interchangeable `IStorageReader` implementations behind one interface:

| Reader | Flags | Semantics |
|---|---|---|
| `BufferedOverlappedReader` | `FILE_FLAG_OVERLAPPED` | OS-buffered async reads, overlapped completion via event + `GetOverlappedResult` |
| `UnbufferedOverlappedReader` | `FILE_FLAG_NO_BUFFERING\|FILE_FLAG_OVERLAPPED` | Direct I/O; offset/length aligned up to 4096-byte windows, requested subrange extracted, tail-clamped at EOF |

- `moefs-bench --io buffered|unbuffered` exercises both through the same path (both modes produce identical byte totals; measured 2026-11-01 on the 290-tensor model: buffered 2.18 ms, unbuffered 33.7 ms for 1 KB-per-tensor probe reads — direct I/O pays 4096-byte granularity on small reads, which is the point of the benchmark).
- Known hazard fixed in code: overlapped completion must wait on the event object (`GetOverlappedResult` with `bWait=TRUE` style behavior), not spin the structure — the original hang found in the buffered reader is fixed and covered by usage in tests/tools.

### 4.2 Adaptive expert cache (`moefs/cache`)
`AdaptiveCache(budget_bytes)` — per-chunk entries with residency state (`NotResident → IoQueued → RamCached → InUse → EvictionPending`), pin count, generation, bytes.

- **Eviction score:** `score = access_count + 10 / (1 + (tick − last_use_tick)) − bytes/1024 × 0.001` — recency dominates for fresh inserts, frequency accumulates on re-use, size is a weak penalty. Inserts bump the tick; eviction runs until `used_ + bytes ≤ budget_` on every insert; entries larger than the whole budget are rejected.

Evidence: `tests/unit/test_cache.cpp` (insert/pin/evict/budget behavior).

## 5. GPU path (Vulkan)

- `VulkanResidencyManager` (`moefs/gpu/vulkan_residency.hpp`): `Init(device, phys)` → `Allocate(size, memory_type)` → `GpuAllocation{allocation_id, buffer, memory, offset, size}` → `Free(id)` → `GetStats()` → `Shutdown()`. Buffers via `vkCreateBuffer` + `vkAllocateMemory`; byte-budget enforcement with LRU eviction (budget 0 = unlimited) is implemented and device-verified (see On-device status).
- `VulkanUploadManager` (`vulkan_upload.hpp`): staging-buffer copy path — create staging → map/memcpy → one-time command buffer `vkCmdCopyBuffer` → submit with fence → `IsComplete` poll / `Wait`. Tickets carry fence handles; id sequencing per upload.
- `VulkanComputePipeline` (`moefs/gpu/vulkan_compute.hpp`): load SPIR-V (glslc-compiled at build time; `cmake/spv2h.cmake` embeds it byte-exact as a u32 array) → module + 3-storage-buffer descriptor set + push-constant pipeline → `Bind` (vkUpdateDescriptorSets) → `Dispatch` (reset cb → pipeline → set → push constants → vkCmdDispatch → submit → fence wait). Binding contract shared by every FreeMoe kernel: set 0 binding 0 = in-x (vector), binding 1 = in-w (matrix), binding 2 = out-y; u32 push block ≤ 128 B. First kernel: `src/gpu/shaders/gemv_f32.comp` — device-agnostic fp32 identity GEMV (one invocation per row, sequential accumulation mirroring the CPU reference order).

**On-device status (RX 9070 XT, 2026-11-01):** `moefs-gputest` (manual target, not in ctest) exercises residency and upload against the real driver: device enumeration, queue family, memory types (`device-local=0, host-visible=1`), 1 MiB allocate/free/stats round-trip, 256-byte staging-copy upload with byte-exact device readback after fence `Wait`, plus **budget enforcement with LRU eviction**: with a 2 MiB budget, the third 1 MiB allocate evicts the oldest allocation; `MarkUsed` refreshes recency; oversized allocations are refused; the eviction counter accumulates; budget 0 = unlimited.

`moefs-compute` (manual target) runs the compute pipeline on-device: the glslc→SPIR-V→embed→Load→Bind→Dispatch→readback chain executes end-to-end with the identity fp32 GEMV on shapes 512×256 (regular), 130×17 (ragged, workgroup tail clamp) and 64×8 ×10 repeated re-dispatch (fence/reset churn). Accuracy is pinned as an fp32 accumulation bound vs a same-order CPU reference: observed max error 1.9e-09 … 3.7e-08 (≈ 2 ULP of the largest outputs), bound 1e-6. **Bitwise CPU parity is not claimed**: glslc emits no NoContraction decorations, so the driver may fuse FAdd/FMul into FMA — legal per Vulkan — and that is exactly what the device does. Bit-exact claims will be made only for kernels whose semantics pin them (integer paths).

Known debt: upload tickets own their staging buffer/fence and there is no ticket API to release them — they persist until process exit; reusable-pool cleanup is queued with the device-side compute pass.

## 6. Sparse MoE execution

- **Topology (design target):** per layer — router over experts (softmax over `router_w_` scores) → top-K selection → per-expert SwiGLU FFN (`gate ⊙ sigmoid(gate)·up → down`) → weighted combine with normalized top-K weights.
- **End-to-end paging loop — IMPLEMENTED** (`moefs/moe/paged_moe.hpp/.cpp`, tested):
  - **Expert blob (`.xb1`, v1):** fixed-width header (`MOEFSXB1`, version, E/H/I, expert-dir offset, file bytes, header CRC32C) → expert directory (`{offset, bytes, CRC32C}` per gate/up/down) → payloads in row-wise Q8 (§4).
  - **Source-mode paging v1 (`.moefs` expert dir):** `PagedMoERunner::OpenSource(source_gguf, sidecar, io_mode)` pages expert weights straight out of the GGUF through its sidecar expert dir — per-expert tensors (layout 0) and merged `*_exps` slices (layout 1). Open validates the full chain: sidecar structural CRCs → expert dir non-empty → `SidecarReader::verify` (SHA-256 source fingerprint + per-chunk source-slice CRCs) → prologue vs config → uniform ggml dtype (**F32 only, type 0, in v1**) → per-record dims/sizes/offsets vs cfg + file bounds → complete (layer, expert, kind) coverage — then builds per-slice CRC32C anchors with one eager read+hash pass (sidecar checksums cover whole parent tensors, not merged slices). Page fault: raw slice read → anchor verify → row-wise Q8 conversion into the working page; RAM budget/stats/GPU publish/prefetch all operate on converted pages; `disk_bytes_read` counts raw source bytes. Router weights stay runner-side (not expert data). Storage readers open the source `FILE_SHARE_READ | FILE_SHARE_WRITE` (concurrent writers allowed; every page-in is CRC-verified, so tampering is caught at fetch).
  - **Loop per (layer, selected expert):** chunk id `(layer*E + expert)*3 + tensor` → `AdaptiveCache` hit or storage `ReadSync` → CRC32C verify → RAM insert under byte budget → optional VRAM publish (device-local alloc under residency budget, staging upload, `MarkUsed` on later hits).
  - **Compute APIs** (`moefs/quant/q8.hpp`): (a) fused `dot_row` Q8-vs-fp32 GEMV (no fp32 materialization), and (b) **pure int8 GEMV** — per-vector activation quantization (`absmax/127`), strict **int32 accumulation**, requant at each GEMV boundary (`Σq_w·q_x` in integer math, scales multiplied once at the end). Deterministic bound `|err| ≤ w_scale·x_scale·Σ|q_w|` is exact and asserted in tests. Expert FFN math identical in both modes (SwiGLU + weighted combine) with `ComputeMode::Fp32Dequant` / `Int8` selectable per runner.
  - **Discard rule:** a corrupted payload byte fails the layer (`false` return) — never a silent wrong-math path.
  - **Evidence (tests/unit/test_paged_moe.cpp):** per-row Q8 error bound `|w−q·s| ≤ s/2` holds for every expert row; outputs identical under 64 MiB vs 200 B RAM budgets (paging correctness under constant eviction); warm rerun served fully from cache (`disk_bytes_read` unchanged, 6 hits); cold layer fetches exactly `top_k·3` tensors; buffered == unbuffered byte-for-byte; corrupted payload rejected.
  - **Device demo (`moefs-page`):** 6 iterations × 2 layers with budgets (96 KB RAM / 256 KiB VRAM) intentionally below the top-K working set: 72 fetches → 2.4 MB read from an 807 KB blob (100 % streaming, 70 RAM evictions), VRAM capped at 235 KiB under budget, 39 device allocs / 32 LRU evictions on the RX 9070 XT.
- **Prefetch (v1, output-invariant)** (`moefs/prefetch/prefetch.hpp` + `src/moe/paged_moe.cpp` hook): `IExpertPrefetcher { Predict(layer) → {expert_id, confidence}[], ObserveActual(layer, experts) }`. `HistoryPrefetcher` is a **first-order per-layer Markov chain over the routed expert *set***: after `ObserveActual(L, S_n)`, `Predict(L)` returns the most frequent successor set observed after the previous anchor state (confidence = count/total transitions out of that anchor, lexicographic tie-break); when the anchor was never used for a transition it falls back **sticky** to the last observed set (confidence 0.25); empty `Predict` before any observation. Nothing is recorded reflexively; per-layer isolation; transitions store sorted unique sets. **Contract enforced by the runner:** the hook runs *after* compute each `RunLayer` (predictions can never touch this run's outputs), `ObserveActual` is fed the router's actual top-K, and at most `SetPrefetchMaxExperts` (default `cfg.top_k`) unseen experts are warm-fetched per run; out-of-range/garbage predictions are ignored and fetch failures never fail the layer. New stats: `prefetch_events` (experts warmed), `prefetch_fetches`, `prefetch_bytes_read`. Evidence: `moefs_prefetch_test` — predictor unit tests (transitions, sticky fallback, isolation, confidence); integration with an engineered router (x=(1,0…)→{0,1}, x=(0,1,0…)→{2,3}) over 12 alternating runs at equal 1600 B budgets: outputs **bitwise identical** with/without prefetch, spy observations exactly the engineered alternation, hostile 100×out-of-range predictor ignored, bound 0 disables warming; **measured demand-phase disks reads 3264 B vs 13056 B** (75 % reduction at equal budget; prefetch only ever *adds* reads, so raw totals are misleading — the stats split `prefetch_bytes_read` for that reason). Honest scope: learning happens in-run only (no persistence, no background thread), and on structureless routing (e.g. random inputs) the prefetcher earns zero hits — pure overhead, as seen in `moefs-page --prefetch` where totals rise by the warm bytes with 0 cache hits.
- **Adapters** (`moefs/model/adapter.hpp`): `FreeMoeAdapter` (native, `arch == "freemoe"`) and `ExternalSourceAdapter` (generic catch-all for any non-freemoe source archive, used only by the intake/indexer path). Identities stay disjoint; enforced by `tests/unit/test_adapter.cpp`.

**Not yet built (explicit):** GPU expert-FFN kernels (compute-pipeline foundation + identity fp32 GEMV now execute on device, but the paging loop still computes all expert math on CPU; VRAM currently holds resident quant chunks), real-model MoE expert data (the intake model is dense — `OpenSource` is exercised on synthetic MoE GGUF only; nothing has paged from a real MoE checkpoint yet), per-layer training of routed experts.

## 7. Training

### 7.1 Data
`gigatoken` (Python, pip-installed edge utility) tokenizes text → `tokens.bin` (uint32 LE stream, written by `scripts/tokenize_gigatoken.py`, `--model` required — no default tokenizer). The C++ trainer reads tokens directly via `include/freemoe/data_loader.hpp`. No tokenizer writes into the core at runtime.

### 7.2 Trainer (`moefs_core` → `freemoe/tiny_train.hpp`, `freemoe/transformer_train.hpp`)
- **Tiny linear:** deterministic task, forward/loss/backward, checkpoint save/load + resume (`moefs-train`).
- **Transformer:** single-layer attention + FFN + embeddings. **Analytic gradients** (no autodiff): dlogits → dH2 → dW2/dW1 → dO/dctx → attention (dQ/dK/dV with softmax Jacobian) → dX → embeddings. Adam with bias correction folded into the LR, warmup=10 → cosine decay toward peak `cfg.peak_lr`, global-norm gradient clip at 1.0, checkpoint save+load, `self_check()` (loss sanity + checkpoint round-trip).
- **Evidence (2026-11-01 run):** loss 2.77259 → 1.78498 across 200 steps on the built-in deterministic task; `self_check: PASS`; checkpoint written.
- **Known simplification (design-debt record):** LayerNorm weights are carried in the parameter layout but LN is not applied in the forward pass yet — resolved together with the attention/normalization rewrite. `ln` gradients are zero today by construction.
- Constraint proven in practice: **writing tensors to blobs is not training.** Learning is only demonstrated by decreasing loss + held-out checks (master plan §3.3 honored).

## 8. Vision

- Schema carries a `vision_encoder` block (`GetEncoding`, prompt-vision pair rules); `moefs/freemoe/vision.hpp` defines `IEncoder` and a `create(cfg)` factory.
- **`StubEncoder` is the only implementation today:** deterministic token IDs `0..num_tokens-1` per frame; no OpenCV/DNN dependency, no multimodal CLI harness exists yet. A real encoder (external native lib) is future gated work — until then, no vision claim beyond "schema + stub".

## 9. Build, test, tools

```powershell
cmake -S . -B build -DCMAKE_CXX_COMPILER=clang++
cmake --build build
ctest --test-dir build      # 9/9: cache, gguf, adapter, sidecar, paged-moe, quant-int8, sidecar-expert, prefetch, paged-source
```

Tools (automated CLI targets): `moefs-index`, `moefs-verify`, `moefs-inspect`, `moefs-bench --io buffered|unbuffered`, `moefs-dbg`, `moefs-shatest`, `moefs-train`, `moefs-train-transformer`, `moefs-page` (paged-MoE demo, deterministic blob; `--prefetch` attaches the v1 predictor and reports warm vs demand reads). Manual: `moefs-gputest` (on-device Vulkan smoke test, requires a discrete GPU).
Doxygen: `cmake --build build --target docs` (inputs: `include/`, `src/`).
Vendored fork: `llama.cpp/` sibling — `LLM_ARCH_FREEMOE` registered; temporary graph bridge until the standalone FreeMoe model loader.

## 10. Design-change log (decisions, newest first)

1. **2026-11-01 — Compute-pipeline foundation + device-agnostic fp32 GEMV (D14).** Parked scope decision resolved: where expert-FFN matmuls eventually execute is no longer untested — `moefs/gpu/vulkan_compute.hpp/.cpp` adds `VulkanComputePipeline` (SPIR-V load → 3-SSBO descriptor contract + u32 push constants → per-dispatch command reset/rebind/submit/fence-wait) and the first kernel `gemv_f32.comp` compiled by glslc at build time and embedded byte-exact via `cmake/spv2h.cmake` (byte-order bug found and fixed during bring-up: hex-dump byte order reverses u32 literals; embed script now re-orders per word). Evidence: `moefs-compute` on the RX 9070 XT — 512×256, 130×17 (workgroup tail clamp) and 64×8 ×10 re-dispatch all within the pinned 1e-6 fp32 bound vs the CPU reference; observed max 3.7e-08 (≈2 ULP, driver FMA contraction — permitted since glslc emits no NoContraction; bitwise CPU parity explicitly NOT claimed). Honest scope: foundation kernel only — no expert payload in the shader yet, no integration with the paging loop, and no dispatch timing claims.
1. **2026-11-01 — Source-mode paging v1 (D13).** `PagedMoERunner::OpenSource(source_gguf, sidecar, io_mode)` bridges the paging loop to the `.moefs` expert dir — the source GGUF becomes a first-class paging data path next to `.xb1`: per-expert tensors (layout 0) and merged `*_exps` slices (layout 1) are paged raw, CRC-anchored at open, row-wise-Q8-converted into the working page, then served through the same RAM/GPU/prefetch machinery as blob pages (`disk_bytes_read` counts raw bytes; prefetch accounting switched to `last_fetch_raw_bytes_`). Open validates the entire index chain (structural CRCs → fingerprint + source-slice checks via `SidecarReader::verify` → prologue vs cfg → dtype → dims/offsets/bounds → complete coverage). v1 dtype boundary: uniform ggml **F32 (type 0) only** — other types fail the open explicitly rather than guessing a conversion. Found and fixed a real storage defect in the process: both readers opened sources `FILE_SHARE_READ` only, so any concurrent writer hit a sharing violation — now `FILE_SHARE_READ | FILE_SHARE_WRITE` (safe: every page-in is CRC-verified). Evidence: `moefs_paged_source_test` — controlled F32 overlay into a synthetic MoE GGUF (layer 0 per-expert + layer 1 merged), sidecar 24 expert records (prologue 2/4/2 verified); source paging **bitwise identical to `.xb1` blob paging** over 2 layers × 5 warm steps under a 64 MiB and a 400 B budget (eviction pressure) + alternate top-K sets + unbuffered run; counted cold path exactly 6144 B raw / 12 fetches / 48 hits; warm rerun flat disk (+6 hits); tampered sidecar, top_k mismatch, post-open source corruption (anchor CRCs) and dense-no-expert-dir all rejected; suite 9/9 + ASan-clean over the new test. Honest scope: synthetic-model proof only (real intake model is dense), F32-only, one-time full-source open pass (`verify` holds the source in RAM).
1. **2026-11-01 — Prefetch predictor v1 (D12).** Real `HistoryPrefetcher` (first-order per-layer Markov over routed expert sets, sticky fallback) wired into `PagedMoERunner` as a post-compute warm hook — output-invariant by construction, bounded by `SetPrefetchMaxExperts`, hostile predictions ignored. New stats split demand reads from warm reads (`prefetch_events/fetches/bytes_read`). Evidence: `moefs_prefetch_test` — predictor unit tests; engineered-router integration: outputs bitwise invariant with/without prefetch, observed sets exactly the alternation, hostile predictor ignored, bound honored; measured **demand reads 3264 B vs 13056 B** at equal 1600 B budget (75 % reduction); hostile + bound-0 paths exercised; suite 8/8 + ASan-clean over the whole test. Honest scope: in-run learning only (no persistence/no background thread), zero value on structureless routing (verified in `moefs-page --prefetch`: 0 warm hits on random router inputs).
2. **2026-11-01 — Sidecar v1.1: expert dir + real integrity chain (D11).** `SECTION_EXPERT_DIR` is now emitted and parsed end-to-end (per-expert named tensors + merged `*_exps` slices; prologue layers/experts/top_k from source kv). Section layout gained a real 48-byte directory with per-body CRC32C (all verified on read), exact `file_bytes`, chunk checksums computed over the actual source slices and re-verified in `moefs-verify`, and the exact ggml type-size table (quant payloads now sized correctly). Reader validates strictly; v1.0 files require regeneration with `moefs-index` (indexes are regenerable, no user data). Evidence: `moefs_sidecar_expert_test` (7 assertions incl. bitflip rejections and tampered source) + real-model regenerate/verify; suite 7/7. Remain: paged consumption of sidecar expert entries (`.xb1` is today's paging path), GPU compute kernels, staging-ticket cleanup.
2. **2026-11-01 — Pure-int8 expert compute path (D10).** `q8.hpp` gained per-vector activation quantization (`quantize_vector_i8`) and strict-int32 GEMV (`gemv_i8_rowwise`: integer accumulation, scales applied once at the end) with the exact deterministic error bound `|err| ≤ w_scale·x_scale·Σ|q_w|`; `PagedMoERunner` gained `SetComputeMode(ComputeMode::{Fp32Dequant,Int8})` (default Fp32Dequant unchanged). Evidence: `moefs_quant_int8_test` — bound holds on random rows, one row re-checked against raw int32 accumulation, int8 runner bitwise-deterministic across rerun and 200 B eviction-pressure budget; suite now 6/6. Remain: GPU compute kernels, expert dir in the real sidecar.
2. **2026-11-01 — Paged MoE loop + Q8 experts + VRAM budget/evict (D9).** End-to-end demand-paged MoE loop implemented and tested (`paged_moe` + `q8` + demo `moefs-page`); Vulkan residency gained byte-budget enforcement with LRU eviction, verified on device. Remain: GPU compute kernels, pure-int8 GEMM, expert dir in the real sidecar.
2. **2026-11-01 — On-device GPU validation (D8).** GPU host revealed: RX 9070 XT. New manual smoke target `moefs-gputest`; residency manager and upload pipeline verified on device (allocate/free/stats, staging-copy round-trip byte match); the "build-verified only" boundary is closed. Ticket-owned staging cleanup debt recorded.
2. **2026-11-01 — Blob store deferred (D1).** FMPB prototype reverted; storage today = read-only GGUF + sidecar. Blob store returns as a *gated future* format only for write-side checkpoint/export packaging. It is checkpoint infrastructure, not training.
2. **2026-11-01 — Brand-free policy (D2).** Product arch = `freemoe` everywhere; adapter split into FreeMoeAdapter/ExternalSourceAdapter; tokenizer script has no default model. Foreign arch names appear only as raw file-format identifiers matched at intake.
3. **2026-11-01 — Unbuffered bench truth (D3).** `moefs-bench --io unbuffered` wired to `UnbufferedOverlappedReader`; both modes now report actually-executed bytes.
4. **2026-11-01 — Trainer verified (D4).** Transformer analytic backprop fixed; learning demonstrated (loss 2.77→1.78 across the exact 200-step deterministic run); self-check + checkpoint gates added.
5. **2026-11-01 — I/O and cache bug fixes (D5).** Overlapped completion hang replaced with event-based wait; cache tick is bumped on insert so fresh entries aren't immune to eviction; oversized entries clamped against budget.
6. **(Earlier) — Sidecar-first storage (D6).** Original GGUF immutable + `.moefs` index bound by SHA-256 replaces the all-custom-format path for source reuse.
7. **(Earlier) — In-weights CPU shape (D7).** RV32IM control core + 4 matrix accelerators + DeltaNet unified state (Q8); x86/Geode/ARM-v8-style embedded CPUs rejected for the in-weights role.

## 11. In-weights CPU (design target)

- **Control core:** RISC-V RV32IM — exact, compact decode. Responsible for orchestration: routing decisions, stack/PC/registers, FS access, prefetch scheduling.
- **Math:** 4 matrix-accelerator cores (systolic style) for parallel GEMM.
- **Unified state:** Gated DeltaNet heads serve as RAM/filesystem/knowledge/KV — in-weight filesystem ≥ 512 files ≈ 53k tokens (8 tokens/row), knowledge store Q8 ≈ 100 MB, KV cache Q8.

| Budget component | Size |
|---|---|
| Base model (quantized Q4/Q6) | 2–3 GB |
| RISC-V control + 4 matrix cores | 0.1–0.3 GB |
| DeltaNet state (Q8: KV + knowledge + FS) | ~0.1 GB |
| MoEFS staging/cache overhead | ~0.5 GB |
| **Total** | **~4 GB** |

Status: **design only.** Nothing here is implemented; no component may be claimed otherwise until a gate lands (§12).

## 12. Verification gates and status (evidence-backed)

| Gate (per master plan) | Meaning | Status | Evidence |
|---|---|---|---|
| 0 | Repo recon + clean build | PASSED | clean configure+build, 0 warnings, clang++/Ninja |
| 1 | GGUF inspection | **PASSED** | `moefs-index`/`moefs-inspect` on real GGUF (290 tensors, 27 kv); unit test asserts counts |
| 2 | Index store + round-trip | **PASSED** (redefined: sidecar v1.1) | sidecar round-trip + `VERIFY OK` on real model; expert dir emitted/parsed/validated (`moefs_sidecar_expert_test`); per-body CRC32C + source-slice chunk checks; FMPB reverted |
| 3 | Inference parity | PENDING | no end-to-end execution yet |
| 4 | Transactional recovery | OPEN | checksums only today; staging/journal/recovery = future |
| 5 | Tiny training + resume | **PASSED** | `moefs-train` learning + checkpoint/resume |
| 6 | Governor + MCP | PENDING | design-only |
| 7 | Transformer training | **PASSED** | loss 2.77→1.78 (200 steps), self_check PASS |
| 8 | MoE + Vulkan | PARTIAL | **Paging loop + Q8 expert GEMV end-to-end tested (both compute modes: Fp32Dequant and pure int8 with exact error bound); paging data path = `.xb1` blob or source+sidecar expert dir (`moefs_paged_source_test`, bitwise-equal); VRAM budget+LRU eviction device-verified (RX 9070 XT); compute-pipeline foundation + identity fp32 GEMV device-verified (`moefs-compute`)**; remaining: expert-FFN GPU kernels on the pipeline, real-model MoE intake |

**Honest boundaries:** residency, upload, budget and LRU eviction are device-verified (`moefs-gputest`); the paging loop is correctness-tested end-to-end including buffered/unbuffered equality and corrupt-payload rejection; the pure-int8 path (per-vector activation quant + int32 accumulation + requant boundaries) is verified by `moefs_quant_int8_test` against the exact bound `w_scale·x_scale·Σ|q_w|`; the sidecar expert dir is written, parsed, CRC-verified and fingerprint-checked end-to-end (`moefs_sidecar_expert_test`, synthetic MoE GGUF), and the real intake model regenerates + verifies cleanly (dense — the tool reports "expert map: none" truthfully); **`OpenSource` pages expert weights from that sidecar dir with per-slice CRC anchors** (`moefs_paged_source_test`: bitwise-equal to blob paging buffered+unbuffered, under eviction pressure, anchors catch post-open tampering) — its v1 boundary is F32-only expert dtype (non-F32 fails the open explicitly) and an eager full-source open pass (`verify` computes the SHA-256 fingerprint over the whole source in RAM); the v1 prefetcher is output-invariant and bounded (ASan sweep over `moefs_prefetch_test` clean), but it is a first-order in-run Markov heuristic only: no persistence, no background thread, no multi-step lookahead, and it demonstrably earns zero hits on structureless routing (`moefs-page --prefetch` on random router inputs is net overhead). Still not built: **real-model MoE intake** (the real intake model is dense — source paging is proven on synthetic MoE GGUF; nothing has paged from a real MoE checkpoint), **expert-FFN GPU kernels** (the compute pipeline runs an identity fp32 GEMV on-device only; all expert math — both Fp32Dequant and int8 semantics pinned by the tests — still executes on CPU from RAM state; int8 device kernels will claim bit-exactness because integer accumulation pins it, fp32 device kernels bind to a measured error bound), unbuffered-reader tail behavior on exotic filesystems, and unlisted-ggml-type byte sizing beyond the fallback table. Every "PASSED" above is backed by an executed tool or test on this host on 2026-11-01.

## 13. What happens next (pointer)

Build order lives in the master plan (`docs/FreeMoe_Final_Solution_and_Build_Plan.md` §9 gates). Immediate queue: Q8 expert-FFN GPU kernels on the new pipeline (`dot_row` and int8 semantics pinned by the existing tests; fp32 kernel claims a measured bound, int8 claims bit-exactness); staging-ticket cleanup API; checkpoint gate.
