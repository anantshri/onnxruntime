# 2026-12-15 — LFM2.5 / Spark-X2.6 response-time follow-ups

## Goal

Keep optimizing the on-device chat workload for the two remaining models
(LFM2.5-350M, Spark-X2.6-1.7B) after the 2026-12-14 decode stack: fastest
response = TTFT (prefill) + tok/s (decode).

## Diagnosis

- Dispatch-count analysis of the fully-optimized graphs: LFM2.5 ≈ 260
  dispatches per decode step, Spark ≈ 400+. At ~55–85 µs of CPU cost per
  dispatch (JSEP → WebGPU), per-op overhead dominates both models; the GPU
  work itself is far below the memory-bandwidth bound.
- LFM2.5's ten conv blocks each ran Transpose+Split+Mul+Concat+Conv+Slice+
  Mul+Slice+Transpose (~9 dispatches, plus two full channel transposes of
  the (B, L, 3072) activation at prefill).
- Spark's MLP is Gelu-gated, but `MatMulNBitsMlpFusion` only supported SiLU
  (the kernel documents GELU as the future extension). Spark's out_proj,
  head gate and 131k-vocab lm_head are **int8** block-32 weights, which the
  12-14 `MatMulNBitsGEMV` kernel (int4-only) could not serve.
- Discovered during verification: **the `MatMulNBitsMlp` fusion never fires
  for either model** because both HF exports carry zero-point inputs on
  their projections and `ValidateMatMulNBitsPair` requires zero-point-free
  weights. This predates this branch (LFM's MLPs appear as QuickGelu=16 in
  the fully optimized graph). Teaching the kernel optional zero-point
  inputs is the recorded follow-up.

## Change

1. `CausalConvWithStateFusion` (new, `core/optimizer/`): rewrites LFM-style
   short-conv blocks into `CausalConvWithState` + three projection slices.
   Emitting the fused op needs the carry state to keep the export's shape
   (B, C, 3) for kernel 3 and to stay channels-first while activations are
   channels-last — so the WebGPU kernel learned the schema's existing
   `state_length` (trailing-history semantics, matching CUDA) and
   `state_channels_last` attributes. Registered at **Level1**: EP
   partitioning runs the layout transformation, which rewrites plain Convs
   into `internal.nhwc.Conv` before Level2 would run — a Level2-registered
   fusion never sees the pattern (found via a session-level test).
2. `MatMulNBitsGEMV`: int8 block-32 support (byte-addressed zero points,
   2×16-byte blob loads per block, `unpack4xU8` dequant identical to the
   generic kernel).
3. `MatMulNBitsMlp`: exact-GELU activation kind (erf polynomial shared with
   the standalone Gelu kernel), fusion matcher accepts ONNX `Gelu
   approximate='none'`, rejects `tanh`.

## Commands

- Build: `CC=clang CXX=clang++ ./build.sh --config Release --parallel
  --use_webgpu --skip_tests --build_dir build/WebGPU --build --target
  onnxruntime_provider_test` (and `onnxruntime_test_all`). First
  `onnxruntime_test_all` build on this branch needed a clang
  `-Winvalid-offsetof` suppression in
  `test/framework/ep_plugin_provider_test.cc` (pre-existing upstream code).
- Tests (Lavapipe): `CausalConvWithStateTest.*` 38 passed;
  `WebGpuMatMulNBitsTest.GEMV*` 7 passed;
  `*CausalConvWithStateFusion*` 5 passed;
  `*MatMulNBitsMlpFusion*` 21/25 (4 pre-existing software-Vulkan f16
  tolerance failures, unchanged by this branch — one documented upstream in
  #34011 as failing on main on other GPUs).
- Real-model yield: `WebGpuFusionsOnRealBenchmarkModels` (new, hermetic
  skip without vendored weights) — LFM2.5: `CausalConvWithState=10`,
  `Conv=0`, `Transpose=0` graph-wide, QuickGelu=16; Spark: Gelu=28 stays
  (zero-point blocker).
- Full WebGPU regression sweep: `onnxruntime_provider_test --gtest_filter=
  '*WebGpu*:*WebGPU*:-*MatMul*:*NCHWc*'` — same pass/fail set as the
  12-14 session (5 attention-family software-Vulkan failures, pre-existing).

## Verification

- Session-level numeric parity test for the conv fusion on Lavapipe
  (fused `CausalConvWithState` vs unfused Concat+Conv+Slice, tolerance
  1e-4): passes.
- Browser A/B (Apple GPU via `bench/serve.py`): **pending** — the
  `bench/ort-opt` wasm artifact must be rebuilt from this branch first
  (`./build.sh --config Release --use_webgpu --build_wasm --build --target
  onnxruntime_webassembly --build_dir build/Wasm`, then copy to
  `bench/ort-opt/` as in the 12-14 log).

## Notes

- Expected impact (dispatch arithmetic, to be confirmed by the browser A/B):
  LFM decode −30 to −40 dispatches/step (~10–15%); Spark q8 GEMVs reach the
  fast kernel (~2× per GEMV on the out_proj/lm_head path); GELU MLP fusion
  is staged behind the zero-point follow-up.
- `git stash` must not be used in this container: `.devcontainer/Dockerfile`
  and `.devcontainer/devcontainer.json` are read-only bind mounts with
  pre-existing modifications; stash/restore fails mid-way. Restore specific
  paths with `git checkout stash@{0} -- <paths>` instead.
