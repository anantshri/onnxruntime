# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Keep this file high-level: one bullet per user-visible change, grouped under the
right heading. Record the blow-by-blow detail (commands, diffs, reasoning) in
`DETAILED_CHANGELOG.md` instead.

## [Unreleased]

### Added

- WebGPU short-causal-conv fusion for LFM-style hybrid models: a new
  `CausalConvWithStateFusion` (runs at optimization level 1, before EP
  partitioning) rewrites each `Transpose+Split+Mul+Concat+Conv+Slice+Mul+Slice+Transpose`
  block into two `Slice`s, two `Mul`s, and one `CausalConvWithState` call.
  The WebGPU `CausalConvWithState` kernel now honors the `state_length`
  and `state_channels_last` attributes (previously CUDA-only), preserving the
  model's carry-state shapes exactly. On the LFM2.5-350M graph all ten conv
  blocks fuse and every conv-block Transpose is eliminated.
- WebGPU `MatMulNBitsGEMV` kernel: dedicated decode-shaped (M=1..4)
  block-32 GEMV for f32/f16 activations, now for int4 **and int8** weights,
  closing the gap where small decoder projections fell through to the
  generic tile kernel. Measured on Apple GPU (Chrome 158/Metal, q4f16):
  SmolLM2-360M decode 23.0 → 47.2 tok/s median (+105%), average step time
  43 ms → 21 ms; prefill unchanged by design.
- GELU gate activation for the WebGPU `MatMulNBitsMlp` fusion (exact,
  erf-based, matching the standalone Gelu kernel), enabling Gemma/Spark-style
  Gelu-gated MLPs to fuse once their projections carry no zero points.
- WebGPU LLM chat benchmark harness (`bench/`): transformers.js-based
  prefill/decode benchmark over headless Chromium (Playwright) with
  WebGPU-over-SwiftShader for GPU-less machines, an `--ort-opt` A/B switch
  between released and locally built ORT wasm, and an interactive server for
  real-GPU runs.

### Changed

- Ported upstream performance stack for on-device LLM decode via the native
  WebGPU EP: #33712 (ArgMax/ArgMin workgroup-shared fast path), #33810 (TopK
  k=1 single-dispatch), #33628 (small-M SIMT int4 GEMV for N,K >= 4096),
  #34011 (SimplifiedLayerNormFusion on WebGPU), #34484 (LayerNorm WGSL
  template + short-row workgroup sharing), #34526 (MHA fusion to 4D BNSH /
  B=1 SBNH SDPA), #34525 (FlashAttention zero-copy BNSH KV + dense prefill).

### Fixed

- Restored the #33628 dispatch wiring and tests lost from an earlier stack
  commit; fixed two cherry-pick build breakages under clang 21 (duplicated
  shader-generator signature; `BufferManager::Download` now returns
  `[[nodiscard]]` Status).

### Deprecated

### Removed

### Security
