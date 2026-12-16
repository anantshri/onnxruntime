# Detailed Changelog

The long-form companion to `CHANGELOG.md`. Where `CHANGELOG.md` says *what*
changed in one line, this file records *why* and *how* — enough for a future
reader to audit, reproduce, or roll back any change without re-deriving it.

Add a new entry (newest first) for every meaningful change. Use the template
below; drop sections that genuinely don't apply.

---

## 2026-12-15 — LFM2.5 / Spark-X2.6 response-time follow-ups (branch optimization-14-dec-2026)

**Summary:** Continued the WebGPU on-device chat optimization work with three
changes aimed at the LFM2.5-350M and Spark-X2.6-1.7B workloads: (1) a
short-causal-conv graph fusion that rewrites LFM2.5's ten conv blocks into a
single `CausalConvWithState` call each, (2) WebGPU kernel support for the
`state_length` / `state_channels_last` attributes those fusions need,
and (3) two MatMulNBits decode improvements — int8 support in the GEMV
kernel and an exact-GELU gate activation for the `MatMulNBitsMlp` fusion.
All changes verified on Lavapipe (software Vulkan) plus the real vendored
models; browser A/B numbers are pending a real-GPU run.

**Why:** After the 2026-12-14 stack, decode step time is dominated by
per-dispatch CPU overhead: LFM2.5 runs ~260 dispatches per generated token
(~55 µs each on an M4 Max), Spark-X2.6 ~400+. The biggest remaining
per-model dispatch sinks found by graph inspection were LFM's conv-block
elementwise soup (~9 extra dispatches per conv block) and Spark's Gelu-gated
MLP (the existing `MatMulNBitsMlpFusion` only supports SiLU) plus its q8
projections (out_proj, head gate, 131k-vocab lm_head), which the 12-14 GEMV
kernel — int4-only — could not serve.

**What changed:**
- `core/optimizer/causal_conv_with_state_fusion.{h,cc}` (new): matches
  `Transpose → Split(3×C) → Mul(gate) → Concat(past) → Conv(depthwise)
  → Slice(keep-last-L) → Mul(value) → Transpose` and emits
  `3×Slice(projection) + Mul + CausalConvWithState(ndim=1, channels_last=1,
  state_channels_last=0, state_length=S) + Mul`. The fused op computes
  exactly the last L conv positions the runtime `-L` trim Slice kept and
  re-emits the carry state with the model's original shape, so the graph's
  feed/fetch contract is unchanged. Registered at optimization **level 1**
  (before EP partitioning) and gated on the WebGPU kernel being present:
  the layout transformation applied during partitioning rewrites plain
  Convs into `com.ms.internal.nhwc.Conv`, which the pattern no longer
  matches — this ordering bit was found by tracing a session-level test.
- `contrib_ops/webgpu/bert/causal_conv_with_state.{h,cc}` +
  `causal_conv_with_state.wgsl.template`: the WebGPU kernel now honors the
  schema's `state_length` (carry history longer than the receptive field;
  convolution reads the trailing history) and `state_channels_last` (state
  layout independent of the activation layout) attributes — both previously
  CUDA-only — with the state addressing split from the activation addressing
  in the shader. `state_length=0` keeps the old behavior bit-for-bit.
- `contrib_ops/webgpu/quantization/matmul_nbits_gemv.cc`: the decode GEMV
  now also dispatches for `bits=8` block-32 weights (Spark's out_proj /
  head gate / lm_head): per-block zero points are byte-addressed (no nibble
  packing), two 16-byte blob loads per block, `unpack4xU8` dequant matching
  the generic kernel's formula; cache hint includes the bit width.
- `contrib_ops/webgpu/quantization/matmul_nbits_mlp{.h,.cc,.wgsl.template}`
  + `core/optimizer/matmul_nbits_mlp_fusion.cc`: added the `gelu` activation
  kind (`MlpActivationKind::Gelu`) using the same Abramowitz-Stegun erf the
  standalone WebGPU Gelu kernel uses, threaded through the fusion matcher
  (ONNX `Gelu`, `approximate='none'` only), the elementwise fallback program,
  and the fused decode template.
- `docs/ContribOperators.md` + schema doc strings updated for the new
  activation value and the two formerly CUDA-only attributes.

**Why not the MLP fusion on these models yet (follow-up):** graph inspection
of the fully-optimized LFM2.5/Spark-X2.6 graphs shows `MatMulNBitsMlp`
never engages for either model: `ValidateMatMulNBitsPair` requires
zero-point-free projections and both HF exports carry zero points
(`HasInput(node, 3)`), so gate/up stay as separate `MatMulNBits` calls
(LFM surfaces them as QuickGelu = 16 nodes; Spark keeps 28 exact Gelu
nodes). Teaching the `MatMulNBitsMlp` kernel (schema + WGSL decode shader)
to accept optional zero-point inputs is the natural next step and would
collapse 4 dispatches per MLP per layer on both models.

**Commands:**
- Native build: `CC=clang CXX=clang++ ./build.sh --config Release --parallel
  --use_webgpu --skip_tests --build_dir build/WebGPU --build --target
  onnxruntime_provider_test` and `--target onnxruntime_test_all` (clang 21;
  an unrelated pre-existing `offsetof` warning in
  `test/framework/ep_plugin_provider_test.cc` had to be pragma-suppressed to
  link `onnxruntime_test_all` — first time that binary is built on this
  branch).
- Tests (Lavapipe, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
  XDG_RUNTIME_DIR=/tmp/opencode/xdg`):
  - `onnxruntime_provider_test --gtest_filter='CausalConvWithStateTest.*'` →
    38 passed (incl. the new channels-last activations / channels-first
    3-position state case).
  - `onnxruntime_provider_test --gtest_filter='WebGpuMatMulNBitsTest.GEMV*'`
    → 7 passed (incl. int8 decode rows, int8 tails, int8 f16).
  - `onnxruntime_test_all --gtest_filter='*CausalConvWithStateFusion*'` →
    5 passed (pattern, session-level numeric parity on WebGPU, two
    structural negatives, real-model yield).
  - `onnxruntime_test_all --gtest_filter='*MatMulNBitsMlpFusion*'` → 21/25
    passed; the 4 failures (QLoRA numerics + Simplified-norm variants) fail
    identically without this branch's changes — software-Vulkan f16
    tolerance artifacts, one of which upstream #34011 documents as failing
    on main on other GPUs.
- Real-model yield check: new
  `GraphTransformationTests.WebGpuFusionsOnRealBenchmarkModels` loads the
  vendored models and asserts the fused graph counts (skips when
  `bench/models` is absent, so it stays hermetic).

**Verification:**
- LFM2.5-350M optimized graph (Level1+2+3, WebGPU): all ten conv blocks fuse
  (`CausalConvWithState=10`), `Conv=0`, `Transpose=0` graph-wide (the conv
  blocks previously forced two channel transposes each, ~14 MB per block at
  the 2.3k-token prefill), `Concat` 12 → 2, and the q/k norms fold into GQA
  (`SimplifiedLayerNormalization` 44 → 32) via the upstream pre-norm fusion.
- Spark-X2.6-1.7B optimized graph: 28 exact Gelu nodes remain (MLP fusion
  blocked by zero points, see above); int8 GEMV coverage verified by unit
  tests on Lavapipe.
- Browser A/B on Apple GPU: pending — `bench/ort-opt` wasm needs a rebuild
  of `ort-wasm-full.asyncify` from this branch before `bench/serve.py` A/B.

**Notes:**
- The conv fusion registers at Level1 unconditionally-for-WebGPU rather than
  behind a session option; it is graph-shape conservative (single-consumer
  checks, static state shapes, exact exporter idioms) and falls back to the
  unfused pattern on any mismatch.
- `MatMulNBitsGEMV`'s int4 numerics are unchanged from the 12-14 version (the
  shader now scales the blob base by a constant `ELEMS_PER_BLOCK=1` and the
  cache hint carries the bit width, so both the shader text and the program
  cache key differ, but the arithmetic is identical).

---

## 2026-12-14 — WebGPU LLM decode optimization stack (branch optimization-14-dec-2026)

**Summary:** Ported a seven-PR upstream performance stack for on-device LLM
inference, added a dedicated decode-shaped int4 GEMV kernel, and built a
reproducible browser benchmark. Measured on Apple GPU (Chrome 158/Metal,
q4f16): SmolLM2-360M token generation improved from 23.0 to 47.2 tok/s
median (+105%) with average step time halved (43 ms → 21 ms); prefill
unchanged as expected.

**Why:** The 3ptracer chat page (https://cyfinoid.github.io/3ptracer/chat.html)
runs three models (MiniCPM5 1B, Spark-X2.6 1.7B, SmolLM2 360M) fully
on-device through transformers.js → onnxruntime-web (native WebGPU EP).
Response latency of the smallest model was the optimization target; the same
kernels serve all three models.

**What changed:**
- `onnxruntime/core/providers/webgpu/reduction/reduction_ops.cc`, `top_k.cc`:
  upstream #33712/#33810 — ArgMax/ArgMin workgroup-shared reduction (NaN,
  ±0.0 and tie semantics preserved, fixed power-of-two reduction tree) and a
  TopK k=1 single-dispatch fast path writing values+indices. #33712 was
  re-ported by hand onto the current LogSumExp/acc_t structure (the upstream
  branch predates it).
- `onnxruntime/contrib_ops/webgpu/quantization/matmul_nbits{,_small_m_simt}.cc`
  and tests: upstream #33628 — small-M SIMT int4 kernel for N,K >= 4096
  (serves MiniCPM5/Spark-X projections).
- `onnxruntime/core/optimizer/{graph_transformer_utils,layer_norm_fusion,
  multi_head_attention_fusion}.cc`, `core/providers/webgpu/nn/layer_norm*`,
  `contrib_ops/webgpu/bert/flash_attention*`: upstream #34011, #34484,
  #34526, #34525 — SLN fusion for WebGPU, WGSL-templated LayerNorm with
  short-row workgroup sharing, MHA fusion for 4D BNSH / B=1 SBNH SDPA,
  FlashAttention zero-copy BNSH KV + dense prefill.
- `onnxruntime/contrib_ops/webgpu/quantization/matmul_nbits_gemv.{h,cc}` (new)
  plus dispatch in `matmul_nbits.cc` and gtests in
  `test/providers/webgpu/quantization/matmul_nbits_test.cc`: decode-shaped
  (per-matrix rows M=1..4) int4 block-32 GEMV, f32/f16 activations, f32
  accumulation, any N/K — the shape set that DP4A (accuracy_level == 4
  required; HF q4 exports omit the attribute) and SmallMSimt (N,K >= 4096)
  both exclude, so SmolLM2-360M's eight per-layer projections previously ran
  on the generic tile kernel.
- `test/providers/webgpu/dispatch_normalization_test.cc`,
  `core/providers/webgpu/reduction/reduction_ops.cc`: cherry-pick build
  fixes for clang 21 (see CHANGELOG Fixed).
- `bench/` (new): `chat.html` benchmark page (transformers.js 4.3.2, same
  stack as 3ptracer; 4-model catalog; prefill tok/s + per-token decode
  metrics + generated-text capture), `run_bench.py` (Playwright runner,
  headless Chromium with WebGPU-over-SwiftShader, persistent weight cache,
  `--ort-opt` A/B switch), `serve.py` (interactive real-GPU server).
  Model weights and wasm artifacts are gitignored.
- `.gitignore`: exclude `bench/models/`, `bench/ort-opt/`, `.tools/`.

**Why not JSEP:** `docs/JSEP_Deprecation.md` directs all WebGPU performance
work to the native WebGPU EP (`core/providers/webgpu/`), which is what these
kernels and the `onnxruntime-web/webgpu` artifact use.

**Commands / verification:**
- Build: `CC=clang CXX=clang++ ./build.sh --config Release --parallel
  --use_webgpu --skip_tests --build_dir build/WebGPU` (gcc 15 hits
  pre-existing `-Warray-bounds` false positives in upstream test code).
- Kernel tests (Mesa lavapipe software Vulkan):
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json XDG_RUNTIME_DIR=...
  ./onnxruntime_provider_test --gtest_filter="*WebGpu*:*WebGPU*:-*MatMul*:*NCHWc*"`
  → 1137 passed. Note: `lvp_icd.json` has no arch infix on aarch64, and
  `XDG_RUNTIME_DIR` must be set — both differ from the webgpu-local-testing
  skill's instructions. The 5 failures are all in the attention/MatMul family
  (fp16 paths on software Vulkan), matching the skill's documented
  lavapipe limitation; identical failures occur for pre-existing tests.
- Browser artifact: `./build.sh --build_wasm --use_webgpu --build
  --target onnxruntime_webassembly` (needs npm >= 10 and a JRE for the
  closure-compiler step) → `ort-wasm-full.asyncify.{wasm,mjs}`.
- Benchmark: `bench/run_bench.py` (SwiftShader A/B: flat, as expected for
  software rendering) and `bench/serve.py` on Apple GPU: decode 23.0 → 47.2
  tok/s median; A/B generated text byte-identical in q4/f32 mode (numerics
  preserved); q4f16 diverges by design (GEMV accumulates in f32).

**Notes / limitations:**
- The seven upstream PRs are open proposals (Dec 2026), not yet merged;
  lavapipe cannot validate the attention family, so those parts rest on
  in-browser coherence plus upstream CI when it runs.
- The GEMV kernel preempts DP4A for M <= 4 f32 activations on vendors where
  DP4A would fire unconditionally (documented in the header comment).
- SwiftShader exposes no `shader-f16`, so q4f16 was validated only on real
  hardware (Apple GPU, Metal).


**Summary:** One or two sentences on what changed and the user-facing effect.

**Why:** The problem, request, or constraint that prompted this. Link the issue
/ ticket / discussion if there is one.

**What changed:**
- File-by-file or component-by-component list of the edits.

**How / commands run:**
```
# exact commands executed, with the relevant output
```

**Errors encountered & resolution:** Anything that went wrong and how it was
fixed (or why it was left as-is).

**Verification:** How the change was proven to work — tests run, scanners,
manual checks, screenshots.

**Notes / follow-ups:** Design choices, trade-offs, and anything deferred.
