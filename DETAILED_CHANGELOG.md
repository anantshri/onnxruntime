# Detailed Changelog

The long-form companion to `CHANGELOG.md`. Where `CHANGELOG.md` says *what*
changed in one line, this file records *why* and *how* — enough for a future
reader to audit, reproduce, or roll back any change without re-deriving it.

Add a new entry (newest first) for every meaningful change. Use the template
below; drop sections that genuinely don't apply.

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
