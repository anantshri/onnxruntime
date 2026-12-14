<p align="center"><img width="50%" src="docs/images/ONNX_Runtime_logo_dark.png" /></p>

**ONNX Runtime is a cross-platform inference and training machine-learning accelerator**.

**ONNX Runtime inference** can enable faster customer experiences and lower costs, supporting models from deep learning frameworks such as PyTorch and TensorFlow/Keras as well as classical machine learning libraries such as scikit-learn, LightGBM, XGBoost, etc. ONNX Runtime is compatible with different hardware, drivers, and operating systems, and provides optimal performance by leveraging hardware accelerators where applicable alongside graph optimizations and transforms. [Learn more &rarr;](https://www.onnxruntime.ai/docs/#onnx-runtime-for-inferencing)

**ONNX Runtime training** can accelerate the model training time on multi-node NVIDIA GPUs for transformer models with a one-line addition for existing PyTorch training scripts. [Learn more &rarr;](https://www.onnxruntime.ai/docs/#onnx-runtime-for-training)

## Get Started & Resources

* **General Information**: [onnxruntime.ai](https://onnxruntime.ai)

* **Usage documentation and tutorials**: [onnxruntime.ai/docs](https://onnxruntime.ai/docs)

* **YouTube video tutorials**: [youtube.com/@ONNXRuntime](https://www.youtube.com/@ONNXRuntime)

* [**Upcoming Release Roadmap**](https://onnxruntime.ai/roadmap)

* **Companion sample repositories**:
  - ONNX Runtime Inferencing: [microsoft/onnxruntime-inference-examples](https://github.com/microsoft/onnxruntime-inference-examples)
  - ONNX Runtime Training: [microsoft/onnxruntime-training-examples](https://github.com/microsoft/onnxruntime-training-examples)

* **Plugin EP repositories**:
  - ONNX Runtime QNN Plugin EP: [onnxruntime/onnxruntime-qnn](https://github.com/onnxruntime/onnxruntime-qnn)

## Branch `optimization-14-dec-2026`: WebGPU on-device LLM decode optimizations

This branch carries performance work targeting **on-device browser LLM
inference** through the native WebGPU execution provider — the stack used by
[3ptracer's chat page](https://cyfinoid.github.io/3ptracer/chat.html)
(transformers.js → `onnxruntime-web/webgpu`) with SmolLM2-360M, MiniCPM5-1B
and Spark-X2.6-1.7B. All WebGPU perf work follows
[`docs/JSEP_Deprecation.md`](docs/JSEP_Deprecation.md): it lives in the
native WebGPU EP (`onnxruntime/core/providers/webgpu/`,
`onnxruntime/contrib_ops/webgpu/`), not the deprecated JSEP path.

### Upstream PRs cherry-picked into this branch

These are **cherry-picks of open upstream proposals** (microsoft/onnxruntime),
not merges — the PR references below are the provenance of record; review and
land them upstream first where possible.

| Upstream PR | Title | Author | Porting notes |
|---|---|---|---|
| [microsoft/onnxruntime#33712](https://github.com/microsoft/onnxruntime/pull/33712) | [WebGPU] ArgMin/ArgMax optimizations | @xenova | Re-ported onto the current `ReduceSharedProgram` (upstream branch predates the LogSumExp/`acc_t` refactor); arg-reduce path integrated with f16 promotion and a two-output (values+indices) extension |
| [microsoft/onnxruntime#33810](https://github.com/microsoft/onnxruntime/pull/33810) | [🤗 WebGPU] TopK optimizations when k=1 | @xenova | Stacks on #33712; single arg-reduce dispatch replaces the multi-kernel bitonic sort |
| [microsoft/onnxruntime#33628](https://github.com/microsoft/onnxruntime/pull/33628) | WebGPU: Enable small-M SIMT MatMulNBits for large INT4 projections | @aciddelgado | Applied as-is (gated to N,K ≥ 4096, f16 activations) |
| [microsoft/onnxruntime#34011](https://github.com/microsoft/onnxruntime/pull/34011) | [WebGPU] Enable SimplifiedLayerNormFusion for the WebGPU EP | @dannyota | Applied as-is |
| [microsoft/onnxruntime#34484](https://github.com/microsoft/onnxruntime/pull/34484) | [WebGPU] Share workgroups between short rows in SimplifiedLayerNormalization | @kylo5aby | Applied; test file updated for `BufferManager::Download` returning `[[nodiscard]]` Status (post-#34546 API) |
| [microsoft/onnxruntime#34526](https://github.com/microsoft/onnxruntime/pull/34526) | [WebGPU] Extend MultiHeadAttentionFusion to 4D BNSH and B=1 SBNH SDPA | @divideconcept | Applied as-is |
| [microsoft/onnxruntime#34525](https://github.com/microsoft/onnxruntime/pull/34525) | [WebGPU] FlashAttention zero-copy BNSH KV and NVIDIA dense prefill optimization | @divideconcept | Applied as-is |

### Local changes on this branch

| Commit | Change |
|---|---|
| `9a5b837b6e` | The seven-PR cherry-pick stack above |
| `5995d0c255` | Benchmark harness (`bench/`) + #33628 dispatch wiring/tests recovery (swept into one commit) |
| `e16d2cfe5c` | **New kernel:** `MatMulNBitsGEMV` (`onnxruntime/contrib_ops/webgpu/quantization/matmul_nbits_gemv.{h,cc}`) — decode-shaped (per-matrix rows M=1..4) int4 block-32 GEMV with f32 accumulation and f32/f16 activations, for the shape set that DP4A (requires `accuracy_level == 4`, absent from HF q4 exports) and SmallMSimt (requires N,K ≥ 4096) both exclude. Includes its gtests, the two clang-21 port fixes (`reduction_ops.cc` duplicated signature, `dispatch_normalization_test.cc` nodiscard Status), and the fast-mode A/B result |

### Measured impact (Apple GPU, Chrome 158 / Metal, ~2–2.7k-token 3ptracer-style prompt, median of 3 runs)

| Model | Prefill (base → branch) | Decode (base → branch) | TTFT (base → branch) |
|---|---|---|---|
| SmolLM2-360M (q4f16) | 1373 → 1523 tok/s (+11%) | 23.0 → **47.2 tok/s (+105%)** | ~unchanged |
| LFM2.5-350M (q4f16) | 2822 → **4218 tok/s (+49%)** | 41.3 → 46.2 tok/s (+12%) | 823 → 534 ms (−35%) |
| MiniCPM5-1B (q4) | 431 → 531 tok/s (+23%) | 9.6 → 12.7 tok/s (**+33%**) | 4.6 → 3.7 s (−24%) |
| Spark-X2.6-1.7B (q4f16) | 440 → **1052 tok/s (+139%)** | 12.5 → 23.3 tok/s (**+86%**) | 5.9 s → 2.5 s (−58%) |

MiniCPM5 (q4 → f32 activations) isolates the GEMV kernel's contribution:
SmallMSimt requires f16 activations and DP4A is gated off by the missing
`accuracy_level`, so its +33% decode comes from the GEMV plus the
sampling/norm paths alone. Spark-X2.6's larger gains additionally include
SmallMSimt (its projections cross the N,K ≥ 4096 gate) and the FlashAttention
prefill changes.

Output correctness: q4/f32 A/B (SwiftShader) generated byte-identical text vs
released ORT; q4f16 diverges only through the GEMV's deliberate f32
accumulation and stays coherent. Per-run JSONs: `bench/results_macgpu/`.

### Reproducing

```bash
# native build with WebGPU EP (clang; gcc 15 trips pre-existing upstream false positives)
CC=clang CXX=clang++ ./build.sh --config Release --parallel --use_webgpu --skip_tests --build_dir build/WebGPU

# kernel tests on a GPU-less Linux box (Mesa lavapipe; MatMul-family excluded per
# .github/skills/webgpu-local-testing — those validate on macOS Metal)
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json XDG_RUNTIME_DIR=/tmp/xdg \
  ./build/WebGPU/Release/onnxruntime_provider_test --gtest_filter="*WebGpu*:*WebGPU*:-*MatMul*:*NCHWc*"

# browser wasm artifact with the same kernels
./build.sh --config Release --use_webgpu --build_wasm --build --target onnxruntime_webassembly --build_dir build/Wasm

# benchmark: headless (SwiftShader) or interactive (real GPU)
.venv/bin/python bench/run_bench.py --ort-opt --out bench/results.json   # headless A/B
.venv/bin/python bench/serve.py                                          # then open http://127.0.0.1:<port>/chat.html?ort=opt
```

Model weights and built wasm artifacts are gitignored (`bench/models/`,
`bench/ort-opt/`); see `logs/2026-12-14-webgpu-llm-decode-optimization.md`
and `DETAILED_CHANGELOG.md` for the full audit trail.

## Releases

The current release and past releases can be found here: https://github.com/microsoft/onnxruntime/releases.

For details on the upcoming release, including release dates, announcements, features, and guidance on submitting feature requests, please visit the release roadmap: https://onnxruntime.ai/roadmap.

## Data/Telemetry

This project may collect usage data and send it to Microsoft to help improve our products and services. See the [privacy statement](docs/Privacy.md) for more details.

## Contributions and Feedback

We welcome contributions! Please see the [contribution guidelines](CONTRIBUTING.md).

For feature requests or bug reports, please file a [GitHub Issue](https://github.com/Microsoft/onnxruntime/issues).

For general discussion or questions, please use [GitHub Discussions](https://github.com/microsoft/onnxruntime/discussions).

## Code of Conduct

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/)
or contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## License

This project is licensed under the [MIT License](LICENSE).
