// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <filesystem>
#include <limits>
#include <memory>
#include <vector>

#include "core/graph/graph_utils.h"
#include "core/graph/node_attr_utils.h"
#include "core/optimizer/causal_conv_with_state_fusion.h"
#include "core/optimizer/utils.h"
#include "test/optimizer/graph_transform_test_fixture.h"
#include "test/optimizer/webgpu_fusion_test_util.h"
#include "test/unittest_util/framework_test_utils.h"
#include "test/util/include/default_providers.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

#if !defined(DISABLE_CONTRIB_OPS)

namespace {

constexpr int kBatch = 1;
constexpr int kChannels = 3;
constexpr int kKernel = 3;
constexpr int kStateLength = 3;

void SetWebGpuProvider(Node& node) {
  node.SetExecutionProviderType(kWebGpuExecutionProvider);
}

std::vector<float> MakeValues(size_t count, float scale) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = static_cast<float>(static_cast<int>((i * 7) % 13) - 6) * scale;
  }
  return values;
}

// Builds the LFM-style short-conv block:
//   mm = MatMul(A, W)                          # (B, L, 3C)
//   tr = Transpose(mm, [0,2,1])                # (B, 3C, L)
//   sp0, sp1, sp2 = Split(tr, [C, C, C], axis=1)
//   g = Mul(sp0, sp2)
//   ci = Concat(past, g, axis=2)
//   cv = Conv(ci, Wconv[C,1,K], group=C, pads=0)
//   trimmed = Slice(cv, starts=[-L runtime], ends=[INT64_MAX], axes=[2])
//   o = Mul(sp1, trimmed)
//   Y = Transpose(o, [0,2,1])                  # (B, L, C)
//   present = Slice(ci, starts=[-S], ends=[INT64_MAX], axes=[2])
// The runtime trim start is built as Unsqueeze(Mul(Gather(Shape(A), 1), -1), axes=[0]).
void BuildCausalConvWithStateBlockPattern(ModelTestBuilder& builder, int seq_len, int64_t conv_group,
                                          bool present_is_graph_output) {
  const int64_t c = kChannels;
  const int64_t s = kStateLength;
  const int64_t k = kKernel;
  const int64_t l = -1;
  (void)l;

  NodeArg* a = builder.MakeInput<float>({kBatch, seq_len, 3 * c}, -1.0f, 1.0f);
  NodeArg* proj_w = builder.MakeInitializer<float>({3 * c, 3 * c}, MakeValues(9 * c * c, 0.02f));
  NodeArg* mm = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, l, 3 * c});
  Node& projection = builder.AddNode("MatMul", {a, proj_w}, {mm});
  SetWebGpuProvider(projection);

  NodeArg* tr = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, 3 * c, l});
  Node& transpose = builder.AddNode("Transpose", {mm}, {tr});
  transpose.AddAttribute("perm", std::vector<int64_t>{0, 2, 1});
  SetWebGpuProvider(transpose);

  NodeArg* split_sizes = builder.MakeInitializer<int64_t>({3}, std::vector<int64_t>{c, c, c});
  NodeArg* sp0 = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, c, l});
  NodeArg* sp1 = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, c, l});
  NodeArg* sp2 = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, c, l});
  Node& split = builder.AddNode("Split", {tr, split_sizes}, {sp0, sp1, sp2});
  split.AddAttribute("axis", static_cast<int64_t>(1));
  SetWebGpuProvider(split);

  NodeArg* gate = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, c, l});
  Node& gate_mul = builder.AddNode("Mul", {sp0, sp2}, {gate});
  SetWebGpuProvider(gate_mul);

  NodeArg* past = builder.MakeInput<float>({kBatch, c, s}, -1.0f, 1.0f);
  NodeArg* ci = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, c, l});
  Node& concat = builder.AddNode("Concat", {past, gate}, {ci});
  concat.AddAttribute("axis", static_cast<int64_t>(2));
  SetWebGpuProvider(concat);

  NodeArg* conv_w = builder.MakeInitializer<float>({c, 1, k}, MakeValues(c * k, 0.1f));
  NodeArg* cv = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, c, l});
  NodeAttributes conv_attrs;
  utils::SetNodeAttribute(utils::MakeAttribute("kernel_shape", std::vector<int64_t>{k}), conv_attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("pads", std::vector<int64_t>{0, 0}), conv_attrs);
  utils::SetNodeAttribute(utils::MakeAttribute("group", conv_group), conv_attrs);
  Node& conv = builder.AddNode("Conv", {ci, conv_w}, {cv}, kOnnxDomain, &conv_attrs);
  SetWebGpuProvider(conv);

  // Runtime trim start: [-L]
  NodeArg* shape_out = builder.MakeIntermediate<int64_t>(std::vector<int64_t>{3});
  builder.AddNode("Shape", {a}, {shape_out});
  NodeArg* gather_index = builder.MakeInitializer<int64_t>({1}, std::vector<int64_t>{1});
  NodeArg* gather_out = builder.MakeIntermediate<int64_t>(std::vector<int64_t>{1});
  builder.AddNode("Gather", {shape_out, gather_index}, {gather_out});
  NodeArg* neg_one = builder.MakeInitializer<int64_t>({1}, std::vector<int64_t>{-1});
  NodeArg* neg_len = builder.MakeIntermediate<int64_t>(std::vector<int64_t>{1});
  builder.AddNode("Mul", {gather_out, neg_one}, {neg_len});
  NodeArg* unsqueeze_axes = builder.MakeInitializer<int64_t>({1}, std::vector<int64_t>{0});
  NodeArg* starts = builder.MakeIntermediate<int64_t>(std::vector<int64_t>{1});
  builder.AddNode("Unsqueeze", {neg_len, unsqueeze_axes}, {starts});

  NodeArg* end_max =
      builder.MakeInitializer<int64_t>({1}, std::vector<int64_t>{std::numeric_limits<int64_t>::max()});
  NodeArg* slice_axes = builder.MakeInitializer<int64_t>({1}, std::vector<int64_t>{2});

  NodeArg* trimmed = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, c, l});
  Node& trim_slice = builder.AddNode("Slice", {cv, starts, end_max, slice_axes}, {trimmed});
  SetWebGpuProvider(trim_slice);

  NodeArg* o = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, c, l});
  Node& out_mul = builder.AddNode("Mul", {sp1, trimmed}, {o});
  SetWebGpuProvider(out_mul);

  NodeArg* out_tr = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, static_cast<int64_t>(seq_len), c});
  Node& out_transpose = builder.AddNode("Transpose", {o}, {out_tr});
  out_transpose.AddAttribute("perm", std::vector<int64_t>{0, 2, 1});
  SetWebGpuProvider(out_transpose);

  // The model's final transpose feeds the out-projection, not a graph output; a scale by
  // 1.0 stands in for that consumer without changing the numerics.
  NodeArg* one = builder.MakeInitializer<float>({1}, std::vector<float>{1.0f});
  NodeArg* y = builder.MakeOutput<float>(std::vector<int64_t>{kBatch, l, c});
  Node& output_consumer = builder.AddNode("Mul", {out_tr, one}, {y});
  SetWebGpuProvider(output_consumer);

  NodeArg* present_starts = builder.MakeInitializer<int64_t>({1}, std::vector<int64_t>{-s});
  if (present_is_graph_output) {
    NodeArg* present = builder.MakeOutput<float>(std::vector<int64_t>{kBatch, c, s});
    Node& present_slice = builder.AddNode("Slice", {ci, present_starts, end_max, slice_axes}, {present});
    SetWebGpuProvider(present_slice);
  } else {
    NodeArg* present = builder.MakeIntermediate<float>(std::vector<int64_t>{kBatch, c, s});
    Node& present_slice = builder.AddNode("Slice", {ci, present_starts, end_max, slice_axes}, {present});
    SetWebGpuProvider(present_slice);
  }
}

Status CheckCausalConvWithStateFusedGraph(const Graph& graph) {
  const auto op_to_count = CountOpsInGraph(graph);
  // The fusion removes the Transpose/Split/Concat/Conv/Slice soup; the runtime trim-start
  // chain (Shape/Gather/Mul/Unsqueeze) may remain or be folded away by later passes, and
  // the value scale Mul stands in for the model's out-projection consumer, so only the
  // structural facts are asserted here.
  if (OpCount(op_to_count, "com.microsoft.CausalConvWithState") != 1 ||
      OpCount(op_to_count, "Conv") != 0 ||
      OpCount(op_to_count, "Transpose") != 0 ||
      OpCount(op_to_count, "Split") != 0 ||
      OpCount(op_to_count, "Concat") != 0) {
    std::string counts;
    for (const auto& [op, count] : op_to_count) {
      counts += " " + op + "=" + std::to_string(count);
    }
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Unexpected operator counts after CausalConvWithStateFusion:",
                           counts);
  }

  for (const auto& node : graph.Nodes()) {
    if (node.OpType() != "CausalConvWithState") {
      continue;
    }
    ORT_RETURN_IF_NOT(node.Domain() == kMSDomain, "Fused node must be in com.microsoft domain.");
    ORT_RETURN_IF_NOT(node.GetExecutionProviderType() == kWebGpuExecutionProvider,
                      "Fused node must be assigned to WebGPU EP.");
    ORT_RETURN_IF_NOT(node.InputDefs().size() == 4u, "Fused node must have input/weight/bias/past inputs.");
    ORT_RETURN_IF_NOT(node.InputDefs()[2] != nullptr && node.InputDefs()[2]->Name().empty(),
                      "Bias input must be empty when the pattern had none.");
    ORT_RETURN_IF_NOT(node.OutputDefs().size() == 2u,
                      "Fused node must expose output and present_state.");
    ORT_RETURN_IF_NOT(graph.NodeProducesGraphOutput(node),
                      "The present_state output must be a graph output.");

    struct AttrCheck {
      const char* name;
      int64_t expected;
    };
    for (const auto& check : {AttrCheck{"ndim", 1}, AttrCheck{"channels_last", 1},
                              AttrCheck{"state_channels_last", 0}, AttrCheck{"state_length", kStateLength}}) {
      const auto* attr = graph_utils::GetNodeAttribute(node, check.name);
      ORT_RETURN_IF_NOT(attr != nullptr && attr->i() == check.expected,
                        "Fused node must carry ", check.name, "=", check.expected, ".");
    }
    const auto* activation = graph_utils::GetNodeAttribute(node, "activation");
    ORT_RETURN_IF_NOT(activation != nullptr && activation->s() == "none",
                      "Fused node must carry activation='none'.");
  }

  return Status::OK();
}

Status CheckCausalConvWithStateNotFusedGraph(const Graph& graph) {
  const auto op_to_count = CountOpsInGraph(graph);
  if (OpCount(op_to_count, "com.microsoft.CausalConvWithState") != 0 ||
      OpCount(op_to_count, "Conv") != 1 ||
      OpCount(op_to_count, "Transpose") != 2 ||
      OpCount(op_to_count, "Split") != 1 ||
      OpCount(op_to_count, "Concat") != 1) {
    return ORT_MAKE_STATUS(ONNXRUNTIME, FAIL, "Expected unfused conv block pattern.");
  }
  return Status::OK();
}

std::unique_ptr<CausalConvWithStateFusion> MakeFusion() {
  return std::make_unique<CausalConvWithStateFusion>(
      InlinedHashSet<std::string_view>{kWebGpuExecutionProvider});
}

}  // namespace

// The fusion runs as a level-1 transformer in the production pipeline (before EP
// partitioning and its layout transformation); exercise it the same way here
// (graph-only, no EP device needed).
TEST_F(GraphTransformationTests, CausalConvWithStateFusionFusesShortConvBlock) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      [](ModelTestBuilder& builder) {
        BuildCausalConvWithStateBlockPattern(builder, /*seq_len=*/4, /*conv_group=*/kChannels,
                                             /*present_is_graph_output=*/true);
      },
      21,
      *logger_,
      MakeFusion(),
      TransformerLevel::Level1,
      1,
      nullptr,
      CheckCausalConvWithStateFusedGraph));
}

TEST_F(GraphTransformationTests, CausalConvWithStateFusionMatchesUnfusedWebGpuResults) {
  if (!DefaultWebGpuExecutionProvider()) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  // In production the fusion is registered at Level1 so it runs before EP partitioning
  // (whose layout transformation would rewrite the Conv). Compare a Default-level session
  // (required transformers only: the pattern stays unfused) against a Level1 session
  // (the production pipeline, which includes this fusion when the WebGPU EP has the kernel).
  std::unordered_map<std::string, int> domain_to_version;
  domain_to_version[kOnnxDomain] = 21;
  domain_to_version[kMSDomain] = 1;
  Model model("CausalConvWithStateFusionTester", false, ModelMetaData(), PathString(),
              IOnnxRuntimeOpSchemaRegistryList(), domain_to_version, {},
              DefaultLoggingManager().DefaultLogger());
  Graph& graph = model.MainGraph();
  ModelTestBuilder helper(graph);
  BuildCausalConvWithStateBlockPattern(helper, /*seq_len=*/4, /*conv_group=*/kChannels,
                                       /*present_is_graph_output=*/true);
  helper.SetGraphOutputs();
  ASSERT_STATUS_OK(model.MainGraph().Resolve());

  std::string model_data;
  model.ToProto().SerializeToString(&model_data);

  SessionOptions baseline_options;
  baseline_options.graph_optimization_level = TransformerLevel::Default;

  SessionOptions level1_options;
  level1_options.graph_optimization_level = TransformerLevel::Level1;

  auto run_model = [&](const SessionOptions& options, bool with_fusion,
                       std::vector<OrtValue>& fetches) -> std::unique_ptr<InferenceSessionWrapper> {
    std::unique_ptr<InferenceSessionWrapper> session = std::make_unique<InferenceSessionWrapper>(options,
                                                                                                 GetEnvironment());
    auto ep = DefaultWebGpuExecutionProvider();
    if (ep == nullptr) {
      // Unreachable when the test body's skip ran; return null so the caller's
      // ASSERT_NE fails loudly instead of comparing empty fetches vacuously.
      return nullptr;
    }
    EXPECT_STATUS_OK(session->RegisterExecutionProvider(std::move(ep)));
    EXPECT_STATUS_OK(session->Load(model_data.data(), static_cast<int>(model_data.size())));
    EXPECT_STATUS_OK(session->Initialize());

    RunOptions run_options;
    EXPECT_STATUS_OK(session->Run(run_options, helper.feeds_, helper.output_names_, &fetches));

    if (with_fusion) {
      EXPECT_STATUS_OK(CheckCausalConvWithStateFusedGraph(session->GetGraph()));
    }
    return session;
  };

  std::vector<OrtValue> baseline_fetches;
  std::unique_ptr<InferenceSessionWrapper> baseline_session = run_model(baseline_options,
                                                                        /*with_fusion=*/false, baseline_fetches);
  ASSERT_NE(baseline_session, nullptr);

  std::vector<OrtValue> target_fetches;
  std::unique_ptr<InferenceSessionWrapper> target_session = run_model(level1_options,
                                                                      /*with_fusion=*/true, target_fetches);
  ASSERT_NE(target_session, nullptr);

  ASSERT_EQ(baseline_fetches.size(), target_fetches.size());
  for (size_t i = 0; i < baseline_fetches.size(); ++i) {
    auto ret = CompareOrtValue(target_fetches[i], baseline_fetches[i], 1e-4f, 1e-4f, false);
    EXPECT_EQ(ret.first, COMPARE_RESULT::SUCCESS) << ret.second;
  }
}

// The present-state Slice must be a graph output: it is the model's carried-state
// contract, and the fused op replaces exactly that output.
TEST_F(GraphTransformationTests, CausalConvWithStateFusionRequiresPresentStateGraphOutput) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      [](ModelTestBuilder& builder) {
        BuildCausalConvWithStateBlockPattern(builder, /*seq_len=*/4, /*conv_group=*/kChannels,
                                             /*present_is_graph_output=*/false);
      },
      21,
      *logger_,
      MakeFusion(),
      TransformerLevel::Level1,
      1,
      nullptr,
      CheckCausalConvWithStateNotFusedGraph));
}

// Only depthwise convs map to CausalConvWithState.
TEST_F(GraphTransformationTests, CausalConvWithStateFusionRequiresDepthwiseConv) {
  ASSERT_STATUS_OK(TestGraphTransformer(
      [](ModelTestBuilder& builder) {
        BuildCausalConvWithStateBlockPattern(builder, /*seq_len=*/4, /*conv_group=*/1,
                                             /*present_is_graph_output=*/true);
      },
      21,
      *logger_,
      MakeFusion(),
      TransformerLevel::Level1,
      1,
      nullptr,
      CheckCausalConvWithStateNotFusedGraph));
}

// End-to-end fusion yield on the real benchmark models when they are vendored locally
// (bench/models, gitignored). Skips elsewhere. LFM2.5's ten short-conv blocks must each
// fuse into CausalConvWithState (replacing Concat+Conv+Slice plus both Transposes), and
// its SiLU-gated MLPs surface as QuickGelu activations.
//
// Known follow-up: neither model's MatMulNBits projections fuse into MatMulNBitsMlp yet
// (SiLU or the GELU kind this branch adds) because both exports carry zero-point inputs,
// which the MatMulNBitsMlp kernel does not accept. The projections therefore stay as
// separate MatMulNBits calls (LFM: gate/up QuickGelu; Spark: Gelu+Mul).
TEST_F(GraphTransformationTests, WebGpuFusionsOnRealBenchmarkModels) {
  const std::filesystem::path lfm_model{
      "bench/models/onnx-community/LFM2.5-350M-ONNX/resolve/main/onnx/model_q4f16.onnx"};
  const std::filesystem::path spark_model{
      "bench/models/mohdmahmodi/Spark-X2.6-1.7B-ONNX-WebGPU/resolve/main/onnx/model_q4f16.onnx"};
  if (!std::filesystem::exists(lfm_model) || !std::filesystem::exists(spark_model)) {
    GTEST_SKIP() << "Benchmark models not vendored (bench/models missing).";
  }
  auto ep = DefaultWebGpuExecutionProvider();
  if (!ep) {
    GTEST_SKIP() << "WebGPU EP unavailable in this build.";
  }

  SessionOptions session_options;
  session_options.graph_optimization_level = TransformerLevel::MaxLevel;

  {
    InferenceSessionWrapper session{session_options, GetEnvironment()};
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(DefaultWebGpuExecutionProvider()));
    ASSERT_STATUS_OK(session.Load(lfm_model));
    ASSERT_STATUS_OK(session.Initialize());
    const auto op_to_count = CountOpsInGraph(session.GetGraph());
    EXPECT_EQ(OpCount(op_to_count, "com.microsoft.CausalConvWithState"), 10) << "LFM2.5 short-conv blocks";
    EXPECT_EQ(OpCount(op_to_count, "Conv"), 0) << "LFM2.5 plain convs";
    EXPECT_EQ(OpCount(op_to_count, "Transpose"), 0) << "LFM2.5 conv-block transposes";
    EXPECT_EQ(OpCount(op_to_count, "com.microsoft.QuickGelu"), 16) << "LFM2.5 SiLU-gate activations";
    EXPECT_EQ(OpCount(op_to_count, "Sigmoid"), 0) << "LFM2.5 decomposed SiLU gone";
  }

  {
    InferenceSessionWrapper session{session_options, GetEnvironment()};
    ASSERT_STATUS_OK(session.RegisterExecutionProvider(DefaultWebGpuExecutionProvider()));
    ASSERT_STATUS_OK(session.Load(spark_model));
    ASSERT_STATUS_OK(session.Initialize());
    const auto op_to_count = CountOpsInGraph(session.GetGraph());
    int gelu_mlps = 0;
    for (const auto& node : session.GetGraph().Nodes()) {
      if (node.OpType() == "MatMulNBitsMlp") {
        const auto* activation = graph_utils::GetNodeAttribute(node, "activation");
        if (activation != nullptr && activation->s() == "gelu") {
          ++gelu_mlps;
        }
      }
    }
    // The projections keep zero points, so the MLP fusion cannot engage yet and the
    // exact Gelu nodes stay in the graph.
    EXPECT_EQ(gelu_mlps, 0) << "Spark-X2.6 MLP fusion blocked by zero points";
    EXPECT_EQ(OpCount(op_to_count, "Gelu"), 28) << "Spark-X2.6 Gelu activations";
  }
}

#endif  // !defined(DISABLE_CONTRIB_OPS)

}  // namespace test
}  // namespace onnxruntime
