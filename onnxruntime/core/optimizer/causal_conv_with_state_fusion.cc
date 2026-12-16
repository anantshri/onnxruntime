// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/optimizer/causal_conv_with_state_fusion.h"

#include <optional>

#include "core/graph/graph_utils.h"
#include "core/graph/graph_viewer.h"
#include "core/graph/node_attr_utils.h"
#include "core/optimizer/initializer.h"
#include "core/optimizer/utils.h"

namespace onnxruntime {

namespace {

constexpr int64_t kInt64Max = std::numeric_limits<int64_t>::max();

bool IsWebGpuOrUnassigned(const Node& node) {
  const auto& ep = node.GetExecutionProviderType();
  return ep.empty() || ep == kWebGpuExecutionProvider;
}

bool HasSingleNonGraphConsumer(const Graph& graph, const Node& node) {
  return !graph.NodeProducesGraphOutput(node) && optimizer_utils::CheckOutputEdges(graph, node, 1);
}

// Reads an int64 constant initializer holding a handful of values. Returns std::nullopt
// when the argument is missing, not a constant initializer, or not rank-0/rank-1.
std::optional<std::vector<int64_t>> GetInt64Constant(const Graph& graph, const NodeArg* arg,
                                                     const logging::Logger& logger) {
  if (arg == nullptr || arg->Name().empty()) {
    return std::nullopt;
  }
  const auto* initializer = graph_utils::GetConstantInitializer(graph, arg->Name());
  if (initializer == nullptr || initializer->data_type() != ONNX_NAMESPACE::TensorProto_DataType_INT64 ||
      initializer->dims_size() > 1) {
    return std::nullopt;
  }

  std::vector<int64_t> values;
  if (initializer->has_raw_data()) {
    const size_t count = initializer->raw_data().size() / sizeof(int64_t);
    const auto* raw = reinterpret_cast<const int64_t*>(initializer->raw_data().data());
    values.assign(raw, raw + count);
  } else {
    values.assign(initializer->int64_data().begin(), initializer->int64_data().end());
  }
  if (values.empty()) {
    LOGS(logger, WARNING) << "CausalConvWithStateFusion: constant '" << arg->Name() << "' has no values.";
    return std::nullopt;
  }
  return values;
}

std::optional<int64_t> GetScalarInt64Constant(const Graph& graph, const NodeArg* arg,
                                              const logging::Logger& logger) {
  auto values = GetInt64Constant(graph, arg, logger);
  if (!values.has_value() || values->size() != 1) {
    return std::nullopt;
  }
  return values->front();
}

// Reads a static dimension, or std::nullopt when the dimension is symbolic.
std::optional<int64_t> GetStaticDim(const NodeArg& arg, size_t dim) {
  const auto* shape = arg.Shape();
  if (shape == nullptr || dim >= static_cast<size_t>(shape->dim_size()) ||
      !shape->dim(static_cast<int>(dim)).has_dim_value()) {
    return std::nullopt;
  }
  return shape->dim(static_cast<int>(dim)).dim_value();
}

bool IsChannelsFirstTranspose(const Node& node) {
  if (!graph_utils::IsSupportedOptypeVersionAndDomain(node, "Transpose", {1, 13, 21})) {
    return false;
  }
  const auto perm_it = graph_utils::GetNodeAttribute(node, "perm");
  return perm_it != nullptr && perm_it->ints_size() == 3 && perm_it->ints(0) == 0 &&
         perm_it->ints(1) == 2 && perm_it->ints(2) == 1;
}

// Slice(starts, ends=INT64_MAX, axes=[2]); when expected_start is set, starts must be
// that constant.
bool IsSupportedSliceAxesEnds(const Node& slice, Graph& graph, const logging::Logger& logger,
                              std::optional<int64_t> expected_start) {
  if (!graph_utils::IsSupportedOptypeVersionAndDomain(slice, "Slice", {1, 10, 11, 13})) {
    return false;
  }
  if (slice.InputDefs().size() < 4) {
    return false;
  }
  const auto axes = GetInt64Constant(graph, slice.InputDefs()[3], logger);
  if (!axes.has_value() || axes->size() != 1 || axes->front() != 2) {
    return false;
  }
  const auto ends = GetInt64Constant(graph, slice.InputDefs()[2], logger);
  if (!ends.has_value() || ends->size() != 1 || ends->front() != kInt64Max) {
    return false;
  }
  if (expected_start.has_value()) {
    const auto starts = GetScalarInt64Constant(graph, slice.InputDefs()[1], logger);
    if (!starts.has_value() || *starts != *expected_start) {
      return false;
    }
  }
  return true;
}

// Validates the exporter's "keep the last L positions" runtime start:
// Unsqueeze(Mul(Gather(Shape(x), 1), -1), axes=[0]). The chain is typically shared with
// other graph consumers, so this only validates — it never removes anything.
bool IsKeepLastPositionsStart(const Graph& graph, const NodeArg* starts_arg, const logging::Logger& logger) {
  if (starts_arg == nullptr || starts_arg->Name().empty()) {
    return false;
  }
  const auto* unsqueeze = graph.GetProducerNode(starts_arg->Name());
  if (unsqueeze == nullptr ||
      !graph_utils::IsSupportedOptypeVersionAndDomain(*unsqueeze, "Unsqueeze", {1, 11, 13, 21})) {
    return false;
  }
  if (unsqueeze->InputDefs().size() < 2) {
    return false;
  }

  const NodeArg* neg_len_arg = unsqueeze->InputDefs()[0];
  const auto* mul = neg_len_arg->Name().empty() ? nullptr : graph.GetProducerNode(neg_len_arg->Name());
  if (mul == nullptr || !graph_utils::IsSupportedOptypeVersionAndDomain(*mul, "Mul", {7, 13, 14})) {
    return false;
  }
  const auto neg_one = GetScalarInt64Constant(graph, mul->InputDefs()[1], logger);
  if (!neg_one.has_value() || *neg_one != -1) {
    return false;
  }

  const NodeArg* seq_len_arg = mul->InputDefs()[0];
  const auto* gather = seq_len_arg->Name().empty() ? nullptr : graph.GetProducerNode(seq_len_arg->Name());
  if (gather == nullptr || !graph_utils::IsSupportedOptypeVersionAndDomain(*gather, "Gather", {1, 11, 13})) {
    return false;
  }
  const auto gather_index = GetScalarInt64Constant(graph, gather->InputDefs()[1], logger);
  if (!gather_index.has_value() || *gather_index != 1) {
    return false;
  }

  const NodeArg* shape_src_arg = gather->InputDefs()[0];
  const auto* shape = shape_src_arg->Name().empty() ? nullptr : graph.GetProducerNode(shape_src_arg->Name());
  return shape != nullptr && graph_utils::IsSupportedOptypeVersionAndDomain(*shape, "Shape", {1, 13, 15, 21});
}

// Matches Split(tr, ...) producing exactly three equal channels-first parts.
bool IsSupportedThreeWaySplit(const Node& split, const logging::Logger& logger,
                              const Graph& graph, int64_t channels) {
  if (!graph_utils::IsSupportedOptypeVersionAndDomain(split, "Split", {1, 2, 4, 11, 13, 18})) {
    return false;
  }
  const auto axis_it = graph_utils::GetNodeAttribute(split, "axis");
  if (axis_it == nullptr || axis_it->i() != 1) {
    return false;  // the pattern splits the channel axis; Split's default axis (0) is not matched
  }
  if (split.InputDefs().size() > 1) {
    const auto splits = GetInt64Constant(graph, split.InputDefs()[1], logger);
    if (!splits.has_value() || splits->size() != 3 ||
        (*splits)[0] != channels || (*splits)[1] != channels || (*splits)[2] != channels) {
      return false;
    }
  } else {
    const auto num_it = graph_utils::GetNodeAttribute(split, "num_outputs");
    if (num_it != nullptr && num_it->i() != 3) {
      return false;
    }
  }
  return split.OutputDefs().size() == 3;
}

int SplitOutputIndex(const Node& split, const NodeArg* arg) {
  for (size_t i = 0; i < split.OutputDefs().size(); ++i) {
    if (arg != nullptr && arg->Name() == split.OutputDefs()[i]->Name()) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

// Number of graph edges consuming one specific output arg of a producer node.
size_t ArgConsumerCount(const Node& producer, int src_arg_index) {
  size_t count = 0;
  for (auto it = producer.OutputEdgesBegin(), end = producer.OutputEdgesEnd(); it != end; ++it) {
    if (it->GetSrcArgIndex() == src_arg_index) {
      ++count;
    }
  }
  return count;
}

int OutputArgIndex(const Node& producer, const NodeArg* arg) {
  for (size_t i = 0; i < producer.OutputDefs().size(); ++i) {
    if (arg != nullptr && arg->Name() == producer.OutputDefs()[i]->Name()) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

struct ConvBlockNodes {
  Node* transpose = nullptr;
  Node* split = nullptr;
  Node* gate_mul = nullptr;
  Node* concat = nullptr;
  Node* conv = nullptr;
  Node* trim_slice = nullptr;
  Node* present_slice = nullptr;
  Node* out_mul = nullptr;
  Node* out_transpose = nullptr;
  const NodeArg* past_state = nullptr;
  const NodeArg* weight = nullptr;
  const NodeArg* bias = nullptr;
  const NodeArg* projection = nullptr;  // mm: the channels-last projection output
  int64_t channels = -1;
  int64_t kernel_size = -1;
  int64_t dilation = 1;
  int64_t state_length = -1;
  int gate_a_index = -1;  // split part indices consumed by the gate mul
  int gate_b_index = -1;
  int value_index = -1;
};

// Walks the pattern outward from a depthwise Conv node. Returns std::nullopt when any
// structural or shape expectation fails; the caller logs and moves on.
std::optional<ConvBlockNodes> MatchConvBlock(Graph& graph, Node& conv, const logging::Logger& logger) {
  ConvBlockNodes nodes;
  nodes.conv = &conv;

  // Conv attributes: 1D depthwise, no padding, unit stride.
  const auto kernel_it = graph_utils::GetNodeAttribute(conv, "kernel_shape");
  if (kernel_it == nullptr || kernel_it->ints_size() != 1) {
    return std::nullopt;
  }
  nodes.kernel_size = kernel_it->ints(0);
  if (nodes.kernel_size < 2) {
    return std::nullopt;
  }
  for (const char* attr_name : {"pads", "strides"}) {
    const auto attr_it = graph_utils::GetNodeAttribute(conv, attr_name);
    if (attr_it != nullptr) {
      for (int i = 0; i < attr_it->ints_size(); ++i) {
        if (attr_it->ints(i) != 0) {
          return std::nullopt;
        }
      }
    }
  }
  const auto dilation_it = graph_utils::GetNodeAttribute(conv, "dilations");
  if (dilation_it != nullptr) {
    if (dilation_it->ints_size() != 1 || dilation_it->ints(0) < 1) {
      return std::nullopt;
    }
    nodes.dilation = dilation_it->ints(0);
  }

  if (conv.InputDefs().size() < 2) {
    return std::nullopt;
  }
  nodes.weight = conv.InputDefs()[1];
  if (conv.InputDefs().size() > 2 && !conv.InputDefs()[2]->Name().empty()) {
    nodes.bias = conv.InputDefs()[2];
  }

  const auto* weight_init = graph_utils::GetConstantInitializer(graph, nodes.weight->Name());
  if (weight_init == nullptr || weight_init->dims_size() != 3 || weight_init->dims(1) != 1) {
    return std::nullopt;
  }
  // The WebGPU CausalConvWithState kernel only accepts float/float16. Fusing any other
  // dtype would pin the block to the WebGPU EP pre-partitioning and hard-fail the
  // session, where the unfused pattern could still fall back to the CPU EP.
  const int32_t weight_elem_type = weight_init->data_type();
  if (weight_elem_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT &&
      weight_elem_type != ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) {
    return std::nullopt;
  }
  nodes.channels = weight_init->dims(0);
  if (weight_init->dims(2) != nodes.kernel_size || nodes.channels < 1) {
    return std::nullopt;
  }
  const auto group_it = graph_utils::GetNodeAttribute(conv, "group");
  if (group_it == nullptr || group_it->i() != nodes.channels) {
    return std::nullopt;  // depthwise only
  }

  // Input: Concat(past_state, gate_mul, axis=2) with exactly two consumers:
  // this Conv and the present-state Slice.
  const auto* concat = graph.GetProducerNode(conv.InputDefs()[0]->Name());
  if (concat == nullptr || !graph_utils::IsSupportedOptypeVersionAndDomain(*concat, "Concat", {1, 4, 11, 13})) {
    return std::nullopt;
  }
  const auto concat_axis_it = graph_utils::GetNodeAttribute(*concat, "axis");
  if (concat_axis_it == nullptr || concat_axis_it->i() != 2 || concat->InputDefs().size() != 2) {
    return std::nullopt;
  }
  nodes.concat = graph.GetMutableProducerNode(conv.InputDefs()[0]->Name());
  Node& concat_node = *nodes.concat;
  if (concat_node.GetOutputEdgesCount() != 2) {
    return std::nullopt;
  }

  nodes.past_state = concat->InputDefs()[0];
  const auto past_len = GetStaticDim(*nodes.past_state, 2);
  const auto past_channels = GetStaticDim(*nodes.past_state, 1);
  if (!past_len.has_value() || !past_channels.has_value() || *past_channels != nodes.channels) {
    return std::nullopt;
  }
  nodes.state_length = *past_len;
  const int64_t receptive_field = (nodes.kernel_size - 1) * nodes.dilation;
  if (nodes.state_length < receptive_field) {
    return std::nullopt;  // the kernel requires the state to cover the receptive field
  }

  // Present output: Slice(ci, starts=[-S], ends=[INT64_MAX], axes=[2]) that IS a graph output.
  for (auto it = concat_node.OutputEdgesBegin(), end = concat_node.OutputEdgesEnd(); it != end; ++it) {
    Node& consumer = *graph.GetNode(it->GetNode().Index());
    if (&consumer == &conv) {
      continue;
    }
    if (!IsSupportedSliceAxesEnds(consumer, graph, logger, -nodes.state_length)) {
      return std::nullopt;
    }
    if (!graph.NodeProducesGraphOutput(consumer) || consumer.GetOutputEdgesCount() != 0) {
      return std::nullopt;
    }
    nodes.present_slice = &consumer;
  }
  if (nodes.present_slice == nullptr) {
    return std::nullopt;
  }

  // Gate: Mul(split_out_a, split_out_b) feeding the Concat.
  const auto* gate_mul = graph.GetProducerNode(concat->InputDefs()[1]->Name());
  if (gate_mul == nullptr || !graph_utils::IsSupportedOptypeVersionAndDomain(*gate_mul, "Mul", {7, 13, 14})) {
    return std::nullopt;
  }
  if (!HasSingleNonGraphConsumer(graph, *gate_mul)) {
    return std::nullopt;
  }
  nodes.gate_mul = graph.GetMutableProducerNode(concat->InputDefs()[1]->Name());
  const NodeArg* gate_first = nodes.gate_mul->InputDefs()[0];
  const NodeArg* gate_second = nodes.gate_mul->InputDefs()[1];

  // Both gate operands come from one three-way Split over a channels-first Transpose.
  const auto* split = gate_first->Name().empty() ? nullptr : graph.GetProducerNode(gate_first->Name());
  const auto* split_of_second = gate_second->Name().empty() ? nullptr : graph.GetProducerNode(gate_second->Name());
  if (split == nullptr || split_of_second == nullptr || split_of_second->Index() != split->Index()) {
    return std::nullopt;
  }
  Node& split_node = *graph.GetMutableProducerNode(gate_first->Name());
  if (!IsSupportedThreeWaySplit(split_node, logger, graph, nodes.channels)) {
    return std::nullopt;
  }
  nodes.gate_a_index = SplitOutputIndex(split_node, gate_first);
  nodes.gate_b_index = SplitOutputIndex(split_node, gate_second);
  if (nodes.gate_a_index < 0 || nodes.gate_b_index < 0 || nodes.gate_a_index == nodes.gate_b_index) {
    return std::nullopt;
  }
  nodes.value_index = 3 - nodes.gate_a_index - nodes.gate_b_index;
  nodes.split = &split_node;
  // Each split output has exactly one consumer: two gate operands and the value path.
  if (split_node.GetOutputEdgesCount() != 3) {
    return std::nullopt;
  }

  const auto* transpose = split_node.InputDefs()[0]->Name().empty()
                              ? nullptr
                              : graph.GetProducerNode(split_node.InputDefs()[0]->Name());
  if (transpose == nullptr || !IsChannelsFirstTranspose(*transpose)) {
    return std::nullopt;
  }
  if (!HasSingleNonGraphConsumer(graph, *transpose)) {
    return std::nullopt;
  }
  nodes.transpose = graph.GetMutableProducerNode(split_node.InputDefs()[0]->Name());

  // mm: the projection output feeding the Transpose. Rank 3, single consumer, last
  // dim 3C when static.
  nodes.projection = nodes.transpose->InputDefs()[0];
  if (nodes.projection->Shape() == nullptr || nodes.projection->Shape()->dim_size() != 3) {
    return std::nullopt;
  }
  const auto mm_last_dim = GetStaticDim(*nodes.projection, 2);
  if (mm_last_dim.has_value() && *mm_last_dim != 3 * nodes.channels) {
    return std::nullopt;
  }
  const auto* projection_producer = nodes.projection->Name().empty()
                                        ? nullptr
                                        : graph.GetProducerNode(nodes.projection->Name());
  if (projection_producer == nullptr) {
    return std::nullopt;
  }
  const int projection_arg_index = OutputArgIndex(*projection_producer, nodes.projection);
  if (projection_arg_index < 0 || ArgConsumerCount(*projection_producer, projection_arg_index) != 1) {
    return std::nullopt;
  }
  // The emitted slices/gates run on WebGPU too, so the projection must share the
  // conv weight's supported dtype.
  const auto* projection_type = nodes.projection->TypeAsProto();
  if (projection_type == nullptr ||
      projection_type->tensor_type().elem_type() != weight_elem_type) {
    return std::nullopt;
  }

  // Value path: out_mul = Mul(split_out_value, trimmed) -> out_transpose -> ...
  // Value path: the consumer of the split's value output is out_mul = Mul(value, trimmed).
  Node* out_mul = nullptr;
  for (auto it = split_node.OutputEdgesBegin(), end = split_node.OutputEdgesEnd(); it != end; ++it) {
    if (it->GetSrcArgIndex() == nodes.value_index) {
      out_mul = graph.GetNode(it->GetNode().Index());
      break;
    }
  }
  if (out_mul == nullptr || !graph_utils::IsSupportedOptypeVersionAndDomain(*out_mul, "Mul", {7, 13, 14})) {
    return std::nullopt;
  }
  if (out_mul->InputDefs()[0]->Name() != split_node.OutputDefs()[nodes.value_index]->Name() &&
      out_mul->InputDefs()[1]->Name() != split_node.OutputDefs()[nodes.value_index]->Name()) {
    return std::nullopt;
  }
  if (!HasSingleNonGraphConsumer(graph, *out_mul)) {
    return std::nullopt;
  }
  nodes.out_mul = out_mul;

  // The other out_mul operand is the trim Slice's output, which in turn reads the conv
  // output: out_mul = Mul(value, Slice(cv, starts, ends=MAX, axes=[2])).
  const NodeArg* trim_arg = nodes.out_mul->InputDefs()[0]->Name() == split_node.OutputDefs()[nodes.value_index]->Name()
                                ? nodes.out_mul->InputDefs()[1]
                                : nodes.out_mul->InputDefs()[0];
  if (trim_arg->Name().empty()) {
    return std::nullopt;
  }
  const auto* trim_slice = graph.GetProducerNode(trim_arg->Name());
  if (trim_slice == nullptr || !IsSupportedSliceAxesEnds(*trim_slice, graph, logger, std::nullopt)) {
    return std::nullopt;
  }
  // The trim Slice feeds the value mul alone; the conv output must feed the trim Slice
  // alone; and neither may be a graph output (the fused op takes over both roles).
  if (!HasSingleNonGraphConsumer(graph, *trim_slice) ||
      conv.GetOutputEdgesCount() != 1 ||
      graph.NodeProducesGraphOutput(conv) ||
      graph.NodeProducesGraphOutput(*nodes.split) ||
      graph.NodeProducesGraphOutput(*nodes.concat)) {
    return std::nullopt;
  }
  if (trim_slice->InputDefs()[0]->Name().empty() ||
      trim_slice->InputDefs()[0]->Name() != conv.OutputDefs()[0]->Name()) {
    return std::nullopt;
  }
  // The trim start must be the exporter's "keep the last L positions" runtime value.
  // A session's Level1 constant folding may have already folded that chain into a
  // constant [-L]; that is equivalent (the slice keeps exactly the last L positions),
  // so accept it when the kept length is statically known.
  bool trim_start_ok = IsKeepLastPositionsStart(graph, trim_slice->InputDefs()[1], logger);
  if (!trim_start_ok) {
    const auto kept_len = GetStaticDim(*trim_slice->OutputDefs()[0], 2);
    if (kept_len.has_value()) {
      const auto starts = GetScalarInt64Constant(graph, trim_slice->InputDefs()[1], logger);
      trim_start_ok = starts.has_value() && *starts == -*kept_len;
    }
  }
  if (!trim_start_ok) {
    return std::nullopt;
  }
  // When the kept length and the gate length are both static they must agree: the fused
  // op computes exactly the last gate-length positions.
  {
    const auto kept = GetStaticDim(*trim_arg, 2);
    const auto* gate_shape = nodes.gate_mul->OutputDefs()[0]->Shape();
    if (kept.has_value() && gate_shape != nullptr && gate_shape->dim_size() == 3 &&
        gate_shape->dim(2).has_dim_value() && *kept != gate_shape->dim(2).dim_value()) {
      return std::nullopt;
    }
  }
  nodes.trim_slice = graph.GetMutableProducerNode(trim_arg->Name());

  // Final transpose back to channels-last. Its consumers are rewired to the fused path.
  // out_mul has exactly one consumer at this point, and it must be the Transpose.
  Node* out_transpose = nullptr;
  for (auto it = nodes.out_mul->OutputEdgesBegin(), end = nodes.out_mul->OutputEdgesEnd(); it != end; ++it) {
    out_transpose = graph.GetNode(it->GetNode().Index());
    break;
  }
  if (out_transpose == nullptr || !IsChannelsFirstTranspose(*out_transpose)) {
    return std::nullopt;
  }
  if (graph.NodeProducesGraphOutput(*out_transpose)) {
    return std::nullopt;
  }
  nodes.out_transpose = out_transpose;

  // Every node being fused must run on the WebGPU EP.
  for (const Node* n : {nodes.transpose, nodes.split, nodes.gate_mul, nodes.concat, nodes.conv,
                        nodes.trim_slice, nodes.present_slice, nodes.out_mul, nodes.out_transpose}) {
    if (!IsWebGpuOrUnassigned(*n)) {
      return std::nullopt;
    }
  }

  return nodes;
}

NodeArg& MakeSliceOfProjection(Graph& graph, NodeArg& projection, int64_t part_index, int64_t channels,
                               const std::string& name) {
  const std::string base = graph.GenerateNodeName("CausalConvWithStateFusion");
  auto make_const = [&](const std::string& const_name, const std::vector<int64_t>& values) {
    ONNX_NAMESPACE::TensorProto t;
    t.set_name(const_name);
    t.add_dims(static_cast<int64_t>(values.size()));
    t.set_data_type(ONNX_NAMESPACE::TensorProto_DataType_INT64);
    t.mutable_int64_data()->Add(values.begin(), values.end());
    graph.AddInitializedTensor(t);
    return &graph.GetOrCreateNodeArg(const_name, nullptr);
  };

  const auto* starts = make_const(base + name + "_starts", {part_index * channels});
  const auto* ends = make_const(base + name + "_ends", {(part_index + 1) * channels});
  const auto* axes = make_const(base + name + "_axes", {-1});
  // The slice keeps the projection's rank but narrows the last dim to one part.
  ONNX_NAMESPACE::TypeProto slice_type;
  if (const auto* projection_type = projection.TypeAsProto()) {
    slice_type = *projection_type;
    if (slice_type.has_tensor_type() && slice_type.tensor_type().shape().dim_size() > 0) {
      auto* last_dim = slice_type.mutable_tensor_type()->mutable_shape()->mutable_dim(
          slice_type.tensor_type().shape().dim_size() - 1);
      last_dim->set_dim_value(channels);
    }
  }
  NodeArg& slice_out = graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(base + name + "_out"), &slice_type);
  Node& slice = graph.AddNode(base + name, "Slice", "conv fusion projection slice",
                              {&projection, const_cast<NodeArg*>(starts), const_cast<NodeArg*>(ends),
                               const_cast<NodeArg*>(axes)},
                              {&slice_out}, nullptr, kOnnxDomain);
  slice.SetExecutionProviderType(kWebGpuExecutionProvider);
  return slice_out;
}

}  // namespace

Status CausalConvWithStateFusion::ApplyImpl(Graph& graph, bool& modified, int graph_level,
                                            const logging::Logger& logger) const {
  GraphViewer graph_viewer(graph);
  const auto& node_topology_list = graph_viewer.GetNodesInTopologicalOrder();

  for (auto node_index : node_topology_list) {
    auto* node_ptr = graph.GetNode(node_index);
    if (node_ptr == nullptr) {
      continue;
    }

    auto& node = *node_ptr;
    ORT_RETURN_IF_ERROR(Recurse(node, modified, graph_level, logger));

    if (node.OpType() != "Conv" || node.NodeType() != Node::Type::Primitive) {
      continue;
    }

    if (!IsWebGpuOrUnassigned(node)) {
      continue;
    }

    auto match = MatchConvBlock(graph, node, logger);
    if (!match.has_value()) {
      continue;
    }
    ConvBlockNodes& nodes = *match;

    LOGS(logger, VERBOSE) << "CausalConvWithStateFusion: matched conv block around '" << node.Name()
                          << "' (C=" << nodes.channels << ", K=" << nodes.kernel_size
                          << ", S=" << nodes.state_length << ")";

    // Emission: three channels-last slices of the projection replace the Transpose +
    // Split views, the fused conv replaces Concat + Conv + both Slices, and the final
    // Transpose disappears because the fused conv stays channels-last.
    NodeArg& gate_a = MakeSliceOfProjection(graph, *const_cast<NodeArg*>(nodes.projection),
                                            nodes.gate_a_index, nodes.channels, "_gate_a");
    NodeArg& gate_b = MakeSliceOfProjection(graph, *const_cast<NodeArg*>(nodes.projection),
                                            nodes.gate_b_index, nodes.channels, "_gate_b");
    NodeArg& value_view = MakeSliceOfProjection(graph, *const_cast<NodeArg*>(nodes.projection),
                                                nodes.value_index, nodes.channels, "_value");

    const std::string base = graph.GenerateNodeName("CausalConvWithStateFusion");
    NodeArg& gate_mul_out = graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(base + "_gate_mul_out"),
                                                     gate_a.TypeAsProto());
    Node& gate_mul_node = graph.AddNode(base + "_gate_mul", "Mul", "conv fusion gate mul",
                                        {&gate_a, &gate_b}, {&gate_mul_out}, nullptr, kOnnxDomain);
    gate_mul_node.SetExecutionProviderType(kWebGpuExecutionProvider);

    NodeArg& empty_arg = graph.GetOrCreateNodeArg("", nullptr);
    InlinedVector<NodeArg*> fused_inputs{&gate_mul_out,
                                         const_cast<NodeArg*>(nodes.weight),
                                         nodes.bias != nullptr ? const_cast<NodeArg*>(nodes.bias) : &empty_arg,
                                         const_cast<NodeArg*>(nodes.past_state)};

    NodeAttributes attrs;
    utils::SetNodeAttribute(utils::MakeAttribute("activation", std::string{"none"}), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("ndim", static_cast<int64_t>(1)), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("channels_last", static_cast<int64_t>(1)), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("state_channels_last", static_cast<int64_t>(0)), attrs);
    utils::SetNodeAttribute(utils::MakeAttribute("state_length", nodes.state_length), attrs);
    if (nodes.dilation != 1) {
      utils::SetNodeAttribute(utils::MakeAttribute("dilation", nodes.dilation), attrs);
    }

    // The state output reuses the present Slice's NodeArg so the graph-output identity
    // is preserved; the conv output feeds the new value Mul.
    NodeArg& fused_conv_out = graph.GetOrCreateNodeArg(graph.GenerateNodeArgName(base + "_conv_out"),
                                                       gate_a.TypeAsProto());
    NodeArg& fused_present_out = *const_cast<NodeArg*>(nodes.present_slice->OutputDefs()[0]);
    Node& fused_node = graph.AddNode(base + "_conv", "CausalConvWithState",
                                     "fused short causal convolution with carry state",
                                     fused_inputs, {&fused_conv_out, &fused_present_out}, &attrs, kMSDomain);
    fused_node.SetExecutionProviderType(kWebGpuExecutionProvider);

    // Reuse the removed out_transpose's output NodeArg as the value mul's output so the
    // consumers that pointed at the transpose keep a live, typed arg (matching how the
    // MatMulNBits fusions preserve downstream args).
    NodeArg& value_mul_out = *const_cast<NodeArg*>(nodes.out_transpose->OutputDefs()[0]);
    Node& value_mul_node = graph.AddNode(base + "_value_mul", "Mul", "conv fusion value mul",
                                         {&value_view, &fused_conv_out}, {&value_mul_out}, nullptr, kOnnxDomain);
    value_mul_node.SetExecutionProviderType(kWebGpuExecutionProvider);

    // Rewire: everything that consumed the final transpose consumes the value mul.
    const auto out_transpose_output_edges = graph_utils::GraphEdge::GetNodeOutputEdges(*nodes.out_transpose);

    // Remove the fused-away nodes, leaves first.
    for (Node* to_remove : {nodes.present_slice, nodes.trim_slice, nodes.conv, nodes.out_mul,
                            nodes.out_transpose, nodes.gate_mul, nodes.split, nodes.transpose,
                            nodes.concat}) {
      graph_utils::RemoveNodeOutputEdges(graph, *to_remove);
      graph.RemoveNode(to_remove->Index());
    }

    for (const auto& output_edge : out_transpose_output_edges) {
      graph.AddEdge(value_mul_node.Index(), output_edge.dst_node, 0, output_edge.dst_arg_index);
    }

    LOGS(logger, VERBOSE) << "CausalConvWithStateFusion: created fused node '" << fused_node.Name() << "'";

    modified = true;
  }

  return Status::OK();
}

}  // namespace onnxruntime
