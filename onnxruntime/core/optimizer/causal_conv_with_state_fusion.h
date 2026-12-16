// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <string_view>
#include <unordered_set>

#include "core/optimizer/graph_transformer.h"

namespace onnxruntime {

// Fuses the short-causal-conv block pattern emitted for LFM-style hybrid models into
// com.microsoft.CausalConvWithState, which replaces the Concat + Conv + Slice soup with a
// single kernel and keeps the activations in the projection's channels-last layout:
//
//   mm = <any projection>(x)                       # (B, L, 3C), single consumer
//   tr = Transpose(mm, perm=[0,2,1])               # (B, 3C, L)
//   sp0, sp1, sp2 = Split(tr, [C, C, C], axis=1)
//   g = Mul(sp0, sp2)                              # (B, C, L)
//   ci = Concat(past_state, g, axis=2)             # (B, C, L+S)
//   cv = Conv(ci, W[C,1,K], group=C, pads=0)       # (B, C, L+S-K+1)
//   trimmed = Slice(cv, starts=[-L(runtime)], ends=[INT64_MAX], axes=[2])   # (B, C, L)
//   o = Mul(sp1, trimmed)                          # (B, C, L)
//   tr2 = Transpose(o, perm=[0,2,1])               # (B, L, C)
//   present = Slice(ci, starts=[-S], ends=[INT64_MAX], axes=[2])            # (B, C, S), graph output
//
// into
//
//   sp0 = Slice(mm, [0:C], axis=-1); sp2 = Slice(mm, [2C:3C], axis=-1)
//   g2 = Mul(sp0, sp2)                             # (B, L, C)
//   fused = CausalConvWithState(g2, W, [bias], past_state,
//                               ndim=1, channels_last=1, state_channels_last=0,
//                               state_length=S)    # -> (B, L, C), present (B, C, S)
//   sp1 = Slice(mm, [C:2C], axis=-1)
//   o2 = Mul(sp1, fused)
//
// The fused op computes exactly the last L positions of the unfused convolution (the
// positions the runtime `-L` trim Slice kept) and updates the carry state with the same
// length S the model's present output exposes, so the graph's input/output contract is
// unchanged. WebGPU-only: the kernel must be present, and the fusion only rewrites
// nodes that are unassigned or already assigned to the WebGPU EP.
class CausalConvWithStateFusion : public GraphTransformer {
 public:
  explicit CausalConvWithStateFusion(
      const InlinedHashSet<std::string_view>& compatible_execution_providers = {}) noexcept
      : GraphTransformer("CausalConvWithStateFusion", compatible_execution_providers) {}

  Status ApplyImpl(Graph& graph, bool& modified, int graph_level, const logging::Logger& logger) const override;
};

}  // namespace onnxruntime
