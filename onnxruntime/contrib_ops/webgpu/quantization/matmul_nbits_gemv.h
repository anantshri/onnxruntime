// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <cstdint>

#include "core/providers/webgpu/compute_context.h"

namespace onnxruntime::contrib::webgpu {

// Small-M (GEMV-shaped) int4/int8 block-32 MatMulNBits for f32 or f16 activations.
// Covers decode-step projections (per-matrix rows M = 1..4) at any N and K; the
// generic tile kernel is tuned for larger M. Dispatched BEFORE the subgroup-
// matrix and DP4A paths: for M <= 4 this kernel preempts them (including the
// unconditional f32-output/Qualcomm DP4A cases, mirroring how upstream's
// SmallMSimt kernel preempts DP4A for its shape set).
bool CanApplyMatMulNBitsGEMV(const Tensor* a, uint32_t N, uint32_t K,
                             uint32_t block_size, int64_t nbits,
                             bool has_weight_idx_indirect, uint32_t override_M,
                             const onnxruntime::webgpu::ComputeContext& context);

Status ApplyMatMulNBitsGEMV(const Tensor* a, const Tensor* b, const Tensor* scales,
                            const Tensor* zero_points, const Tensor* bias,
                            uint32_t N, uint32_t K, uint32_t weight_index, int64_t nbits,
                            onnxruntime::webgpu::ComputeContext& context, Tensor* y);

}  // namespace onnxruntime::contrib::webgpu
