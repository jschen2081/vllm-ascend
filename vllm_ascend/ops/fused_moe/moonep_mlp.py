#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MoonEP expert MLP over the dispatched ``[NvS, H]`` layout.

MoonEP's dispatch already places every token in its expert-grouped slot, so
there is no permute/unpermute here — only segment-aligned grouped GEMMs. The
segment table is this rank's folded ``[epn + B]`` counts; rows ``[epn, epn+B)``
are the redundant-expert prefetch slots.

Inference mode (``moonep.num_layers > 0``) needs two grouped GEMMs: the home
window stores ``w13`` exactly like the vLLM parameter, i.e. one ``[2Hp, H]``
row per expert (native ``[N, K]``, gate in the first ``Hp`` rows and up in the
last), so a single GEMM over its ``[K, N]`` transpose produces both halves and
SwiGLU runs on them. The training layout (``num_layers = 0``) keeps three
equal-shaped weight blocks and runs three GEMMs.

Route weights are applied *inside* the expert compute (after SwiGLU), matching
MoonEP's contract: ``combine`` performs a plain K-sum with no weighting.
"""

from __future__ import annotations

import torch
import torch_npu
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from vllm_ascend.ops.fused_moe.moonep_runtime import MoonEPLayerState


def _grouped_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    group_list: torch.Tensor,
    ops,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[seg] = x[seg] @ w[seg]`` for every entry of ``group_list``.

    Uses MoonEP's ``npu_gmm`` (aclnnGroupedMatmulV5 on ``storage().data()``)
    rather than ``torch_npu.npu_grouped_matmul``: the weight heap is a
    ``from_blob`` view whose storage is not an ``NPUStorageImpl``, which
    torch_npu rejects. ``npu_gmm`` takes raw pointers and also accepts the
    non-contiguous heap layout for free.

    Args:
        x: ``[NvS, K]`` activations in segment order.
        w: ``[epn + B, K, N]`` weights (``[K, N]`` per expert row).
        group_list: ``[epn + B]`` int64 per-expert token counts (COUNT mode).
        ops: the ``moonep_ops`` module.
        out: optional ``[NvS, N]`` preallocated destination. The single-list
            ``npu_gmm_moep`` variant writes straight into it (ACLNN zero-copy),
            which lets the inference path reuse one capacity-sized scratch block.
    """
    if out is None:
        return ops.npu_gmm(x, w, None, group_list, 0, 1)
    return ops.npu_gmm_moep([x], [w], None, group_list, 0, 1, out)


def _grouped_gemm_quant(
    x: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    per_token_scale: torch.Tensor,
    group_list: torch.Tensor,
    ops,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """W8A8 grouped GEMM: int8 x/weight + bf16 per-channel scale + fp32 per-token scale.

    ``aclnnGroupedMatmulV5`` takes ``scale`` (weight scale [rows, N] bf16) and
    ``perTokenScale`` (fp32 [M]) in its 4th / 8th slots; output is bf16
    (dequantised inside aclnn).  ``npu_gmm_moep`` passes strided views straight
    through (MoonEP's weight heap is a from_blob view, not an NPUStorageImpl).
    """
    return ops.npu_gmm_moep(
        [x],
        [w],
        None,
        group_list,
        0,
        1,
        out,
        scale=scale,
        per_token_scale=per_token_scale,
    )


def moonep_experts_forward(
    hidden_nvsh: torch.Tensor,
    local_counts: torch.Tensor,
    slot_route_weights: torch.Tensor,
    state: MoonEPLayerState,
    activation: MoEActivation | str,
    act_scale: torch.Tensor | None = None,
    apply_router_weight_on_input: bool = False,
) -> torch.Tensor:
    """Run the MoonEP expert FFN.

    Args:
        hidden_nvsh: ``[NvS, H]`` dispatched activations (bf16).
        local_counts: ``[epn + B]`` int64 per-row segment counts.
        slot_route_weights: ``[NvS]`` fp32 route weights **in slot order**, i.e.
            aligned with ``hidden_nvsh`` row for row. ``dispatch`` returns
            token-major weights; the caller converts them with
            ``MoonEPLayerState.slot_route_weights``. Scaling here (rather than
            after combine) is required because the K copies of a token carry
            different weights and MoonEP's combine is a weightless K-sum.
        state: per-layer weight views / heap.
        activation: only SILU (SwiGLU) is supported.
        apply_router_weight_on_input: when True the weights were already folded
            into the activations by ``prepare`` and must not be applied again.

    Returns:
        ``[NvS, H]`` expert outputs in slot order; rows past the last segment
        are zero (padding rows carry zero route weight).
    """
    if isinstance(activation, str):
        activation = MoEActivation(activation)
    if activation != MoEActivation.SILU:
        raise NotImplementedError(f"MoonEP experts support SILU only, got {activation}")

    ops = state.runtime.ops
    if state.runtime.inference_mode and state.quant_kind == "w8a8":
        # ★ 2026-12-17 W8A8_DYNAMIC: weight int8 (per-channel bf16 scale) +
        #   activation int8 per-token (bf16 data-face output of GMM).
        Hp = state.runtime.Hp
        NvS = hidden_nvsh.shape[0]
        w13 = state.weight_2proj_view(0).transpose(1, 2)  # int8 [epn+B, H, 2Hp]
        w2 = state.weight_2proj_view(1).transpose(1, 2)   # int8 [epn+B, Hp, H]
        s13 = state.weight_scale_view(0)                  # bf16 [epn+B, 2Hp]
        s2 = state.weight_scale_view(1)                   # bf16 [epn+B, H]
        x1 = hidden_nvsh
        if act_scale is None:
            # act_int8=False (bf16 数据面): dispatch 快照是 bf16, GMM1 前就地
            # 动态量化 (与标准 all2all 路径同算子/同点)。
            x1, act_scale = torch_npu.npu_dynamic_quant(hidden_nvsh, dst_type=torch.int8)
        gu = _grouped_gemm_quant(
            x1,
            w13,
            s13,
            act_scale,
            local_counts,
            ops,
            out=state.runtime.scratch((NvS, 2 * Hp), torch.bfloat16),
        )
        gate = gu[:, :Hp]
        up = gu[:, Hp:]
        act = torch.nn.functional.silu(gate)
        act.mul_(up)
        del gate, up, gu
        # route weight fold before GMM2 (MoonEP contract: combine is weightless K-sum)
        if not apply_router_weight_on_input:
            act.mul_(slot_route_weights.to(act.dtype).unsqueeze(-1))
        act_q, act_scale2 = torch_npu.npu_dynamic_quant(act, dst_type=torch.int8)
        out = _grouped_gemm_quant(
            act_q,
            w2,
            s2,
            act_scale2,
            local_counts,
            ops,
            out=state.runtime.scratch((NvS, state.runtime.H), torch.bfloat16),
        )
        del act, act_q, act_scale2
        return out

    if state.runtime.inference_mode:
        # Two grouped GEMMs: the home window stores w13 exactly like the vLLM
        # parameter ([N, K]: [2Hp, H] rows), so one GEMM over its transpose
        # produces gate and up halves. ``npu_gmm`` takes storage + strides and
        # accepts the non-contiguous [K, N] view (same trick the backward uses).
        Hp = state.runtime.Hp
        NvS = hidden_nvsh.shape[0]
        w13 = state.weight_2proj_view(0).transpose(1, 2)  # [epn + B, H, 2Hp]
        w2 = state.weight_2proj_view(1).transpose(1, 2)  # [epn + B, Hp, H]
        gu = _grouped_gemm(  # [NvS, 2Hp]
            hidden_nvsh,
            w13,
            local_counts,
            ops,
            out=state.runtime.scratch((NvS, 2 * Hp), hidden_nvsh.dtype),
        )
        gate = gu[:, :Hp]
        up = gu[:, Hp:]
        act = torch.nn.functional.silu(gate)
        act.mul_(up)
        del gate, up, gu
        down_w = w2
    else:
        gate_w = state.weight_full_view(0)
        up_w = state.weight_full_view(1)
        down_w = state.weight_full_view(2)

        gate = _grouped_gemm(hidden_nvsh, gate_w, local_counts, ops)
        up = _grouped_gemm(hidden_nvsh, up_w, local_counts, ops)
        act = torch.nn.functional.silu(gate)
        act.mul_(up)
        del gate, up

    # The weight fold happens before the down GEMM (MoonEP's contract, same as
    # training). The baseline all2all path instead multiplies after the expert
    # GEMM; the two are algebraically equivalent (w2 is linear) and differ only
    # in where bf16 rounding lands.
    if not apply_router_weight_on_input:
        act.mul_(slot_route_weights.to(act.dtype).unsqueeze(-1))
    out = _grouped_gemm(
        act,
        down_w,
        local_counts,
        ops,
        out=state.runtime.scratch((act.shape[0], down_w.shape[-1]), act.dtype)
        if state.runtime.inference_mode
        else None,
    )
    del act
    return out
