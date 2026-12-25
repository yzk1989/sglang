# Copyright 2023-2024 SGLang Team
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
# ==============================================================================
"""SM90 FP8 Mega-MoE forward path and expert-weight prep."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.models.deepseek_common.utils import _device_sm

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer


def is_sm90_fp8_mega_moe_available(experts) -> bool:
    if _device_sm != 90:
        return False
    try:
        import deep_gemm
    except ImportError:
        return False
    return (
        hasattr(deep_gemm, "fp8_mega_moe")
        and hasattr(deep_gemm, "mega_moe_pre_dispatch_sm90")
        and getattr(experts, "_mega_moe_sm90_fp8_weights", False)
    )


def run_sm90_mega_routed(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buf: SymmBuffer,
    num_tokens: int,
    *,
    hidden_size: int,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    import deep_gemm

    deep_gemm.mega_moe_pre_dispatch_sm90(
        hidden_states,
        topk_ids,
        topk_weights,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        num_tokens=num_tokens,
        group_size=128,
        routed_scaling_factor=routed_scaling_factor,
    )

    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    deep_gemm.fp8_mega_moe(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        recipe=(128, 128, 128),
        activation="swiglu",
        activation_clamp=activation_clamp,
        fast_math=True,
    )
    y = y[:num_tokens]

    return y


def _interleave_l1_weight_only(weight: torch.Tensor, gran: int = 8) -> torch.Tensor:
    num_groups, n, *rest = weight.shape
    half = n // 2
    gate = weight[:, :half].reshape(num_groups, half // gran, gran, *rest)
    up = weight[:, half:].reshape(num_groups, half // gran, gran, *rest)
    return torch.stack([gate, up], dim=2).reshape(num_groups, n, *rest)


def build_sm90_mega_moe_experts_weights(experts) -> None:
    if getattr(experts, "_mega_moe_weights_built", False):
        return

    w13 = experts.w13_weight.data
    w13_sf_fp32 = experts.w13_weight_scale_inv.data
    w2 = experts.w2_weight.data
    w2_sf_fp32 = experts.w2_weight_scale_inv.data

    assert w13.dtype == torch.float8_e4m3fn
    assert w2.dtype == torch.float8_e4m3fn

    num_groups, n1, k1 = w13.shape
    _, n2, k2 = w2.shape
    scale_group_mn, scale_group_k = 128, 128

    assert k1 % scale_group_k == 0 and k2 % scale_group_k == 0, (
        f"invalid SM90 mega-moe K/group_size: k1={k1}, k2={k2}, group_k={scale_group_k}"
    )
    expected_n_groups_1 = (n1 + scale_group_mn - 1) // scale_group_mn
    expected_n_groups_2 = (n2 + scale_group_mn - 1) // scale_group_mn
    expected_k_groups_1 = k1 // scale_group_k
    expected_k_groups_2 = k2 // scale_group_k
    assert w13_sf_fp32.shape[1] == expected_n_groups_1, (
        f"w13 scale N groups mismatch: got {w13_sf_fp32.shape[1]}, "
        f"expected {expected_n_groups_1} (n1={n1}, group_mn={scale_group_mn})"
    )
    assert w2_sf_fp32.shape[1] == expected_n_groups_2, (
        f"w2 scale N groups mismatch: got {w2_sf_fp32.shape[1]}, "
        f"expected {expected_n_groups_2} (n2={n2}, group_mn={scale_group_mn})"
    )
    assert w13_sf_fp32.shape[2] == expected_k_groups_1, (
        f"w13 scale K groups mismatch: got {w13_sf_fp32.shape[2]}, "
        f"expected {expected_k_groups_1} (k1={k1}, group_k={scale_group_k})"
    )
    assert w2_sf_fp32.shape[2] == expected_k_groups_2, (
        f"w2 scale K groups mismatch: got {w2_sf_fp32.shape[2]}, "
        f"expected {expected_k_groups_2} (k2={k2}, group_k={scale_group_k})"
    )

    # Legacy DeepGEMM checks the per-token scale size as TMA-aligned even
    # though the scale pool is MN-major. Its compatibility path pads the
    # intermediate width to 256. The fixed build retains the native width
    # and checks the actual MN-major column stride instead.
    intermediate = n1 // 2
    native_intermediate = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_SM90_NATIVE_INTERMEDIATE.get()
    )
    if native_intermediate:
        import deep_gemm

        if not getattr(deep_gemm, "SM90_NATIVE_INTERMEDIATE", False):
            raise RuntimeError(
                "Native SM90 intermediate requires the scale-layout-fixed DeepGEMM build"
            )
    padded_intermediate = (
        intermediate if native_intermediate else (intermediate + 255) // 256 * 256
    )
    if padded_intermediate != intermediate:
        assert intermediate % 128 == 0
        pad_groups = padded_intermediate // 128
        padded_w13 = w13.new_zeros((num_groups, 2 * padded_intermediate, k1))
        padded_w13[:, :intermediate] = w13[:, :intermediate]
        padded_w13[:, padded_intermediate : padded_intermediate + intermediate] = w13[
            :, intermediate:
        ]
        padded_sf13 = w13_sf_fp32.new_ones(
            (num_groups, 2 * pad_groups, expected_k_groups_1)
        )
        original_groups = intermediate // 128
        padded_sf13[:, :original_groups] = w13_sf_fp32[:, :original_groups]
        padded_sf13[:, pad_groups : pad_groups + original_groups] = w13_sf_fp32[
            :, original_groups:
        ]
        padded_w2 = w2.new_zeros((num_groups, n2, padded_intermediate))
        padded_w2[:, :, :intermediate] = w2
        padded_sf2 = w2_sf_fp32.new_ones((num_groups, expected_n_groups_2, pad_groups))
        padded_sf2[:, :, :original_groups] = w2_sf_fp32
        w13, w13_sf_fp32 = padded_w13, padded_sf13
        w2, w2_sf_fp32 = padded_w2, padded_sf2
        experts.w13_weight_scale_inv.data = w13_sf_fp32
        experts.w2_weight.data = w2
        experts.w2_weight_scale_inv.data = w2_sf_fp32
    experts._mega_moe_sm90_intermediate_size = padded_intermediate
    if native_intermediate and not getattr(
        build_sm90_mega_moe_experts_weights, "_native_logged", False
    ):
        import logging

        logging.getLogger(__name__).info(
            "SM90 MegaMoE native intermediate: logical=%d physical=%d; scale pool is MN-major",
            intermediate,
            padded_intermediate,
        )
        build_sm90_mega_moe_experts_weights._native_logged = True

    w13_interleaved = _interleave_l1_weight_only(w13)
    experts.w13_weight.data = w13_interleaved
    experts.mega_l1_weights = (
        experts.w13_weight.data,
        experts.w13_weight_scale_inv.data,
    )
    experts.mega_l2_weights = (
        experts.w2_weight.data,
        experts.w2_weight_scale_inv.data,
    )

    experts._mega_moe_sm90_fp8_weights = True
    experts._mega_moe_weights_built = True
