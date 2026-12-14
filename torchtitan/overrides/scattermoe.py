# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""ScatterMoE routed-experts override.

``scattermoe_routed_experts`` runs the routed experts of MoE layers with the
local or the standard token dispatcher and SwiGLU ``GroupedExperts`` on the
Triton kernels of ``torchtitan.kernels.functional.scattermoe``. Other layers
are left unchanged, with a warning. The experts keep the parameters of
``GroupedExperts``, so checkpoints and optimizer parameter groups (e.g.
DistMuon) are those of the default model. The kernels dispatch tokens
locally, so expert parallelism is rejected.

Enable with::

    --override.imports torchtitan.overrides.scattermoe.scattermoe_routed_experts
"""

import logging
from dataclasses import dataclass

import spmd_types as spmd
import torch

from torchtitan.config import derive, override
from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh, spmd_mesh_size
from torchtitan.kernels.functional.scattermoe import check_scattermoe_inputs
from torchtitan.kernels.functional.scattermoe.triton_implementation import (
    _ScatterMoEExpertsTriton,
)
from torchtitan.models.common.activation import SwiGLU
from torchtitan.models.common.moe import GroupedExperts, RoutedExperts
from torchtitan.models.common.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)
from torchtitan.ops.scatter_add import deterministic_scatter_add
from torchtitan.ops.topk_gather import topk_permute_gather
from torchtitan.overrides.fused_swiglu import FusedSwiGLU

logger = logging.getLogger(__name__)

__all__ = [
    "ScatterMoEGroupedExperts",
    "ScatterMoERoutedExperts",
    "scattermoe_routed_experts",
]

# Shape suffix legend:
#   T = num tokens, D = model dimension, F = expert hidden dimension,
#   E = num experts, K = top-k, N = routed slots (T * K)


class _ScatterMoEExperts(_ScatterMoEExpertsTriton):
    """The Triton experts with SPMD types inferred from the equivalent
    dispatch -> grouped GEMMs -> combine computation (registered below)."""


def _scattermoe_experts_reference(
    x_TD: torch.Tensor,
    gate_EFD: torch.Tensor,
    up_EFD: torch.Tensor,
    down_EDF: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    num_tokens_per_expert_E: torch.Tensor,
) -> torch.Tensor:
    """The default LocalTokenDispatcher + GroupedExperts computation; it runs
    only to derive SPMD types."""
    K = topk_expert_ids_TK.size(1)
    slot_perm_N = torch.argsort(topk_expert_ids_TK.view(-1), stable=True)
    token_indices_N = slot_perm_N // K
    x_ND = topk_permute_gather(x_TD, slot_perm_N, K)
    offsets_E = torch.cumsum(num_tokens_per_expert_E, dim=0, dtype=torch.int32)
    if spmd.is_type_checking() and spmd_mesh_size("ep") == 1:
        # Same conversion as GroupedExperts.forward.
        for axis in ("dp", "cp"):
            spmd.mutate_type(offsets_E, axis, src=spmd.P, dst=spmd.V)
    gate_NF = torch._grouped_mm(x_ND, gate_EFD.transpose(-2, -1), offs=offsets_E)
    up_NF = torch._grouped_mm(x_ND, up_EFD.transpose(-2, -1), offs=offsets_E)
    y_ND = torch._grouped_mm(
        torch.nn.functional.silu(gate_NF) * up_NF,
        down_EDF.transpose(-2, -1),
        offs=offsets_E,
    )
    y_ND = (y_ND.float() * topk_scores_TK.view(-1)[slot_perm_N].reshape(-1, 1)).to(
        y_ND.dtype
    )
    return deterministic_scatter_add(
        torch.zeros_like(x_TD),
        token_indices_N.reshape(-1, 1).expand(-1, x_TD.shape[-1]),
        y_ND,
    )


spmd.register_decomposition(_ScatterMoEExperts, _scattermoe_experts_reference)


class ScatterMoEGroupedExperts(GroupedExperts):
    """``GroupedExperts`` (same parameters) that also dispatch and combine:
    the input is the token-ordered ``x_TD`` with its routing, not
    expert-sorted rows."""

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedExperts.Config):
        pass

    # Takes token-ordered x_TD and its routing, not expert-sorted x_RD.
    # pyrefly: ignore [bad-param-name-override]
    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
    ) -> torch.Tensor:
        """Routed SwiGLU experts, ``(T, D)`` -> ``(T, D)``.

        Under TP the expert weights are sharded on F, so the output and the
        routing-score gradient are partial sums over TP, as in the default
        path.
        """
        # The kernels' gate, up and down weights are w1, w3 and w2.
        inputs = (
            x_TD.bfloat16().contiguous(),
            self.w1_EFD.bfloat16().contiguous(),
            self.w3_EFD.bfloat16().contiguous(),
            self.w2_EDF.bfloat16().contiguous(),
            topk_scores_TK.contiguous(),
            topk_expert_ids_TK.contiguous(),
            num_tokens_per_expert_E,
        )
        check_scattermoe_inputs(*inputs)
        return _ScatterMoEExperts.apply(*inputs).type_as(x_TD)


class ScatterMoERoutedExperts(RoutedExperts):
    """``RoutedExperts`` whose experts dispatch and combine themselves; the
    token dispatcher is kept only to check that expert parallelism is off."""

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        # pyrefly: ignore [bad-override]
        inner_experts: ScatterMoEGroupedExperts.Config

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
    ) -> torch.Tensor:
        with maybe_set_sparse_mesh():
            return self.inner_experts(
                x_TD,
                topk_scores_TK,
                topk_expert_ids_TK,
                num_local_tokens_per_expert_E,
            )

    def parallelize(self, parallel_dims) -> None:
        # The standard dispatcher is also the EP=1 default, so EP is only
        # known here.
        if parallel_dims.ep_enabled:
            raise ValueError(
                "scattermoe_routed_experts needs expert_parallel_degree=1: its "
                "kernels dispatch tokens locally. Drop the override or disable "
                "expert parallelism."
            )
        super().parallelize(parallel_dims)


@override(
    target=RoutedExperts.Config,
    exact=True,
    description="Run routed SwiGLU experts with the Triton ScatterMoE kernels.",
)
def scattermoe_routed_experts(cfg: RoutedExperts.Config) -> RoutedExperts.Config:
    if type(cfg.token_dispatcher) not in (
        LocalTokenDispatcher.Config,
        AllToAllTokenDispatcher.Config,
    ):
        logger.warning(
            "scattermoe_routed_experts supports only the local and the standard "
            "token dispatchers at EP=1; keeping the default routed experts for "
            f"{type(cfg.token_dispatcher).__qualname__}."
        )
        return cfg
    inner = cfg.inner_experts
    # The kernels read GroupedExperts' own parameters and replace its SwiGLU,
    # which another override may have fused already.
    if type(inner) is not GroupedExperts.Config or type(inner.activation_fn) not in (
        SwiGLU.Config,
        FusedSwiGLU.Config,
    ):
        logger.warning(
            "scattermoe_routed_experts supports only GroupedExperts with SwiGLU; "
            f"keeping the default routed experts for {type(inner).__qualname__} "
            f"with {type(inner.activation_fn).__qualname__}."
        )
        return cfg
    return derive(
        cfg,
        ScatterMoERoutedExperts.Config,
        inner_experts=derive(inner, ScatterMoEGroupedExperts.Config),
    )
