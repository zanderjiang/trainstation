# Copyright (c) 2026, trainstation team

import torch

from ...accelerator import KernelBackend
from ...custom_op import CustomOp
from ...utils import is_triton_available
from .torch_implementation import _scattermoe_experts_torch


class _ScatterMoEExperts(CustomOp):
    ...


_ScatterMoEExperts[KernelBackend.torch] = _scattermoe_experts_torch


if is_triton_available():
    from .triton_implementation import _ScatterMoEExpertsTriton

    _ScatterMoEExperts[KernelBackend.cuda] = _ScatterMoEExpertsTriton
    _ScatterMoEExperts[KernelBackend.rocm] = _ScatterMoEExpertsTriton
    _ScatterMoEExperts[KernelBackend.triton] = _ScatterMoEExpertsTriton


def check_scattermoe_inputs(
    x_TD: torch.Tensor,
    gate_EFD: torch.Tensor,
    up_EFD: torch.Tensor,
    down_EDF: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    num_tokens_per_expert_E: torch.Tensor,
) -> None:
    """Raise ``ValueError`` unless the inputs have the shapes and dtypes the
    kernels support (see ``scattermoe_experts``)."""
    if (
        x_TD.dim() != 2
        or topk_expert_ids_TK.dim() != 2
        or topk_expert_ids_TK.size(0) != x_TD.size(0)
        or topk_scores_TK.shape != topk_expert_ids_TK.shape
    ):
        raise ValueError(
            "expected x (T, D) and scores / expert ids (T, K), got "
            f"{tuple(x_TD.shape)}, {tuple(topk_scores_TK.shape)}, {tuple(topk_expert_ids_TK.shape)}"
        )
    if topk_expert_ids_TK.size(1) == 0:
        # Nothing would write the output.
        raise ValueError("top_k must be at least 1, got scores / expert ids (T, 0)")
    E, F, D = gate_EFD.shape
    if x_TD.size(1) != D or up_EFD.shape != (E, F, D) or down_EDF.shape != (E, D, F):
        raise ValueError(
            f"inconsistent expert shapes: x {tuple(x_TD.shape)}, "
            f"gate {tuple(gate_EFD.shape)}, up {tuple(up_EFD.shape)}, "
            f"down {tuple(down_EDF.shape)}"
        )
    if num_tokens_per_expert_E.shape != (E,):
        raise ValueError(
            f"num_tokens_per_expert_E must have shape ({E},), got {tuple(num_tokens_per_expert_E.shape)}"
        )
    for name, t in (
        ("x", x_TD),
        ("gate", gate_EFD),
        ("up", up_EFD),
        ("down", down_EDF),
    ):
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be bf16, got {t.dtype}")
    # TMA needs 16-byte aligned row strides.
    if D % 8 != 0 or F % 8 != 0:
        raise ValueError(f"D and F must be multiples of 8, got D={D}, F={F}")


def scattermoe_experts(
    x_TD: torch.Tensor,
    gate_EFD: torch.Tensor,
    up_EFD: torch.Tensor,
    down_EDF: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    num_tokens_per_expert_E: torch.Tensor,
    *,
    kernel_backend: KernelBackend | None = None,
) -> torch.Tensor:
    """Routed SwiGLU experts: ``out[t] = sum_k s[t, k] * expert_{e[t, k]}(x[t])``
    with ``expert_e(x) = (silu(x @ gate[e]^T) * (x @ up[e]^T)) @ down[e]^T``.

    :param x_TD: tokens ``(T, D)``, bf16
    :param gate_EFD: gate projection ``(E, F, D)`` (HF ``gate_proj``), bf16
    :param up_EFD: up projection ``(E, F, D)`` (HF ``up_proj``), bf16
    :param down_EDF: down projection ``(E, D, F)`` (HF ``down_proj``), bf16
    :param topk_scores_TK: routing scores ``(T, K)``, ``K >= 1``
    :param topk_expert_ids_TK: expert of each of the K slots of a token ``(T, K)``
    :param num_tokens_per_expert_E: number of slots routed to each expert; must
        match ``topk_expert_ids_TK``
    :param kernel_backend: KernelBackend
    :return: ``(T, D)`` in the dtype of ``x_TD``
    """
    check_scattermoe_inputs(
        x_TD,
        gate_EFD,
        up_EFD,
        down_EDF,
        topk_scores_TK,
        topk_expert_ids_TK,
        num_tokens_per_expert_E,
    )
    return _ScatterMoEExperts.run(
        kernel_backend=kernel_backend,
        x_TD=x_TD.contiguous(),
        gate_EFD=gate_EFD.contiguous(),
        up_EFD=up_EFD.contiguous(),
        down_EDF=down_EDF.contiguous(),
        topk_scores_TK=topk_scores_TK.contiguous(),
        topk_expert_ids_TK=topk_expert_ids_TK.contiguous(),
        num_tokens_per_expert_E=num_tokens_per_expert_E,
    )
