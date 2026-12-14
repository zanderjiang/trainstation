# Copyright (c) 2026, trainstation team
# Routed SwiGLU experts after ScatterMoE
# (https://github.com/shawntan/scattermoe, Apache-2.0; lm-engine's copy:
# https://github.com/open-lm-engine/lm-engine, Apache-2.0, Copyright (c) 2026,
# Mayank Mishra) and SonicMoE (https://github.com/Dao-AILab/sonic-moe,
# Apache-2.0, Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion
# Stoica, Tri Dao). The GEMMs gather the tokens, SwiGLU runs in the gate/up
# epilogue, and backward keeps only x and the pre-activation. The gate, up and
# down weights are GroupedExperts' w1, w3 and w2 (HF's gate_proj, up_proj and
# down_proj).

# Shape suffix legend:
#   T = num tokens, K = top-k, M = routed slots (T * K), D = model dimension,
#   F = expert hidden dimension (local shard under TP), E = num experts

import torch

from ....custom_op import trainstation_op
from .elementwise import swiglu_backward, token_gather_sum
from .grouped_gemm import (
    EPILOGUE_STORE,
    EPILOGUE_SWIGLU,
    grouped_gemm_k,
    grouped_gemm_m,
    m_tile_rows,
    m_tile_table,
    m_tile_table_size,
)
from .routing import routing_metadata


@trainstation_op(mutates_args={"expert_offsets", "x_idx", "s_idx", "rev"})
def _scattermoe_routing(
    topk_expert_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
    x_idx: torch.Tensor,
    s_idx: torch.Tensor,
    rev: torch.Tensor,
) -> None:
    routing_metadata(topk_expert_ids, expert_offsets, x_idx, s_idx, rev)


@trainstation_op(mutates_args={"table"})
def _scattermoe_m_tile_table(
    expert_offsets: torch.Tensor, table: torch.Tensor, block_m: int
) -> None:
    m_tile_table(expert_offsets, table, block_m)


@trainstation_op(mutates_args={"act", "h"})
def _scattermoe_gate_up_projection(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    tile_table: torch.Tensor,
    x_idx: torch.Tensor,
    act: torch.Tensor,
    h: torch.Tensor,
) -> None:
    grouped_gemm_m(
        x,
        w_gate,
        tile_table,
        w_hi=w_up,
        a_idx=x_idx,
        b_nk=True,
        epilogue=EPILOGUE_SWIGLU,
        c=act,
        h=h,
        role="gate_up",
    )


@trainstation_op(mutates_args={"c"})
def _scattermoe_grouped_gemm(
    a: torch.Tensor,
    w: torch.Tensor,
    w_hi: torch.Tensor | None,
    tile_table: torch.Tensor,
    a_idx: torch.Tensor | None,
    c: torch.Tensor,
    b_nk: bool,
    role: str,
) -> None:
    grouped_gemm_m(
        a,
        w,
        tile_table,
        w_hi=w_hi,
        a_idx=a_idx,
        b_nk=b_nk,
        epilogue=EPILOGUE_STORE,
        c=c,
        h=None,
        role=role,
    )


@trainstation_op(mutates_args={"dw", "dw_hi"})
def _scattermoe_weight_grad(
    l: torch.Tensor,
    r: torch.Tensor,
    expert_offsets: torch.Tensor,
    l_idx: torch.Tensor | None,
    r_idx: torch.Tensor | None,
    dw: torch.Tensor,
    dw_hi: torch.Tensor | None,
    role: str,
) -> None:
    grouped_gemm_k(
        l, r, expert_offsets, l_idx=l_idx, r_idx=r_idx, dw=dw, dw_hi=dw_hi, role=role
    )


@trainstation_op(mutates_args={"out"})
def _scattermoe_token_gather_sum(
    y: torch.Tensor,
    weights: torch.Tensor | None,
    rev: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
) -> None:
    token_gather_sum(y, weights, rev, out, top_k)


@trainstation_op(mutates_args={"dh", "dscores", "sa"})
def _scattermoe_swiglu_backward(
    da: torch.Tensor,
    h: torch.Tensor,
    scores: torch.Tensor,
    s_idx: torch.Tensor,
    dh: torch.Tensor,
    dscores: torch.Tensor,
    sa: torch.Tensor | None,
) -> None:
    swiglu_backward(da, h, scores, s_idx, dh, dscores, sa)


def _routing_metadata(
    topk_expert_ids_TK: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """``expert_offsets``, ``x_idx_M``, ``s_idx_M`` and ``rev_M`` (see
    ``routing_metadata``), and ``{role: M tile table}``."""
    device = topk_expert_ids_TK.device
    M = topk_expert_ids_TK.numel()
    expert_offsets = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    x_idx_M, s_idx_M, rev_M = (
        torch.empty(M, dtype=torch.int32, device=device) for _ in range(3)
    )
    _scattermoe_routing(topk_expert_ids_TK, expert_offsets, x_idx_M, s_idx_M, rev_M)
    # Roles with the same BLOCK_M share a table.
    tables = {}
    for role in ("gate_up", "down", "dh", "dx"):
        block_m = m_tile_rows(role, device.index)
        if block_m not in tables:
            tables[block_m] = torch.empty(
                m_tile_table_size(M, num_experts, block_m),
                dtype=torch.int32,
                device=device,
            )
            _scattermoe_m_tile_table(expert_offsets, tables[block_m], block_m)
    tile_tables = {
        role: tables[m_tile_rows(role, device.index)]
        for role in ("gate_up", "down", "dh", "dx")
    }
    return expert_offsets, x_idx_M, s_idx_M, rev_M, tile_tables


class _ScatterMoEExpertsTriton(torch.autograd.Function):
    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        x_TD: torch.Tensor,
        gate_EFD: torch.Tensor,
        up_EFD: torch.Tensor,
        down_EDF: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_tokens_per_expert_E: torch.Tensor,
    ) -> torch.Tensor:
        T, D = x_TD.shape
        K = topk_expert_ids_TK.size(1)
        E, F, _ = gate_EFD.shape
        M = T * K
        scores_M = topk_scores_TK.reshape(-1)
        # The counts are recomputed from the ids, so num_tokens_per_expert_E
        # is not read.
        expert_offsets, x_idx_M, s_idx_M, rev_M, tile_tables = _routing_metadata(
            topk_expert_ids_TK, E
        )

        # The pre-activation [gate | up].
        h_M2F = torch.empty(M, 2 * F, device=x_TD.device, dtype=x_TD.dtype)
        out_TD = torch.empty(T, D, device=x_TD.device, dtype=x_TD.dtype)
        if M > 0:
            act_MF = torch.empty(M, F, device=x_TD.device, dtype=x_TD.dtype)
            _scattermoe_gate_up_projection(
                x_TD, gate_EFD, up_EFD, tile_tables["gate_up"], x_idx_M, act_MF, h_M2F
            )
            y_MD = torch.empty(M, D, device=x_TD.device, dtype=x_TD.dtype)
            _scattermoe_grouped_gemm(
                act_MF, down_EDF, None, tile_tables["down"], None, y_MD, True, "down"
            )
            del act_MF
            _scattermoe_token_gather_sum(y_MD, scores_M, rev_M, out_TD, K)

        ctx.save_for_backward(
            x_TD,
            gate_EFD,
            up_EFD,
            down_EDF,
            scores_M,
            expert_offsets,
            x_idx_M,
            s_idx_M,
            rev_M,
            h_M2F,
            tile_tables["dh"],
            tile_tables["dx"],
        )
        ctx.top_k = K
        return out_TD

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, grad_out_TD: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        (
            x_TD,
            gate_EFD,
            up_EFD,
            down_EDF,
            scores_M,
            expert_offsets,
            x_idx_M,
            s_idx_M,
            rev_M,
            h_M2F,
            dh_tile_table,
            dx_tile_table,
        ) = ctx.saved_tensors
        K = ctx.top_k
        T, D = x_TD.shape
        M = h_M2F.size(0)
        F = gate_EFD.size(1)
        need_dx, need_dw_gate, need_dw_up, need_dw_down = ctx.needs_input_grad[:4]
        # One GEMM computes both.
        need_dw_gate_up = need_dw_gate or need_dw_up

        # The kernels write every element unless there are no tokens.
        alloc = torch.empty_like if M > 0 else torch.zeros_like
        dx_TD = alloc(x_TD) if need_dx else None
        dw_gate_EFD = alloc(gate_EFD) if need_dw_gate_up else None
        dw_up_EFD = alloc(up_EFD) if need_dw_gate_up else None
        dw_down_EDF = alloc(down_EDF) if need_dw_down else None
        dscores_M = alloc(scores_M, dtype=torch.float32)
        if M > 0:
            grad_out_TD = grad_out_TD.contiguous()
            # dL/da' / s = grad_out[token] @ W_down, with a' = silu(gate) * up.
            # fp32 for dscores (see swiglu_backward).
            da_MF = torch.empty(M, F, device=x_TD.device, dtype=torch.float32)
            _scattermoe_grouped_gemm(
                grad_out_TD, down_EDF, None, dh_tile_table, x_idx_M, da_MF, False, "dh"
            )
            # [d_gate | d_up]
            dh_M2F = torch.empty_like(h_M2F)
            sa_MF = (
                torch.empty(M, F, device=x_TD.device, dtype=x_TD.dtype)
                if need_dw_down
                else None
            )
            _scattermoe_swiglu_backward(
                da_MF, h_M2F, scores_M, s_idx_M, dh_M2F, dscores_M, sa_MF
            )
            del da_MF
            if need_dw_down:
                # dW_down = grad_out^T @ (s * a')
                _scattermoe_weight_grad(
                    grad_out_TD,
                    sa_MF,
                    expert_offsets,
                    x_idx_M,
                    None,
                    dw_down_EDF,
                    None,
                    "dw_down",
                )
                del sa_MF
            if need_dw_gate_up:
                # [dW_gate; dW_up] = [d_gate | d_up]^T @ x
                _scattermoe_weight_grad(
                    dh_M2F,
                    x_TD,
                    expert_offsets,
                    None,
                    x_idx_M,
                    dw_gate_EFD,
                    dw_up_EFD,
                    "dw_gate_up",
                )
            if need_dx:
                # dx = d_gate @ W_gate + d_up @ W_up: one reduction over [W_gate; W_up]
                dx_MD = torch.empty(M, D, device=x_TD.device, dtype=x_TD.dtype)
                _scattermoe_grouped_gemm(
                    dh_M2F, gate_EFD, up_EFD, dx_tile_table, None, dx_MD, False, "dx"
                )
                del dh_M2F
                _scattermoe_token_gather_sum(dx_MD, None, rev_M, dx_TD, K)

        dscores_TK = dscores_M.view(T, K).to(scores_M.dtype)
        return (
            dx_TD,
            dw_gate_EFD if need_dw_gate else None,
            dw_up_EFD if need_dw_up else None,
            dw_down_EDF,
            dscores_TK,
            None,
            None,
        )
