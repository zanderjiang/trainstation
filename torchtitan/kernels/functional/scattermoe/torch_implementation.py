# Copyright (c) 2026, trainstation team

import torch
import torch.nn.functional as F


def _scattermoe_experts_torch(
    x_TD: torch.Tensor,
    gate_EFD: torch.Tensor,
    up_EFD: torch.Tensor,
    down_EDF: torch.Tensor,
    topk_scores_TK: torch.Tensor,
    topk_expert_ids_TK: torch.Tensor,
    num_tokens_per_expert_E: torch.Tensor,
) -> torch.Tensor:
    """Reference: the math of LocalTokenDispatcher + GroupedExperts."""
    T, K = topk_expert_ids_TK.shape
    slot_perm_N = torch.argsort(topk_expert_ids_TK.reshape(-1), stable=True)
    token_idx_N = slot_perm_N // K
    offsets_E = torch.cumsum(num_tokens_per_expert_E, dim=0, dtype=torch.int32)
    x_ND = x_TD[token_idx_N]
    gate_NF = torch._grouped_mm(x_ND, gate_EFD.transpose(-2, -1), offs=offsets_E)
    up_NF = torch._grouped_mm(x_ND, up_EFD.transpose(-2, -1), offs=offsets_E)
    y_ND = torch._grouped_mm(
        F.silu(gate_NF) * up_NF, down_EDF.transpose(-2, -1), offs=offsets_E
    )
    y_ND = y_ND.float() * topk_scores_TK.reshape(-1)[slot_perm_N, None].float()
    out_TD = torch.zeros(x_TD.shape, dtype=torch.float32, device=x_TD.device)
    return out_TD.index_add(0, token_idx_N, y_ND).to(x_TD.dtype)
