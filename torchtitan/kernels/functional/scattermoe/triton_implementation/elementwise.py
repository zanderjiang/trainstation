# Copyright (c) 2026, trainstation team
# The combine follows SonicMoE (https://github.com/Dao-AILab/sonic-moe,
# Apache-2.0, Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion
# Stoica, Tri Dao).

# Triton JIT code is not statically typeable.
# pyrefly: ignore-errors

import torch
import triton
import triton.language as tl


@triton.jit
def _token_gather_sum_kernel(
    y_ptr,
    stride_ym,
    weights_ptr,
    rev_ptr,
    out_ptr,
    stride_om,
    T,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    HAS_WEIGHTS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    t_mask = offs_t < T
    mask = t_mask[:, None] & (offs_d[None, :] < D)
    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    # A fixed order over the K slots keeps the sum deterministic.
    for k in tl.static_range(TOP_K):
        rows = tl.load(rev_ptr + offs_t * TOP_K + k, mask=t_mask, other=0)
        y = tl.load(
            y_ptr + rows[:, None].to(tl.int64) * stride_ym + offs_d[None, :],
            mask=mask,
            other=0.0,
        )
        y = y.to(tl.float32)
        if HAS_WEIGHTS:
            w = tl.load(weights_ptr + offs_t * TOP_K + k, mask=t_mask, other=0.0).to(
                tl.float32
            )
            y = y * w[:, None]
        acc += y
    tl.store(
        out_ptr + offs_t[:, None].to(tl.int64) * stride_om + offs_d[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def token_gather_sum(
    y: torch.Tensor,
    weights: torch.Tensor | None,
    rev: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
) -> None:
    """``out[t] = sum_k weights[t * K + k] * y[rev[t * K + k]]``, accumulated in
    fp32. ``y`` is grouped ``(T * K, D)``; ``rev`` maps flat slot -> grouped row.
    Without ``weights`` the K rows are summed unweighted."""
    T, D = out.shape
    block_t, block_d = 4, min(512, triton.next_power_of_2(D))
    grid = (triton.cdiv(T, block_t), triton.cdiv(D, block_d))
    _token_gather_sum_kernel[grid](
        y,
        y.stride(0),
        weights if weights is not None else y,
        rev,
        out,
        out.stride(0),
        T,
        D=D,
        TOP_K=top_k,
        HAS_WEIGHTS=weights is not None,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        num_warps=4,
    )


@triton.jit
def _swiglu_backward_kernel(
    da_ptr,
    h_ptr,
    scores_ptr,
    s_idx_ptr,
    dh_ptr,
    dscores_ptr,
    sa_ptr,
    M,
    F: tl.constexpr,
    STORE_SA: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = rows < M
    flat = tl.load(s_idx_ptr + rows, mask=r_mask, other=0)
    s = tl.load(scores_ptr + flat, mask=r_mask, other=0.0).to(tl.float32)
    ds = tl.zeros([BLOCK_R], dtype=tl.float32)
    row_off = rows[:, None].to(tl.int64)
    for f0 in tl.static_range(0, F, BLOCK_F):
        offs_f = f0 + tl.arange(0, BLOCK_F)
        mask = r_mask[:, None] & (offs_f[None, :] < F)
        da = tl.load(da_ptr + row_off * F + offs_f[None, :], mask=mask, other=0.0)
        gate_ptr = h_ptr + row_off * (2 * F) + offs_f[None, :]
        gate = tl.load(gate_ptr, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gate_ptr + F, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu = gate * sig
        act = silu * up
        # dL/ds = <dL/dy, a' @ W_down^T> = <dL/da', a'>, so the down-projection
        # output is not kept for backward. da stays fp32: this sum can cancel,
        # and bf16 rounding of da would then show up in dL/ds.
        ds += tl.sum(da * act, axis=1)
        da = da * s[:, None]
        d_up = da * silu
        d_gate = da * up * sig * (1.0 + gate * (1.0 - sig))
        d_gate_ptr = dh_ptr + row_off * (2 * F) + offs_f[None, :]
        tl.store(d_gate_ptr, d_gate.to(dh_ptr.dtype.element_ty), mask=mask)
        tl.store(d_gate_ptr + F, d_up.to(dh_ptr.dtype.element_ty), mask=mask)
        if STORE_SA:
            tl.store(
                sa_ptr + row_off * F + offs_f[None, :],
                (act * s[:, None]).to(sa_ptr.dtype.element_ty),
                mask=mask,
            )
    tl.store(dscores_ptr + flat, ds, mask=r_mask)


def swiglu_backward(
    da: torch.Tensor,
    h: torch.Tensor,
    scores: torch.Tensor,
    s_idx: torch.Tensor,
    dh: torch.Tensor,
    dscores: torch.Tensor,
    sa: torch.Tensor | None,
) -> None:
    """Backward of ``y = s * a' @ W_down^T``, ``a' = silu(gate) * up``, up to
    the down projection. ``da`` ``(M, F)`` is ``grad_out[token] @ W_down`` in
    grouped order, in fp32, and ``h`` ``(M, 2F)`` the pre-activation
    ``[gate | up]``. Writes ``dh = [d_gate | d_up]``, ``dscores`` in flat slot
    order, and ``s * a'`` to ``sa`` for the down-projection weight gradient.
    """
    assert da.dtype == torch.float32, "dscores needs da in fp32"
    M, F = da.shape
    block_r, block_f = 4, min(128, triton.next_power_of_2(F))
    _swiglu_backward_kernel[(triton.cdiv(M, block_r),)](
        da,
        h,
        scores,
        s_idx,
        dh,
        dscores,
        sa if sa is not None else dh,
        M,
        F=F,
        STORE_SA=sa is not None,
        BLOCK_R=block_r,
        BLOCK_F=block_f,
        num_warps=4,
    )
