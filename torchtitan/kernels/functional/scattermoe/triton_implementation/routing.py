# Copyright (c) 2026, trainstation team
# Stable counting sort of the T * K routing slots by expert: one kernel counts
# each block's slots per expert, one turns the counts into per-expert prefixes
# over blocks, and one sorts each block in registers and scatters it.

# Triton JIT code is not statically typeable.
# pyrefly: ignore-errors

import torch
import triton
import triton.language as tl


@triton.jit
def _load_experts(ids_ptr, slots, M, E: tl.constexpr):
    # Ids outside [0, E) are not supported; clamping keeps every store in
    # bounds.
    ids = tl.load(ids_ptr + slots, mask=slots < M, other=0)
    return tl.minimum(tl.maximum(ids, 0), E - 1).to(tl.int32)


@triton.jit
def _block_counts_kernel(
    ids_ptr,
    counts_ptr,
    M,
    NUM_BLOCKS,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``counts[e, b]``: slots of expert ``e`` in block ``b`` of BLOCK slots."""
    block = tl.program_id(0)
    slots = block * BLOCK + tl.arange(0, BLOCK)
    experts = _load_experts(ids_ptr, slots, M, E)
    counts = tl.histogram(experts, E_POW2, mask=slots < M)
    # Expert-major, so the prefix kernel reads contiguous rows.
    rows = tl.arange(0, E_POW2)
    tl.store(counts_ptr + rows.to(tl.int64) * NUM_BLOCKS + block, counts, mask=rows < E)


@triton.jit
def _block_prefix_kernel(counts_ptr, totals_ptr, NUM_BLOCKS, BLOCK_B: tl.constexpr):
    """Replace ``counts[e, b]`` by the slots of expert ``e`` in blocks before
    ``b``, and store the total of expert ``e``."""
    e = tl.program_id(0)
    row_ptr = counts_ptr + e.to(tl.int64) * NUM_BLOCKS
    total = 0
    for b0 in tl.range(0, NUM_BLOCKS, BLOCK_B):
        blocks = b0 + tl.arange(0, BLOCK_B)
        mask = blocks < NUM_BLOCKS
        counts = tl.load(row_ptr + blocks, mask=mask, other=0)
        tl.store(row_ptr + blocks, total + tl.cumsum(counts, 0) - counts, mask=mask)
        total += tl.sum(counts, 0)
    tl.store(totals_ptr + e, total)


@triton.jit
def _scatter_kernel(
    ids_ptr,
    prefix_ptr,
    totals_ptr,
    expert_offsets_ptr,
    x_idx_ptr,
    s_idx_ptr,
    rev_ptr,
    M,
    NUM_BLOCKS,
    K: tl.constexpr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    slots = block * BLOCK + lanes
    in_range = slots < M
    experts = _load_experts(ids_ptr, slots, M, E)

    all_experts = tl.arange(0, E_POW2)
    e_mask = all_experts < E
    totals = tl.load(totals_ptr + all_experts, mask=e_mask, other=0)
    starts = tl.cumsum(totals, 0) - totals
    if block == 0:
        tl.store(expert_offsets_ptr + all_experts, starts, mask=e_mask)
        tl.store(expert_offsets_ptr + E, M)

    # A slot of expert e goes to row starts[e] + (slots of e in earlier
    # blocks) + (slots of e earlier in this block). Sorting the unique keys
    # (expert, lane) groups the block by expert in slot order, so the last term
    # is the slot's sorted position minus that of the block's first slot of e.
    counts = tl.histogram(experts, E_POW2, mask=in_range)
    before = tl.load(
        prefix_ptr + all_experts.to(tl.int64) * NUM_BLOCKS + block,
        mask=e_mask,
        other=0,
    )
    shift = starts + before - (tl.cumsum(counts, 0) - counts)
    keys = tl.sort(tl.where(in_range, experts, E) * BLOCK + lanes)
    sorted_experts = keys // BLOCK
    valid = sorted_experts < E
    src = block * BLOCK + keys % BLOCK
    dst = lanes + tl.gather(shift, tl.minimum(sorted_experts, E - 1), 0)
    tl.store(s_idx_ptr + dst, src, mask=valid)
    tl.store(x_idx_ptr + dst, src // K, mask=valid)
    tl.store(rev_ptr + src, dst, mask=valid)


def routing_metadata(
    topk_expert_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
    x_idx: torch.Tensor,
    s_idx: torch.Tensor,
    rev: torch.Tensor,
) -> None:
    """Sort the flat slots ``t * K + k`` of ``topk_expert_ids`` ``(T, K)`` by
    expert, keeping slot order within an expert (the order of a stable
    argsort), and write int32 maps between slots and grouped rows:
    ``expert_offsets`` ``(E + 1,)``, ``x_idx`` (grouped row -> token),
    ``s_idx`` (grouped row -> slot) and ``rev`` (slot -> grouped row).

    The counts come from the ids, so nothing syncs with the host.
    """
    M = topk_expert_ids.numel()
    E = expert_offsets.numel() - 1
    if M == 0:
        expert_offsets.zero_()
        return
    K = topk_expert_ids.size(1)
    e_pow2 = triton.next_power_of_2(E)
    # Above 512 experts most per-block counts are zero; larger blocks halve
    # them.
    block = 256 if E <= 512 else 512
    num_blocks = triton.cdiv(M, block)
    counts = torch.empty(E, num_blocks, dtype=torch.int32, device=x_idx.device)
    totals = torch.empty(E, dtype=torch.int32, device=x_idx.device)
    _block_counts_kernel[(num_blocks,)](
        topk_expert_ids,
        counts,
        M,
        num_blocks,
        E=E,
        E_POW2=e_pow2,
        BLOCK=block,
        num_warps=4,
    )
    _block_prefix_kernel[(E,)](
        counts,
        totals,
        num_blocks,
        BLOCK_B=min(4096, triton.next_power_of_2(num_blocks)),
        num_warps=4,
    )
    _scatter_kernel[(num_blocks,)](
        topk_expert_ids,
        counts,
        totals,
        expert_offsets,
        x_idx,
        s_idx,
        rev,
        M,
        num_blocks,
        K=K,
        E=E,
        E_POW2=e_pow2,
        BLOCK=block,
        num_warps=4,
    )
