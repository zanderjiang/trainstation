# Copyright (c) 2026, trainstation team
# Grouped GEMMs for routed experts, after ScatterMoE
# (https://github.com/shawntan/scattermoe, Apache-2.0; lm-engine's copy:
# https://github.com/open-lm-engine/lm-engine, Apache-2.0, Copyright (c) 2026,
# Mayank Mishra), SonicMoE (https://github.com/Dao-AILab/sonic-moe, Apache-2.0,
# Copyright (c) 2025, Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri
# Dao) and the persistent matmul of triton_kernels
# (https://github.com/triton-lang/triton, MIT).
#
# Grouped operands are sorted by expert: expert e owns rows
# expert_offsets[e] : expert_offsets[e + 1]. A gathered operand reads row
# idx[r] of a token-ordered tensor for grouped row r.

# Triton JIT code is not statically typeable.
# pyrefly: ignore-errors

import functools
import logging
from dataclasses import dataclass, replace
from typing import Any

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources
from triton.tools.tensor_descriptor import TensorDescriptor


logger = logging.getLogger(__name__)


EPILOGUE_STORE = 0
EPILOGUE_SWIGLU = 1


# ----------------------------------------------------------------------------
# Launch configs
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class _Features:
    # TMA descriptors, including device-side ones (sm90, sm100).
    tma: bool
    # TMA gather4 for gathered operands (sm100).
    tma_gather: bool
    # Persistent warp-specialized tile loop (sm90, sm100). Not used with
    # pointer gathers, which a single-warp producer cannot keep up with.
    warp_specialize: bool
    num_sms: int
    arch: str


@functools.cache
def _features(device_index: int) -> _Features:
    props = torch.cuda.get_device_properties(device_index)
    if torch.version.hip is not None:
        # Without TDM, tensor descriptors become pointer loads on AMD GPUs.
        return _Features(
            tma=False,
            tma_gather=False,
            warp_specialize=False,
            num_sms=props.multi_processor_count,
            arch="amd",
        )
    if props.major == 10:
        return _Features(
            tma=True,
            tma_gather=True,
            warp_specialize=True,
            num_sms=props.multi_processor_count,
            arch="sm100",
        )
    if props.major == 9:
        return _Features(
            tma=True,
            tma_gather=False,
            warp_specialize=True,
            num_sms=props.multi_processor_count,
            arch="sm90",
        )
    return _Features(
        tma=False,
        tma_gather=False,
        warp_specialize=False,
        num_sms=props.multi_processor_count,
        arch="other",
    )


@dataclass(frozen=True)
class _MConfig:
    block_m: int
    block_n: int
    block_k: int
    epilogue_subtile: int
    num_warps: int
    num_stages: int


@dataclass(frozen=True)
class _KConfig:
    block_p: int
    block_q: int
    block_m: int
    num_warps: int
    num_stages: int


# Fixed configs instead of autotuning, so the reduction order, and with it
# every output bit, is the same on every rank and run. sm100 is tuned on B200
# for D=2048, F=768, E=128, top-8, and amd on MI355X over nine expert shapes.
# On gfx950, Triton schedules block ping-pong only with 8 warps and 3 stages.
# The 256 x 256 dh tile uses 252 of 256 VGPRs and configs that spill are 3-6x
# slower, so check the spill counts when changing a config or Triton.
# TODO: tune sm90 on H100; its configs are defaults that fit shared memory.
_M_CONFIGS = {
    "sm100": dict.fromkeys(
        ("gate_up", "down", "dh", "dx"), _MConfig(128, 256, 64, 2, 8, 4)
    ),
    "sm90": dict.fromkeys(
        ("gate_up", "down", "dh", "dx"), _MConfig(128, 256, 64, 1, 8, 3)
    ),
    "amd": {
        "gate_up": _MConfig(256, 128, 32, 1, 8, 3),
        "down": _MConfig(256, 128, 32, 1, 8, 3),
        "dh": _MConfig(256, 256, 32, 1, 8, 3),
        "dx": _MConfig(128, 256, 32, 1, 8, 3),
    },
    "other": dict.fromkeys(
        ("gate_up", "down", "dh", "dx"), _MConfig(128, 128, 64, 1, 8, 2)
    ),
}
_K_CONFIGS = {
    "sm100": {
        "dw_down": _KConfig(128, 256, 64, 4, 3),
        "dw_gate_up": _KConfig(256, 128, 64, 4, 3),
    },
    "sm90": dict.fromkeys(("dw_down", "dw_gate_up"), _KConfig(128, 128, 64, 8, 3)),
    "amd": {
        "dw_down": _KConfig(128, 256, 32, 4, 2),
        "dw_gate_up": _KConfig(128, 256, 32, 4, 3),
    },
    "other": dict.fromkeys(("dw_down", "dw_gate_up"), _KConfig(128, 128, 64, 8, 2)),
}
# With many rows per expert, a 128-row reduction step is faster on B200. With
# few, the half-empty last step of each expert costs more than it saves.
_LONG_SEGMENT_ROWS = 1024
_K_CONFIGS_LONG_SEGMENTS = {
    "sm100": {
        "dw_down": _KConfig(128, 256, 128, 8, 2),
        "dw_gate_up": _KConfig(256, 128, 128, 8, 2),
    },
}


# Shared memory use also depends on the shape (e.g. a ragged N needs epilogue
# staging), so a launch that runs out retries with fewer stages. This depends
# only on the shape, so every rank picks the same config.
_REDUCED_NUM_STAGES: dict[tuple, int] = {}


def _launch(
    kernel,
    grid: tuple[int],
    key: tuple,
    num_stages: int,
    args: tuple,
    kwargs: dict[str, Any],
) -> None:
    num_stages = _REDUCED_NUM_STAGES.get(key, num_stages)
    while True:
        try:
            kernel[grid](*args, **kwargs, num_stages=num_stages)
            return
        except OutOfResources:
            if num_stages <= 2:
                raise
            num_stages -= 1
            _REDUCED_NUM_STAGES[key] = num_stages
            logger.warning(
                f"ScatterMoE: {kernel.__name__} {key} exceeds GPU resources; retrying with {num_stages} stages"
            )


def _descriptor_workspace(
    size: int, alignment: int, stream: int | None
) -> torch.Tensor:
    return torch.empty(size, dtype=torch.int8, device="cuda")


def _clamp_block(block: int, size: int, minimum: int) -> int:
    """Shrink ``block`` for small dims so tiny problems do not waste a full tile."""
    return min(block, max(minimum, triton.next_power_of_2(size)))


@functools.cache
def _m_launch_config(arch: str, role: str, N: int, K: int) -> _MConfig:
    cfg = _M_CONFIGS[arch][role]
    block_n = _clamp_block(cfg.block_n, N, 32)
    return _MConfig(
        block_m=cfg.block_m,
        block_n=block_n,
        block_k=_clamp_block(cfg.block_k, K, 16),
        epilogue_subtile=min(cfg.epilogue_subtile, block_n // 32),
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )


def _padded(size: int, block: int) -> int:
    return triton.cdiv(size, block) * block


@functools.cache
def _k_launch_config(
    arch: str, role: str, P: int, Q: int, long_segments: bool
) -> _KConfig:
    configs = _K_CONFIGS_LONG_SEGMENTS if long_segments else _K_CONFIGS
    cfg = configs.get(arch, _K_CONFIGS[arch])[role]
    block_p = _clamp_block(cfg.block_p, P, 32)
    block_q = _clamp_block(cfg.block_q, Q, 32)
    # On B200, transpose the tile if that pads less (e.g. P=768, Q=384).
    if arch == "sm100" and _padded(P, block_q) * _padded(Q, block_p) < _padded(
        P, block_p
    ) * _padded(Q, block_q):
        block_p, block_q = block_q, block_p
    return _KConfig(
        block_p=block_p,
        block_q=block_q,
        block_m=cfg.block_m,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )


# ----------------------------------------------------------------------------
# varlen-M grouped GEMM: c[r] = a[r or a_idx[r]] @ W[expert(r)]^T, with W one
# weight or two weights stacked along their rows
# ----------------------------------------------------------------------------


@triton.jit
def _m_tile_table_kernel(
    expert_offsets_ptr,
    table_ptr,
    E: tl.constexpr,
    E_POW2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # Program e writes the M tiles of expert e.
    e = tl.program_id(0)
    experts = tl.arange(0, E_POW2)
    starts = tl.load(expert_offsets_ptr + experts, mask=experts < E, other=0)
    ends = tl.load(expert_offsets_ptr + experts + 1, mask=experts < E, other=0)
    num_tiles = tl.cdiv(ends - starts, BLOCK_M)
    first_tile = tl.sum(tl.where(experts < e, num_tiles, 0))
    if e == E - 1:
        tl.store(table_ptr, tl.sum(num_tiles))
    start = tl.load(expert_offsets_ptr + e)
    end = tl.load(expert_offsets_ptr + e + 1)
    expert_tiles = tl.cdiv(end - start, BLOCK_M)
    for t0 in tl.range(0, expert_tiles, BLOCK_T):
        t = t0 + tl.arange(0, BLOCK_T)
        mask = t < expert_tiles
        entry = table_ptr + 1 + 3 * (first_tile + t)
        tl.store(entry, tl.full((BLOCK_T,), e, tl.int32), mask=mask)
        tl.store(entry + 1, start + t * BLOCK_M, mask=mask)
        tl.store(entry + 2, tl.full((BLOCK_T,), end, tl.int32), mask=mask)


def m_tile_rows(role: str, device_index: int) -> int:
    """BLOCK_M of the varlen-M GEMM ``role`` on this device."""
    return _M_CONFIGS[_features(device_index).arch][role].block_m


def m_tile_table_size(num_rows: int, num_experts: int, block_m: int) -> int:
    # Each expert's last tile may be partial.
    return 1 + 3 * (triton.cdiv(num_rows, block_m) + num_experts)


def m_tile_table(
    expert_offsets: torch.Tensor, table: torch.Tensor, block_m: int
) -> None:
    """Write the M tiles of ``block_m`` rows, none of which mixes experts.
    ``table[0]`` is the tile count and tile ``t`` is (expert, first row, row
    end) at ``table[1 + 3 * t : 4 + 3 * t]``. Built on the GPU once per
    routing, so the GEMMs do not sync with the host."""
    E = expert_offsets.numel() - 1
    _m_tile_table_kernel[(E,)](
        expert_offsets,
        table,
        E=E,
        E_POW2=triton.next_power_of_2(E),
        BLOCK_M=block_m,
        BLOCK_T=64,
        num_warps=1,
    )


@triton.jit
def _expert_tile(m_tile, tile_table_ptr):
    """Expert, first row and row end of M tile ``m_tile`` (see m_tile_table)."""
    entry = tile_table_ptr + 1 + 3 * m_tile
    return tl.load(entry), tl.load(entry + 1), tl.load(entry + 2)


@triton.jit
def _a_rows(
    offs_m,
    row_end,
    a_idx_ptr,
    GATHER_A: tl.constexpr,
    TMA_GATHER: tl.constexpr,
):
    """Rows of A read by the grouped rows ``offs_m`` of one M tile."""
    if GATHER_A:
        if TMA_GATHER:
            # Rows past row_end gather row -1, which TMA zero-fills.
            rows = tl.load(a_idx_ptr + offs_m, mask=offs_m < row_end, other=-1)
        else:
            rows = tl.load(a_idx_ptr + offs_m, mask=offs_m < row_end, other=0)
    else:
        rows = offs_m
    return rows


@triton.jit
def _a_tile(
    rows,
    row_start,
    row_end,
    col0,
    col_end,
    a_desc,
    a_ptr,
    stride_am,
    GATHER_A: tl.constexpr,
    TMA: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """BLOCK_K columns of A from ``col0`` for one M tile. Columns from
    ``col_end`` on belong to another reduction: pointer loads mask them, TMA
    loads rely on a zero-filled weight tile."""
    offs_k = col0 + tl.arange(0, BLOCK_K)
    # Without TMA, use pointer loads: gfx950 compiles descriptor loads of these
    # tiles to 16-bit loads and pointer loads to 128-bit ones.
    if GATHER_A:
        if TMA_GATHER:
            a = a_desc.gather(rows, col0)
        else:
            a = tl.load(
                a_ptr + rows[:, None].to(tl.int64) * stride_am + offs_k[None, :],
                mask=offs_k[None, :] < col_end,
                other=0.0,
            )
    elif TMA:
        # Rows past row_end belong to the next expert and only reach output
        # rows that the epilogue masks.
        a = a_desc.load([row_start, col0])
    else:
        a = tl.load(
            a_ptr + rows[:, None].to(tl.int64) * stride_am + offs_k[None, :],
            mask=(rows[:, None] < row_end) & (offs_k[None, :] < col_end),
            other=0.0,
        )
    return a


@triton.jit
def _m_mainloop(
    e,
    row_start,
    row_end,
    n0,
    a_desc,
    a_ptr,
    stride_am,
    a_idx_ptr,
    w_desc,
    w_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    GATHER_A: tl.constexpr,
    TMA: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    B_NK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_m = row_start + tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    w_expert_ptr = w_ptr + e.to(tl.int64) * N * K
    rows = _a_rows(offs_m, row_end, a_idx_ptr, GATHER_A, TMA_GATHER)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = _a_tile(
            rows,
            row_start,
            row_end,
            k0,
            K,
            a_desc,
            a_ptr,
            stride_am,
            GATHER_A,
            TMA,
            TMA_GATHER,
            BLOCK_M,
            BLOCK_K,
        )
        if B_NK:
            if TMA:
                # Viewed as (E * N, K): rows past this expert's N only reach
                # masked output columns.
                b = w_desc.load([e * N + n0, k0]).T
            else:
                b = tl.load(
                    w_expert_ptr + offs_n[:, None] * K + offs_k[None, :],
                    mask=(offs_n[:, None] < N) & (offs_k[None, :] < K),
                    other=0.0,
                ).T
        elif TMA:
            # 3D, so the K tail zero-fills instead of reading expert e + 1,
            # whose non-finite values would leak in through 0 * x.
            b = w_desc.load([e, k0, n0]).reshape(BLOCK_K, BLOCK_N)
        else:
            b = tl.load(
                w_expert_ptr + offs_k[:, None] * N + offs_n[None, :],
                mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
            )
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _split_cols(x, ROWS: tl.constexpr, COLS: tl.constexpr):
    """Left and right ``(ROWS, COLS // 2)`` halves of ``x``; on Blackwell this
    lowers to two loads of the tensor-memory accumulator."""
    return x.reshape(ROWS, 2, COLS // 2).permute(0, 2, 1).split()


@triton.jit
def _m_mainloop_stacked_n(
    e,
    row_start,
    row_end,
    r0,
    a_desc,
    a_ptr,
    stride_am,
    a_idx_ptr,
    w_desc,
    w_ptr,
    w_hi_ptr,
    w_hi_offset,
    R: tl.constexpr,
    K: tl.constexpr,
    GATHER_A: tl.constexpr,
    TMA: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    W_SWAP: tl.constexpr,
    W_OFFSET_UNIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """B_NK products of one M tile with rows ``r0 : r0 + BLOCK_N // 2`` of
    ``w`` and ``w_hi``, both ``(E, R, K)``. The weight tile holds the rows of
    both, so one dot per step computes the two products: sm100 warp
    specialization and gfx950 block ping-pong need a single dot."""
    HALF: tl.constexpr = BLOCK_N // 2
    offs_m = row_start + tl.arange(0, BLOCK_M)
    rows = _a_rows(offs_m, row_end, a_idx_ptr, GATHER_A, TMA_GATHER)
    tile_rows = tl.arange(0, BLOCK_N)
    # 0 for the rows of w, 1 for those of w_hi.
    tile_half = tile_rows // HALF
    offs_r = r0 + tile_rows - tile_half * HALF
    row_offs = (e.to(tl.int64) * R + offs_r) * K
    if W_OFFSET_UNIT > 0:
        # Reach w_hi from w_ptr by a constant multiple, not a select, so the
        # compiler knows the load alignment. gfx950 needs it to load straight
        # into LDS, and with that to schedule ping-pong.
        row_ptr = w_ptr + (row_offs + tile_half * (w_hi_offset * W_OFFSET_UNIT))
    else:
        row_ptr = tl.where(tile_half == 0, w_ptr, w_hi_ptr) + row_offs
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = _a_tile(
            rows,
            row_start,
            row_end,
            k0,
            K,
            a_desc,
            a_ptr,
            stride_am,
            GATHER_A,
            TMA,
            TMA_GATHER,
            BLOCK_M,
            BLOCK_K,
        )
        if TMA:
            # (2, E * R, K) over both weights. Rows past this expert's R only
            # reach masked output columns.
            b = w_desc.load([0, e * R + r0, k0]).reshape(BLOCK_N, BLOCK_K).T
        else:
            b = tl.load(
                row_ptr[:, None] + offs_k[None, :],
                mask=(offs_r[:, None] < R) & (offs_k[None, :] < K),
                other=0.0,
            ).T
        acc = tl.dot(a, b, acc)
    acc0, acc1 = _split_cols(acc, BLOCK_M, BLOCK_N)
    if W_SWAP:
        acc_w = acc1
        acc_w_hi = acc0
    else:
        acc_w = acc0
        acc_w_hi = acc1
    return acc_w, acc_w_hi


@triton.jit
def _m_mainloop_stacked_k(
    e,
    row_start,
    row_end,
    n0,
    a_desc,
    a_ptr,
    stride_am,
    a_idx_ptr,
    w_desc,
    w_ptr,
    w_hi_ptr,
    N: tl.constexpr,
    R: tl.constexpr,
    GATHER_A: tl.constexpr,
    TMA: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    W_SWAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """B_KN product of one M tile of A ``(M, 2R)`` with ``[w; w_hi]``, both
    ``(E, R, N)``, into one accumulator. Descriptor loads use one loop with one
    dot. Pointer loads use one loop per weight, each with its own base pointer:
    selecting the base per step is slow on gfx950 when the weights are far
    apart."""
    NUM_K: tl.constexpr = tl.cdiv(R, BLOCK_K)
    offs_m = row_start + tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)
    expert_offset = e.to(tl.int64) * R * N
    rows = _a_rows(offs_m, row_end, a_idx_ptr, GATHER_A, TMA_GATHER)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if TMA:
        for step in tl.range(0, 2 * NUM_K):
            hi = step >= NUM_K
            col_base = tl.where(hi, R, 0)
            k0 = tl.where(hi, step - NUM_K, step) * BLOCK_K
            a = _a_tile(
                rows,
                row_start,
                row_end,
                col_base + k0,
                col_base + R,
                a_desc,
                a_ptr,
                stride_am,
                GATHER_A,
                TMA,
                TMA_GATHER,
                BLOCK_M,
                BLOCK_K,
            )
            # (2, E, R, N) over both weights. A weight's K tail zero-fills, which
            # also cancels the A columns that the first half's last tile reads
            # from the second half.
            if W_SWAP:
                w_sel = tl.where(hi, 0, 1)
            else:
                w_sel = tl.where(hi, 1, 0)
            b = w_desc.load([w_sel, e, k0, n0]).reshape(BLOCK_K, BLOCK_N)
            acc = tl.dot(a, b, acc)
    else:
        for half in tl.static_range(2):
            # w_ptr is the weight at the lower address: w_hi with W_SWAP.
            if (half == 1) != W_SWAP:
                w_half_ptr = w_hi_ptr + expert_offset
            else:
                w_half_ptr = w_ptr + expert_offset
            for step in tl.range(0, NUM_K):
                k0 = step * BLOCK_K
                offs_k = k0 + tl.arange(0, BLOCK_K)
                a = _a_tile(
                    rows,
                    row_start,
                    row_end,
                    half * R + k0,
                    half * R + R,
                    a_desc,
                    a_ptr,
                    stride_am,
                    GATHER_A,
                    TMA,
                    TMA_GATHER,
                    BLOCK_M,
                    BLOCK_K,
                )
                b = tl.load(
                    w_half_ptr + offs_k[:, None] * N + offs_n[None, :],
                    mask=(offs_k[:, None] < R) & (offs_n[None, :] < N),
                    other=0.0,
                )
                acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _m_store_part(
    acc,
    n0,
    offs_m,
    m_mask,
    c_ptr,
    stride_cm,
    N: tl.constexpr,
    EPI_N: tl.constexpr,
):
    offs_n = n0 + tl.arange(0, EPI_N)
    tl.store(
        c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )


@triton.jit
def _m_swiglu_part(
    gate_acc,
    up_acc,
    f0,
    offs_m,
    m_mask,
    c_ptr,
    stride_cm,
    h_ptr,
    stride_hm,
    F: tl.constexpr,
    EPI_F: tl.constexpr,
):
    """Store the pre-activation ``h = [gate | up]`` for backward, and
    ``silu(gate) * up`` from its rounded value, which backward recomputes bit
    for bit."""
    offs_f = f0 + tl.arange(0, EPI_F)
    row_off = offs_m[:, None].to(tl.int64)
    mask = m_mask[:, None] & (offs_f[None, :] < F)
    gate = gate_acc.to(h_ptr.dtype.element_ty)
    up = up_acc.to(h_ptr.dtype.element_ty)
    tl.store(h_ptr + row_off * stride_hm + offs_f[None, :], gate, mask=mask)
    tl.store(h_ptr + row_off * stride_hm + F + offs_f[None, :], up, mask=mask)
    gate = gate.to(tl.float32)
    act = gate * tl.sigmoid(gate) * up.to(tl.float32)
    tl.store(
        c_ptr + row_off * stride_cm + offs_f[None, :],
        act.to(c_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _m_epilogue(
    acc,
    acc_hi,
    n_block,
    row_start,
    row_end,
    c_ptr,
    stride_cm,
    h_ptr,
    stride_hm,
    N: tl.constexpr,
    EPILOGUE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
):
    offs_m = row_start + tl.arange(0, BLOCK_M)
    m_mask = offs_m < row_end
    HALF: tl.constexpr = BLOCK_N // 2
    if EPILOGUE == 0:
        n0 = n_block * BLOCK_N
        if EPILOGUE_SUBTILE == 1:
            _m_store_part(acc, n0, offs_m, m_mask, c_ptr, stride_cm, N, BLOCK_N)
        else:
            tl.static_assert(EPILOGUE_SUBTILE == 2)
            acc0, acc1 = _split_cols(acc, BLOCK_M, BLOCK_N)
            _m_store_part(acc0, n0, offs_m, m_mask, c_ptr, stride_cm, N, HALF)
            _m_store_part(acc1, n0 + HALF, offs_m, m_mask, c_ptr, stride_cm, N, HALF)
    else:
        # acc and acc_hi are the gate and up pre-activations of HALF units.
        f0 = n_block * HALF
        if EPILOGUE_SUBTILE == 1:
            _m_swiglu_part(
                acc,
                acc_hi,
                f0,
                offs_m,
                m_mask,
                c_ptr,
                stride_cm,
                h_ptr,
                stride_hm,
                N // 2,
                HALF,
            )
        else:
            tl.static_assert(EPILOGUE_SUBTILE == 2)
            QUARTER: tl.constexpr = HALF // 2
            gate0, gate1 = _split_cols(acc, BLOCK_M, HALF)
            up0, up1 = _split_cols(acc_hi, BLOCK_M, HALF)
            _m_swiglu_part(
                gate0,
                up0,
                f0,
                offs_m,
                m_mask,
                c_ptr,
                stride_cm,
                h_ptr,
                stride_hm,
                N // 2,
                QUARTER,
            )
            _m_swiglu_part(
                gate1,
                up1,
                f0 + QUARTER,
                offs_m,
                m_mask,
                c_ptr,
                stride_cm,
                h_ptr,
                stride_hm,
                N // 2,
                QUARTER,
            )


@triton.jit
def _m_tile(
    e,
    row_start,
    row_end,
    n_block,
    a_desc,
    a_ptr,
    stride_am,
    a_idx_ptr,
    w_desc,
    w_ptr,
    w_hi_ptr,
    w_hi_offset,
    N: tl.constexpr,
    K: tl.constexpr,
    GATHER_A: tl.constexpr,
    TMA: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    B_NK: tl.constexpr,
    W_PAIR: tl.constexpr,
    W_SWAP: tl.constexpr,
    W_OFFSET_UNIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Accumulator(s) of one tile. With W_PAIR the weight is ``[w; w_hi]``,
    stacked along N for B_NK (two accumulators) and along K for B_KN.
    ``w_ptr`` is the weight at the lower address (``w_hi`` with W_SWAP),
    ``w_hi_ptr`` the other, and ``w_desc`` spans both in that order. With
    W_OFFSET_UNIT > 0, ``w_hi_ptr`` is ``w_ptr + w_hi_offset * W_OFFSET_UNIT``."""
    if W_PAIR and B_NK:
        acc, acc_hi = _m_mainloop_stacked_n(
            e,
            row_start,
            row_end,
            n_block * (BLOCK_N // 2),
            a_desc,
            a_ptr,
            stride_am,
            a_idx_ptr,
            w_desc,
            w_ptr,
            w_hi_ptr,
            w_hi_offset,
            N // 2,
            K,
            GATHER_A,
            TMA,
            TMA_GATHER,
            W_SWAP,
            W_OFFSET_UNIT,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
        )
    elif W_PAIR:
        acc = _m_mainloop_stacked_k(
            e,
            row_start,
            row_end,
            n_block * BLOCK_N,
            a_desc,
            a_ptr,
            stride_am,
            a_idx_ptr,
            w_desc,
            w_ptr,
            w_hi_ptr,
            N,
            K // 2,
            GATHER_A,
            TMA,
            TMA_GATHER,
            W_SWAP,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
        )
        acc_hi = acc
    else:
        acc = _m_mainloop(
            e,
            row_start,
            row_end,
            n_block * BLOCK_N,
            a_desc,
            a_ptr,
            stride_am,
            a_idx_ptr,
            w_desc,
            w_ptr,
            N,
            K,
            GATHER_A,
            TMA,
            TMA_GATHER,
            B_NK,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
        )
        acc_hi = acc
    return acc, acc_hi


@triton.jit
def _grouped_gemm_m_kernel(
    a_desc,
    a_ptr,
    stride_am,
    a_idx_ptr,
    w_desc,
    w_ptr,
    w_hi_ptr,
    w_hi_offset: tl.int64,
    c_ptr,
    stride_cm,
    h_ptr,
    stride_hm,
    tile_table_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    GATHER_A: tl.constexpr,
    TMA: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    B_NK: tl.constexpr,
    W_PAIR: tl.constexpr,
    W_SWAP: tl.constexpr,
    W_OFFSET_UNIT: tl.constexpr,
    EPILOGUE: tl.constexpr,
    PERSISTENT: tl.constexpr,
    NUM_SMS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
):
    num_n: tl.constexpr = tl.cdiv(N, BLOCK_N)
    total = tl.load(tile_table_ptr) * num_n
    if PERSISTENT:
        # Consecutive tiles share an M tile, so its gathered rows stay in L2.
        # The epilogue keeps its own tile counter, so under warp specialization
        # it shares only the accumulators with the other partitions.
        epi_tile = tl.program_id(0) - NUM_SMS
        for tile in tl.range(
            tl.program_id(0), total, NUM_SMS, flatten=True, warp_specialize=True
        ):
            e, row_start, row_end = _expert_tile(tile // num_n, tile_table_ptr)
            acc, acc_hi = _m_tile(
                e,
                row_start,
                row_end,
                tile % num_n,
                a_desc,
                a_ptr,
                stride_am,
                a_idx_ptr,
                w_desc,
                w_ptr,
                w_hi_ptr,
                w_hi_offset,
                N,
                K,
                GATHER_A,
                TMA,
                TMA_GATHER,
                B_NK,
                W_PAIR,
                W_SWAP,
                W_OFFSET_UNIT,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
            )
            epi_tile += NUM_SMS
            _, epi_row_start, epi_row_end = _expert_tile(
                epi_tile // num_n, tile_table_ptr
            )
            _m_epilogue(
                acc,
                acc_hi,
                epi_tile % num_n,
                epi_row_start,
                epi_row_end,
                c_ptr,
                stride_cm,
                h_ptr,
                stride_hm,
                N,
                EPILOGUE,
                BLOCK_M,
                BLOCK_N,
                EPILOGUE_SUBTILE,
            )
    else:
        tile = tl.program_id(0)
        if tile < total:
            e, row_start, row_end = _expert_tile(tile // num_n, tile_table_ptr)
            acc, acc_hi = _m_tile(
                e,
                row_start,
                row_end,
                tile % num_n,
                a_desc,
                a_ptr,
                stride_am,
                a_idx_ptr,
                w_desc,
                w_ptr,
                w_hi_ptr,
                w_hi_offset,
                N,
                K,
                GATHER_A,
                TMA,
                TMA_GATHER,
                B_NK,
                W_PAIR,
                W_SWAP,
                W_OFFSET_UNIT,
                BLOCK_M,
                BLOCK_N,
                BLOCK_K,
            )
            _m_epilogue(
                acc,
                acc_hi,
                tile % num_n,
                row_start,
                row_end,
                c_ptr,
                stride_cm,
                h_ptr,
                stride_hm,
                N,
                EPILOGUE,
                BLOCK_M,
                BLOCK_N,
                EPILOGUE_SUBTILE,
            )


# TMA base addresses are 16-byte aligned, and byte strides are multiples of 16
# below 2^40.
_TMA_STRIDE_ALIGNMENT = 16
_TMA_MAX_STRIDE = 1 << 40


def _tma_aligned(*tensors: torch.Tensor) -> bool:
    # Row strides are aligned: D and F are multiples of 8 (see
    # check_scattermoe_inputs), but a view can start anywhere.
    return all(t.data_ptr() % _TMA_STRIDE_ALIGNMENT == 0 for t in tensors)


class _SpanningPointer:
    """Pointer argument at ``tensor`` for loads that reach ``num_bytes`` past
    its start. gfx950 uses 32-bit offsets from a pointer argument unless its
    ``ptr_range`` exceeds 2^31 - 1 bytes."""

    def __init__(self, tensor: torch.Tensor, num_bytes: int):
        self.dtype = tensor.dtype
        self._tensor = tensor
        self._num_bytes = num_bytes

    def data_ptr(self) -> int:
        return self._tensor.data_ptr()

    def ptr_range(self) -> int:
        return self._num_bytes


def _stacked_stride(w: torch.Tensor, w_hi: torch.Tensor) -> int | None:
    """Leading stride, in elements, of a descriptor that reads ``w`` and
    ``w_hi`` in place as one ``(2, *w.shape)`` tensor, or None if TMA cannot
    encode it."""
    offset = w_hi.data_ptr() - w.data_ptr()
    if offset % _TMA_STRIDE_ALIGNMENT != 0 or not 0 <= offset < _TMA_MAX_STRIDE:
        return None
    return offset // w.element_size()


@functools.cache
def _warn_pointer_loads(reason: str) -> None:
    logger.warning(
        f"ScatterMoE: {reason}; the grouped GEMMs that read them use pointer "
        "loads instead of TMA, which is slower"
    )


def _pointer_loads(features: _Features) -> _Features:
    return replace(features, tma=False, tma_gather=False, warp_specialize=False)


def grouped_gemm_m(
    a: torch.Tensor,
    w: torch.Tensor,
    tile_table: torch.Tensor,
    *,
    w_hi: torch.Tensor | None,
    a_idx: torch.Tensor | None,
    b_nk: bool,
    epilogue: int,
    c: torch.Tensor,
    h: torch.Tensor | None,
    role: str,
    features: _Features | None = None,
) -> None:
    """Varlen-M grouped GEMM over expert-sorted rows.

    Grouped row ``r`` of expert ``e`` computes ``a[a_idx[r]] @ W[e]^T`` (B_NK,
    ``W`` is ``(E, N, K)``) or ``a[a_idx[r]] @ W[e]`` (B_KN, ``(E, K, N)``);
    without ``a_idx``, ``a`` is already grouped. ``W`` is ``w``, or with
    ``w_hi`` the row-stacked ``[w; w_hi]``, read in place. TMA reads the pair
    through one descriptor, which needs them a multiple of 16 bytes (below
    2^40) apart; otherwise pointer loads are used.

    EPILOGUE_STORE writes ``c`` ``(M, N)``. EPILOGUE_SWIGLU (B_NK with
    ``w_hi``) writes ``h = [a @ w^T | a @ w_hi^T]`` ``(M, N)`` and
    ``c = silu(gate) * up`` ``(M, N // 2)``. ``tile_table`` holds the M tiles
    of ``m_tile_rows(role)`` rows.
    """
    if features is None:
        features = _features(a.device.index)
    pair = w_hi is not None
    assert epilogue == EPILOGUE_STORE or (pair and b_nk), "SwiGLU needs [w; w_hi]"
    # Read the pair in place, lower address first.
    w_lo, w_up, swap = w, w, False
    w_ptr, w_hi_offset, offset_unit = w, 0, 0
    if pair:
        swap = w_hi.data_ptr() < w.data_ptr()
        w_lo, w_up = (w_hi, w) if swap else (w, w_hi)
        w_ptr = w_lo
        distance = w_up.data_ptr() - w_lo.data_ptr()
        if distance % _TMA_STRIDE_ALIGNMENT == 0:
            # Pointer loads reach w_up from w_lo (see _m_mainloop_stacked_n).
            w_hi_offset = distance // _TMA_STRIDE_ALIGNMENT
            offset_unit = _TMA_STRIDE_ALIGNMENT // w.element_size()
            w_ptr = _SpanningPointer(
                w_lo, distance + w_up.numel() * w_up.element_size()
            )
        if features.tma and _stacked_stride(w_lo, w_up) is None:
            _warn_pointer_loads(
                "the gate and up weights are not a multiple of 16 bytes "
                "(below 2^40) apart in memory"
            )
            features = _pointer_loads(features)
    if features.tma and not _tma_aligned(a, w_lo):
        _warn_pointer_loads("an input or weight is not 16-byte aligned")
        features = _pointer_loads(features)
    E, R, C = w.shape
    num_w_rows = 2 * R if pair else R
    if b_nk:
        N, K = num_w_rows, C
    else:
        K, N = num_w_rows, C
    M = c.size(0)
    # Stacked along K, each weight is reduced in its own BLOCK_K steps.
    cfg = _m_launch_config(features.arch, role, N, R if pair and not b_nk else K)
    gather_a = a_idx is not None
    tma_gather = gather_a and features.tma_gather
    # Warp specialization needs TMA gathers or none (see _Features).
    persistent = features.warp_specialize and (tma_gather or not gather_a)
    block_m, block_n, block_k = cfg.block_m, cfg.block_n, cfg.block_k

    if features.tma:
        a_desc = TensorDescriptor.from_tensor(
            a, [1, block_k] if gather_a else [block_m, block_k]
        )
        if not pair and b_nk:
            w_desc = TensorDescriptor.from_tensor(w.view(E * R, C), [block_n, block_k])
        elif not pair:
            w_desc = TensorDescriptor.from_tensor(w, [1, block_k, block_n])
        elif b_nk:
            # A tile holds block_n // 2 rows of each weight.
            w_desc = TensorDescriptor(
                w_lo,
                [2, E * R, C],
                [_stacked_stride(w_lo, w_up), C, 1],
                [2, block_n // 2, block_k],
            )
        else:
            w_desc = TensorDescriptor(
                w_lo,
                [2, E, R, C],
                [_stacked_stride(w_lo, w_up), R * C, C, 1],
                [1, 1, block_k, block_n],
            )
    else:
        # Pointer loads only; the tensors fill the unused descriptor arguments.
        a_desc, w_desc = a, w

    # An upper bound on the expert-aligned tile count; extra programs exit.
    num_tiles = (triton.cdiv(M, block_m) + E) * triton.cdiv(N, block_n)
    grid = (min(num_tiles, features.num_sms) if persistent else num_tiles,)
    meta = dict(
        N=N,
        K=K,
        GATHER_A=gather_a,
        TMA=features.tma,
        TMA_GATHER=tma_gather,
        B_NK=b_nk,
        W_PAIR=pair,
        W_SWAP=swap,
        W_OFFSET_UNIT=offset_unit,
        EPILOGUE=epilogue,
        PERSISTENT=persistent,
        NUM_SMS=features.num_sms,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        EPILOGUE_SUBTILE=cfg.epilogue_subtile,
        num_warps=cfg.num_warps,
    )
    _launch(
        _grouped_gemm_m_kernel,
        grid,
        tuple(meta.values()),
        cfg.num_stages,
        (
            a_desc,
            a,
            a.stride(0),
            a_idx if gather_a else tile_table,
            w_desc,
            w_ptr,
            w_up,
            w_hi_offset,
            c,
            c.stride(0),
            h if h is not None else c,
            h.stride(0) if h is not None else 0,
            tile_table,
        ),
        meta,
    )


# ----------------------------------------------------------------------------
# varlen-K grouped GEMM (weight gradients): dw[e] = L[rows_e]^T @ R[rows_e]
# ----------------------------------------------------------------------------


@triton.jit
def _k_mainloop(
    start,
    end,
    p0,
    q0,
    l_desc,
    l_ptr,
    stride_lm,
    r_desc,
    r_ptr,
    stride_rm,
    idx_ptr,
    P: tl.constexpr,
    Q: tl.constexpr,
    GATHER_L: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    EXPERT_DESC: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    acc = tl.zeros((BLOCK_P, BLOCK_Q), dtype=tl.float32)
    # An empty expert runs one fully masked step, which writes zeros.
    num_steps = tl.maximum(tl.cdiv(end - start, BLOCK_M), 1)
    tl.assume(num_steps > 0)
    # Exactly one operand is gathered. Its rows past `end` load as zero, which
    # cancels the other operand's rows past `end` (the next expert's). Row
    # indices are loaded one step ahead, off the TMA issue path.
    pad: tl.constexpr = -1 if TMA_GATHER else 0
    # The grouped operand is never read past `end`: a non-finite value of the
    # next expert would reach this gradient through 0 * inf. TMA uses one
    # descriptor per expert that ends at `end`; pointer loads are masked.
    if EXPERT_DESC:
        # A descriptor dimension cannot be empty, so a leading empty expert
        # (end == 0) reads a 1-row view from row 1, which also zero-fills.
        desc_rows = tl.maximum(end, 1)
        row_shift = (end == 0).to(tl.int32)
        if GATHER_L:
            r_expert_desc = tl.make_tensor_descriptor(
                r_ptr,
                shape=[desc_rows, Q],
                strides=[stride_rm, 1],
                block_shape=[BLOCK_M, BLOCK_Q],
            )
        else:
            l_expert_desc = tl.make_tensor_descriptor(
                l_ptr,
                shape=[desc_rows, P],
                strides=[stride_lm, 1],
                block_shape=[BLOCK_M, BLOCK_P],
            )
    offs_m = start + tl.arange(0, BLOCK_M)
    rows = tl.load(idx_ptr + offs_m, mask=offs_m < end, other=pad)
    for i in tl.range(num_steps):
        m0 = start + i * BLOCK_M
        cur_rows = rows
        offs_next = m0 + BLOCK_M + tl.arange(0, BLOCK_M)
        rows = tl.load(idx_ptr + offs_next, mask=offs_next < end, other=pad)
        offs_cur = m0 + tl.arange(0, BLOCK_M)
        m_mask = offs_cur < end
        offs_p = p0 + tl.arange(0, BLOCK_P)
        offs_q = q0 + tl.arange(0, BLOCK_Q)
        if GATHER_L:
            if TMA_GATHER:
                l = l_desc.gather(cur_rows, p0)
            else:
                l = tl.load(
                    l_ptr
                    + cur_rows[:, None].to(tl.int64) * stride_lm
                    + offs_p[None, :],
                    mask=m_mask[:, None] & (offs_p[None, :] < P),
                    other=0.0,
                )
            if EXPERT_DESC:
                r = r_expert_desc.load([m0 + row_shift, q0])
            else:
                r = tl.load(
                    r_ptr
                    + offs_cur[:, None].to(tl.int64) * stride_rm
                    + offs_q[None, :],
                    mask=m_mask[:, None] & (offs_q[None, :] < Q),
                    other=0.0,
                )
        else:
            if EXPERT_DESC:
                l = l_expert_desc.load([m0 + row_shift, p0])
            else:
                l = tl.load(
                    l_ptr
                    + offs_cur[:, None].to(tl.int64) * stride_lm
                    + offs_p[None, :],
                    mask=m_mask[:, None] & (offs_p[None, :] < P),
                    other=0.0,
                )
            if TMA_GATHER:
                r = r_desc.gather(cur_rows, q0)
            else:
                r = tl.load(
                    r_ptr
                    + cur_rows[:, None].to(tl.int64) * stride_rm
                    + offs_q[None, :],
                    mask=m_mask[:, None] & (offs_q[None, :] < Q),
                    other=0.0,
                )
        acc = tl.dot(l.T, r, acc)
    return acc


@triton.jit
def _k_epilogue(
    acc,
    tile,
    dw_ptr,
    dw_hi_ptr,
    P: tl.constexpr,
    Q: tl.constexpr,
    DW_PAIR: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    num_p: tl.constexpr = tl.cdiv(P, BLOCK_P)
    num_q: tl.constexpr = tl.cdiv(Q, BLOCK_Q)
    e = tile // (num_p * num_q)
    rest = tile % (num_p * num_q)
    offs_p = (rest // num_q) * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_q = (rest % num_q) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    out = acc.to(dw_ptr.dtype.element_ty)
    mask = (offs_p[:, None] < P) & (offs_q[None, :] < Q)
    if DW_PAIR:
        # Rows 0 : P // 2 go to dw and the rest to dw_hi, in two masked stores
        # from one base pointer each (per-row base pointers are 10x slower).
        HALF_P: tl.constexpr = P // 2
        offs = (e.to(tl.int64) * HALF_P + offs_p[:, None]) * Q + offs_q[None, :]
        is_hi = offs_p[:, None] >= HALF_P
        tl.store(dw_ptr + offs, out, mask=mask & ~is_hi)
        tl.store(dw_hi_ptr + (offs - HALF_P * Q), out, mask=mask & is_hi)
    else:
        offs = (e.to(tl.int64) * P + offs_p[:, None]) * Q + offs_q[None, :]
        tl.store(dw_ptr + offs, out, mask=mask)


@triton.jit
def _grouped_gemm_k_kernel(
    l_desc,
    l_ptr,
    stride_lm,
    r_desc,
    r_ptr,
    stride_rm,
    idx_ptr,
    dw_ptr,
    dw_hi_ptr,
    expert_offsets_ptr,
    P: tl.constexpr,
    Q: tl.constexpr,
    E: tl.constexpr,
    DW_PAIR: tl.constexpr,
    GATHER_L: tl.constexpr,
    TMA_GATHER: tl.constexpr,
    EXPERT_DESC: tl.constexpr,
    PERSISTENT: tl.constexpr,
    NUM_SMS: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    num_p: tl.constexpr = tl.cdiv(P, BLOCK_P)
    num_q: tl.constexpr = tl.cdiv(Q, BLOCK_Q)
    total = E * num_p * num_q
    if PERSISTENT:
        epi_tile = tl.program_id(0) - NUM_SMS
        for tile in tl.range(
            tl.program_id(0), total, NUM_SMS, flatten=True, warp_specialize=True
        ):
            e = tile // (num_p * num_q)
            rest = tile % (num_p * num_q)
            acc = _k_mainloop(
                tl.load(expert_offsets_ptr + e),
                tl.load(expert_offsets_ptr + e + 1),
                (rest // num_q) * BLOCK_P,
                (rest % num_q) * BLOCK_Q,
                l_desc,
                l_ptr,
                stride_lm,
                r_desc,
                r_ptr,
                stride_rm,
                idx_ptr,
                P,
                Q,
                GATHER_L,
                TMA_GATHER,
                EXPERT_DESC,
                BLOCK_P,
                BLOCK_Q,
                BLOCK_M,
            )
            epi_tile += NUM_SMS
            _k_epilogue(
                acc, epi_tile, dw_ptr, dw_hi_ptr, P, Q, DW_PAIR, BLOCK_P, BLOCK_Q
            )
    else:
        tile = tl.program_id(0)
        e = tile // (num_p * num_q)
        rest = tile % (num_p * num_q)
        acc = _k_mainloop(
            tl.load(expert_offsets_ptr + e),
            tl.load(expert_offsets_ptr + e + 1),
            (rest // num_q) * BLOCK_P,
            (rest % num_q) * BLOCK_Q,
            l_desc,
            l_ptr,
            stride_lm,
            r_desc,
            r_ptr,
            stride_rm,
            idx_ptr,
            P,
            Q,
            GATHER_L,
            TMA_GATHER,
            EXPERT_DESC,
            BLOCK_P,
            BLOCK_Q,
            BLOCK_M,
        )
        _k_epilogue(acc, tile, dw_ptr, dw_hi_ptr, P, Q, DW_PAIR, BLOCK_P, BLOCK_Q)


def grouped_gemm_k(
    l: torch.Tensor,
    r: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    l_idx: torch.Tensor | None,
    r_idx: torch.Tensor | None,
    dw: torch.Tensor,
    dw_hi: torch.Tensor | None,
    role: str,
    features: _Features | None = None,
) -> None:
    """Varlen-K grouped GEMM: ``dW[e] = L_e^T @ R_e`` over the grouped rows of
    expert ``e``. Exactly one of ``l`` and ``r`` is token-ordered and read
    through its index. ``dW`` ``(E, P, Q)`` goes to ``dw``, or split by rows
    into ``dw`` and ``dw_hi``; an expert without rows gets zeros.
    """
    assert (l_idx is None) != (r_idx is None), "exactly one operand is gathered"
    if features is None:
        features = _features(l.device.index)
    gather_l = l_idx is not None
    pair = dw_hi is not None
    if features.tma and not _tma_aligned(l, r):
        _warn_pointer_loads("an input or upstream gradient is not 16-byte aligned")
        features = _pointer_loads(features)
    E, P, Q = dw.shape
    if pair:
        P *= 2
    num_rows = (r if gather_l else l).shape[0]
    cfg = _k_launch_config(
        features.arch, role, P, Q, num_rows >= _LONG_SEGMENT_ROWS * E
    )
    tma_gather = features.tma_gather
    persistent = features.warp_specialize and tma_gather
    block_m, block_p, block_q = cfg.block_m, cfg.block_p, cfg.block_q

    if tma_gather:
        l_desc = TensorDescriptor.from_tensor(
            l, [1, block_p] if gather_l else [block_m, block_p]
        )
        r_desc = TensorDescriptor.from_tensor(
            r, [block_m, block_q] if gather_l else [1, block_q]
        )
    else:
        # Pointer loads only; the tensors fill the unused descriptor arguments.
        l_desc, r_desc = l, r

    if features.tma:
        # The allocator of the device-side descriptors is per thread, and
        # backward runs on autograd's thread, so set it at every launch.
        triton.set_allocator(_descriptor_workspace)
    num_tiles = E * triton.cdiv(P, block_p) * triton.cdiv(Q, block_q)
    grid = (min(num_tiles, features.num_sms) if persistent else num_tiles,)
    meta = dict(
        P=P,
        Q=Q,
        E=E,
        DW_PAIR=pair,
        GATHER_L=gather_l,
        TMA_GATHER=tma_gather,
        EXPERT_DESC=features.tma,
        PERSISTENT=persistent,
        NUM_SMS=features.num_sms,
        BLOCK_P=block_p,
        BLOCK_Q=block_q,
        BLOCK_M=block_m,
        num_warps=cfg.num_warps,
    )
    _launch(
        _grouped_gemm_k_kernel,
        grid,
        tuple(meta.values()),
        cfg.num_stages,
        (
            l_desc,
            l,
            l.stride(0),
            r_desc,
            r,
            r.stride(0),
            l_idx if gather_l else r_idx,
            dw,
            dw_hi if pair else dw,
            expert_offsets,
        ),
        meta,
    )
