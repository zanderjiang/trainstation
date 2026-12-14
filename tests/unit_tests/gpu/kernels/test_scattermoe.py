# Copyright (c) 2026, trainstation team

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from torchtitan.kernels import KernelBackend
from torchtitan.kernels.functional.scattermoe import (
    scattermoe_experts,
    triton_implementation,
)
from torchtitan.kernels.functional.scattermoe.triton_implementation import grouped_gemm
from torchtitan.kernels.functional.scattermoe.triton_implementation.elementwise import (
    token_gather_sum,
)
from torchtitan.kernels.functional.scattermoe.triton_implementation.routing import (
    routing_metadata,
)
from torchtitan.kernels.utils import is_triton_available


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_triton_available(),
    reason="ScatterMoE kernels need a GPU and triton",
)

_NAMES = ("out", "dx", "dw_gate", "dw_up", "dw_down", "dscores")

# (T, D, F, E, K): non-power-of-2 dims, empty experts, a single token, the
# Qwen3-30B-A3B expert shape, and long expert segments.
_SHAPES = [
    (256, 256, 128, 8, 2),
    (1000, 512, 192, 16, 4),
    (777, 1024, 384, 64, 8),
    (300, 136, 40, 12, 3),
    (5, 64, 32, 32, 4),
    (1, 128, 64, 8, 2),
    (2048, 2048, 768, 128, 8),
    (2600, 264, 136, 4, 2),
]


def _code_paths() -> list[str]:
    """The kernel code paths this GPU can exercise: its own, plus the
    pointer-gather (sm90) and non-persistent (generic) paths where possible."""
    if not torch.cuda.is_available():
        return ["native"]
    arch = grouped_gemm._features(torch.cuda.current_device()).arch
    paths = ["native"]
    if arch == "sm100":
        paths.append("sm90")
    if arch in ("sm100", "sm90"):
        paths.append("other")
    return paths


@pytest.fixture
def code_path(request, monkeypatch):
    path = request.param
    if path != "native":
        native = grouped_gemm._features(torch.cuda.current_device())
        forced = grouped_gemm._Features(
            tma=path == "sm90",
            tma_gather=False,
            warp_specialize=path == "sm90",
            num_sms=native.num_sms,
            arch=path,
        )
        monkeypatch.setattr(grouped_gemm, "_features", lambda device_index: forced)
    if path == "amd" and torch.version.hip is None:
        # NVIDIA stages the fp32 dh epilogue through shared memory (gfx950
        # stores from registers), so store the 256 x 256 tile in two halves.
        cfg = grouped_gemm._M_CONFIGS["amd"]["dh"]
        monkeypatch.setitem(
            grouped_gemm._M_CONFIGS["amd"], "dh", replace(cfg, epilogue_subtile=2)
        )
        grouped_gemm._m_launch_config.cache_clear()
        request.addfinalizer(grouped_gemm._m_launch_config.cache_clear)
    return path


def _make_inputs(T, D, F_, E, K, *, seed=0, routing="random"):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, D, device="cuda", generator=g).bfloat16()
    gate = (torch.randn(E, F_, D, device="cuda", generator=g) / D**0.5).bfloat16()
    up = (torch.randn(E, F_, D, device="cuda", generator=g) / D**0.5).bfloat16()
    down = (torch.randn(E, D, F_, device="cuda", generator=g) / F_**0.5).bfloat16()
    logits = torch.randn(T, E, device="cuda", generator=g)
    if routing == "one_expert_hot":
        # Every token picks expert 0 first: one long group, many short ones.
        logits[:, 0] += 100.0
    scores, ids = torch.softmax(logits, dim=-1).topk(K, dim=-1)
    counts = torch.bincount(ids.view(-1), minlength=E)
    grad_out = torch.randn(T, D, device="cuda", generator=g).bfloat16()
    return x, gate, up, down, scores, ids, counts, grad_out


def _run(fn, x, gate, up, down, scores, ids, counts, grad_out, dtype):
    leaves = [
        t.detach().to(dtype).requires_grad_() for t in (x, gate, up, down, scores)
    ]
    out = fn(*leaves, ids, counts)
    out.backward(grad_out.to(dtype))
    return [out.detach()] + [t.grad for t in leaves]


def _reference(x, gate, up, down, scores, ids, counts):
    """Per-expert loop in the input dtype (fp64 for the oracle)."""
    out = torch.zeros_like(x)
    for e in range(gate.size(0)):
        t, k = torch.where(ids == e)
        if t.numel() == 0:
            continue
        y = (F.silu(x[t] @ gate[e].T) * (x[t] @ up[e].T)) @ down[e].T
        out = out.index_add(0, t, y * scores[t, k, None])
    return out


def _rel(a: torch.Tensor, b: torch.Tensor, dim=None) -> torch.Tensor:
    a, b = a.double(), b.double()
    if dim is None:
        return (a - b).norm() / b.norm().clamp_min(1e-30)
    return (a - b).norm(dim=dim) / b.norm(dim=dim).clamp_min(1e-30)


def _check_against_oracle(results, oracle, baseline):
    for name, got, ref, base in zip(_NAMES, results, oracle, baseline):
        err = _rel(got, ref).item()
        base_err = _rel(base, ref).item()
        # The bf16 inputs of each GEMM give ~4e-3; the kernels round
        # differently from the eager path, but not by much.
        assert err < max(
            2.0 * base_err, 5e-3
        ), f"{name}: rel err {err:.3e}, bf16 baseline {base_err:.3e}"
    # A bug that touches a single row or expert hides in a global norm: bound
    # every token row of out / dx and every expert of the weight gradients.
    for name, got, ref, dim in (
        ("out", results[0], oracle[0], 1),
        ("dx", results[1], oracle[1], 1),
        ("dw_gate", results[2].flatten(1), oracle[2].flatten(1), 1),
        ("dw_up", results[3].flatten(1), oracle[3].flatten(1), 1),
        ("dw_down", results[4].flatten(1), oracle[4].flatten(1), 1),
    ):
        nonzero = ref.double().norm(dim=dim) > 0
        worst = _rel(got, ref, dim=dim)[nonzero].max().item() if nonzero.any() else 0.0
        assert worst < 5e-2, f"{name}: worst row/expert rel err {worst:.3e}"
        assert torch.all(
            got[~nonzero] == 0
        ), f"{name}: rows/experts without tokens must be exactly zero"


@pytest.mark.parametrize("code_path", _code_paths(), indirect=True)
@pytest.mark.parametrize(
    "shape", _SHAPES, ids=lambda s: "T{}_D{}_F{}_E{}_K{}".format(*s)
)
def test_matches_fp64_oracle(code_path, shape):
    inputs = _make_inputs(*shape)
    results = _run(scattermoe_experts, *inputs, torch.bfloat16)
    oracle = _run(_reference, *inputs, torch.float64)
    baseline = _run(_reference, *inputs, torch.bfloat16)
    _check_against_oracle(results, oracle, baseline)


@pytest.mark.parametrize("code_path", _code_paths(), indirect=True)
def test_one_expert_hot(code_path):
    inputs = _make_inputs(512, 256, 128, 16, 4, routing="one_expert_hot")
    assert inputs[6][0] == 512
    results = _run(scattermoe_experts, *inputs, torch.bfloat16)
    oracle = _run(_reference, *inputs, torch.float64)
    baseline = _run(_reference, *inputs, torch.bfloat16)
    _check_against_oracle(results, oracle, baseline)


def test_matches_torch_backend():
    inputs = _make_inputs(777, 1024, 384, 64, 8)
    results = _run(scattermoe_experts, *inputs, torch.bfloat16)
    torch_results = _run(
        lambda *args: scattermoe_experts(*args, kernel_backend=KernelBackend.torch),
        *inputs,
        torch.bfloat16,
    )
    for name, got, ref in zip(_NAMES, results, torch_results):
        assert _rel(got, ref).item() < 1e-2, name


@pytest.mark.parametrize("code_path", _code_paths(), indirect=True)
def test_bitwise_deterministic(code_path):
    inputs = _make_inputs(1000, 512, 192, 16, 4)
    first = _run(scattermoe_experts, *inputs, torch.bfloat16)
    second = _run(scattermoe_experts, *inputs, torch.bfloat16)
    for name, a, b in zip(_NAMES, first, second):
        assert torch.equal(a, b), name


@pytest.mark.parametrize("code_path", _code_paths(), indirect=True)
@pytest.mark.parametrize("D, F_", [(256, 128), (264, 40)])
@pytest.mark.parametrize(
    "poison", ["x_nan", "x_inf", "dout_inf", "next_expert_weights_nan"]
)
@pytest.mark.parametrize("leading_empty_expert", [False, True])
@pytest.mark.parametrize("T", [200, 3300])
def test_non_finite_stays_in_its_expert(
    code_path, D, F_, poison, leading_empty_expert, T
):
    """A non-finite value in one expert's rows or weights must not reach
    another expert's gradient (e.g. through 0 * inf in a tile that runs past
    the expert's last row), as in the default path. T=3300 reaches the
    long-segment configs."""
    torch.manual_seed(0)
    E = 3
    x = torch.randn(T, D, device="cuda").bfloat16()
    gate = (torch.randn(E, F_, D, device="cuda") / D**0.5).bfloat16()
    up = (torch.randn(E, F_, D, device="cuda") / D**0.5).bfloat16()
    down = (torch.randn(E, D, F_, device="cuda") / F_**0.5).bfloat16()
    # Expert 0: the first half of the rows (ending in a partial tile), expert
    # 1: the second half, expert 2: none; or expert 0: none, expert 1: all
    # rows, poisoned at grouped row 0.
    ids = torch.zeros(T, 1, dtype=torch.long, device="cuda")
    ids[T // 2 :] = 1
    poisoned = T // 2
    if leading_empty_expert:
        ids[:] = 1
        poisoned = 0
    scores = torch.rand(T, 1, device="cuda")
    counts = torch.bincount(ids.view(-1), minlength=E)
    grad_out = torch.randn(T, D, device="cuda").bfloat16()
    if poison == "x_nan":
        x[poisoned, 3] = float("nan")
    elif poison == "x_inf":
        x[poisoned, 3] = float("inf")
    elif poison == "dout_inf":
        grad_out[poisoned, 3] = float("inf")
    else:
        # The empty expert after expert 1, whose weights are never used.
        gate[2] = float("nan")
        up[2] = float("nan")
        down[2] = float("nan")
    inputs = (x, gate, up, down, scores, ids, counts, grad_out)
    results = _run(scattermoe_experts, *inputs, torch.bfloat16)
    torch_results = _run(
        lambda *args: scattermoe_experts(*args, kernel_backend=KernelBackend.torch),
        *inputs,
        torch.bfloat16,
    )
    for name, got, ref in zip(_NAMES, results, torch_results):
        # The same tokens and experts are non-finite as in the default path.
        rows = (
            lambda t: (~torch.isfinite(t)).flatten(1).any(1)
            if t.dim() > 1
            else ~torch.isfinite(t)
        )
        assert torch.equal(rows(got), rows(ref)), name
    for dw in results[2:5]:
        assert torch.isfinite(dw[0]).all()


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("T, D, K", [(777, 1000, 8), (64, 136, 2)])
def test_combine_is_correctly_rounded(T, D, K, weighted):
    """With fp32 accumulation the combine's bf16 output is the fp64 sum
    rounded once, up to the fp32 error. The end-to-end gate is too loose to
    catch bf16 accumulation."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    y = torch.randn(T * K, D, device="cuda", generator=gen).to(torch.bfloat16)
    weights = torch.rand(T * K, device="cuda", generator=gen) if weighted else None
    rev = torch.randperm(T * K, device="cuda", generator=gen)
    out = torch.empty(T, D, device="cuda", dtype=torch.bfloat16)
    token_gather_sum(y, weights, rev, out, K)

    terms = y.double()[rev].view(T, K, D)
    if weighted:
        terms = terms * weights.double().view(T, K, 1)
    exact = terms.sum(dim=1)
    # |fp32 sum - exact| <= K * 2**-24 * sum(|terms|), then one bf16 rounding
    _, exponent = torch.frexp(torch.maximum(exact.abs(), out.double().abs()))
    half_ulp = torch.ldexp(torch.ones_like(exact), exponent - 9)
    bound = half_ulp + K * 2.0**-24 * terms.abs().sum(dim=1)
    excess = (out.double() - exact).abs() - bound
    assert excess.max().item() <= 0, f"{(excess > 0).sum().item()} elements"


def _routing_ids(T, E, K, routing, gen):
    if routing == "topk":
        return torch.randn(T, E, device="cuda", generator=gen).topk(K, dim=-1).indices
    if routing == "one_expert":
        return torch.full((T, K), E - 1, device="cuda", dtype=torch.long)
    # Repeated experts within a token: only the slot index breaks ties.
    return torch.randint(0, E, (T, K), device="cuda", generator=gen)


@pytest.mark.parametrize(
    "T, E, K, routing",
    [
        (1, 1, 1, "topk"),
        (5, 32, 4, "topk"),
        (300, 12, 3, "topk"),
        (777, 64, 8, "repeats"),
        (4096, 128, 8, "topk"),
        (4096, 128, 8, "one_expert"),
        (8192, 512, 10, "topk"),
        (2048, 1024, 8, "repeats"),
        (3, 2048, 8, "topk"),
        (65536, 8, 2, "topk"),
    ],
)
def test_routing_matches_stable_argsort(T, E, K, routing):
    """The counting sort puts the slots in the order of a stable argsort: one
    block or thousands, 256- and 512-slot blocks, empty and overfull experts."""
    gen = torch.Generator(device="cuda").manual_seed(0)
    ids = _routing_ids(T, E, K, routing, gen)
    M = T * K
    offsets = torch.empty(E + 1, dtype=torch.int32, device="cuda")
    x_idx, s_idx, rev = (
        torch.empty(M, dtype=torch.int32, device="cuda") for _ in range(3)
    )
    routing_metadata(ids, offsets, x_idx, s_idx, rev)

    order = torch.argsort(ids.view(-1), stable=True)
    counts = torch.bincount(ids.view(-1), minlength=E)
    assert torch.equal(offsets, F.pad(counts.cumsum(0), (1, 0)).int())
    assert torch.equal(s_idx, order.int())
    assert torch.equal(x_idx, (order // K).int())
    assert torch.equal(rev[order], torch.arange(M, device="cuda", dtype=torch.int32))


@pytest.mark.parametrize("block_m", [64, 128, 256])
def test_m_tile_table(block_m):
    counts = torch.tensor([0, 1, 255, 256, 257, 0, 1000, 0], device="cuda")
    offsets = F.pad(counts.cumsum(0), (1, 0)).int()
    M, E = int(counts.sum()), counts.numel()
    table = torch.empty(
        grouped_gemm.m_tile_table_size(M, E, block_m),
        dtype=torch.int32,
        device="cuda",
    )
    grouped_gemm.m_tile_table(offsets, table, block_m)
    starts, ends = offsets[:-1].tolist(), offsets[1:].tolist()
    tiles = [
        (e, row, ends[e])
        for e in range(E)
        for row in range(starts[e], ends[e], block_m)
    ]
    assert table[0].item() == len(tiles)
    assert table[1 : 1 + 3 * len(tiles)].view(-1, 3).tolist() == [
        list(t) for t in tiles
    ]


def test_no_tokens():
    x, gate, up, down, scores, ids, counts, grad_out = _make_inputs(0, 64, 32, 4, 2)
    results = _run(
        scattermoe_experts,
        x,
        gate,
        up,
        down,
        scores,
        ids,
        counts,
        grad_out,
        torch.bfloat16,
    )
    assert results[0].shape == (0, 64)
    for name, t in zip(_NAMES, results):
        assert torch.all(t == 0), name


def test_rejects_bad_inputs():
    x, gate, up, down, scores, ids, counts, _ = _make_inputs(16, 64, 32, 4, 2)
    with pytest.raises(ValueError, match="bf16"):
        scattermoe_experts(x.float(), gate, up, down, scores, ids, counts)
    with pytest.raises(ValueError, match="inconsistent expert shapes"):
        scattermoe_experts(x, gate, up, down[:, :, :16], scores, ids, counts)
    with pytest.raises(ValueError, match="multiples of 8"):
        scattermoe_experts(
            x[:, :60], gate[:, :, :60], up[:, :, :60], down[:, :60], scores, ids, counts
        )
    with pytest.raises(ValueError, match="num_tokens_per_expert_E"):
        scattermoe_experts(x, gate, up, down, scores, ids, counts[:3])
    with pytest.raises(ValueError, match="inconsistent expert shapes"):
        scattermoe_experts(x, gate, up[:, :16], down, scores, ids, counts)
    with pytest.raises(ValueError, match="top_k"):
        scattermoe_experts(x, gate, up, down, scores[:, :0], ids[:, :0], counts)


# ----------------------------------------------------------------------------
# Exact arithmetic: with operands in {-1, 0, 1} every fp32 partial sum of a
# grouped GEMM is an integer, so its result does not depend on the reduction
# order and must equal the FP64 result rounded to bf16, bit for bit.
# ----------------------------------------------------------------------------

# (T, D, F, E, K, number of experts that get tokens). D and F are multiples of
# 8 but not of any tile size.
_EXACT_SHAPES = {
    # Every dim smaller than a tile.
    "tails": (300, 136, 40, 12, 3, 12),
    # Several tiles per dim, each ending in a tail; [dW_gate; dW_up] tiles
    # straddle the two outputs.
    "multi_tile": (700, 1032, 392, 16, 4, 16),
    # 120 of 128 experts without tokens.
    "mostly_empty": (1000, 520, 200, 128, 2, 8),
    # At least _LONG_SEGMENT_ROWS rows per expert (long-segment dW configs).
    "long_segments": (2600, 264, 136, 2, 2, 2),
}


def _exact_code_paths() -> list[str]:
    """``_code_paths`` plus, on NVIDIA GPUs, the amd tile configs (on pointer
    loads)."""
    paths = _code_paths()
    if "other" in paths:
        paths.append("amd")
    return paths


def _ternary(shape, gen) -> torch.Tensor:
    return torch.randint(-1, 2, shape, device="cuda", generator=gen).bfloat16()


def _off_by_two_bytes(t: torch.Tensor) -> torch.Tensor:
    """A contiguous copy of ``t`` that starts 2 bytes past a 16-byte boundary."""
    buf = torch.empty(t.numel() + 8, device=t.device, dtype=t.dtype)
    return buf[1 : 1 + t.numel()].view_as(t).copy_(t)


def _gate_up_weights(E, F_, D, layout, gen):
    """Gate and up weights with values in {-1, 0, 1}, placed in memory as
    ``layout`` says."""
    values = _ternary((2, E, F_, D), gen)
    if layout == "separate":
        return values[0].clone(), values[1].clone()
    n = E * F_ * D
    # 2^31 bytes between the weights of the "far" layouts.
    gap = (1 << 30) if layout.startswith("far") else 0
    buf = torch.empty(2 * n + gap + 8, device="cuda", dtype=torch.bfloat16)
    gate_start, up_start = {
        "gate_first": (0, n),
        "up_first": (n, 0),
        # 2 bytes off a multiple of 16.
        "misaligned": (0, n + 1),
        # Both 2 bytes past a 16-byte boundary, a multiple of 16 bytes apart.
        "unaligned": (1, n + 1),
        "far": (0, n + gap),
        "far_up_first": (n + gap, 0),
    }[layout]
    gate = buf[gate_start : gate_start + n].view(E, F_, D).copy_(values[0])
    up = buf[up_start : up_start + n].view(E, F_, D).copy_(values[1])
    return gate, up


class _ExactProblem:
    """Operands of every grouped GEMM role for one routing, and the exact
    per-expert reference. With the ``unaligned`` layout, the token-ordered
    operands and the down weight also start 2 bytes past a 16-byte boundary."""

    def __init__(self, shape: str, layout: str = "separate"):
        T, D, F_, E, K, num_active = _EXACT_SHAPES[shape]
        gen = torch.Generator(device="cuda").manual_seed(0)
        self.dims = (T, D, F_, E, K)
        # The active experts are spread over 0 .. E - 1 and include the last.
        active = torch.arange(num_active, device="cuda") * (E // num_active)
        active += E // num_active - 1
        picks = torch.rand(T, num_active, device="cuda", generator=gen).topk(K)[1]
        ids = active[picks]
        (
            self.offsets,
            self.x_idx,
            _,
            _,
            self.tables,
        ) = triton_implementation._routing_metadata(ids, E)
        M = T * K
        self.gate, self.up = _gate_up_weights(E, F_, D, layout, gen)
        self.down = _ternary((E, D, F_), gen)
        # Token-ordered (read through x_idx) and grouped operands.
        self.x_TD = _ternary((T, D), gen)
        self.dout_TD = _ternary((T, D), gen)
        self.act_MF = _ternary((M, F_), gen)
        self.dh_M2F = _ternary((M, 2 * F_), gen)
        if layout == "unaligned":
            self.down, self.x_TD, self.dout_TD = map(
                _off_by_two_bytes, (self.down, self.x_TD, self.dout_TD)
            )

    def empty(self, *shape, dtype=torch.bfloat16) -> torch.Tensor:
        # NaN, so an element the kernel does not write fails the comparison.
        return torch.full(shape, float("nan"), device="cuda", dtype=dtype)

    def rows(self, fn, dtype=torch.bfloat16) -> torch.Tensor:
        """``fn(e, rows of expert e)`` in FP64 over the grouped rows."""
        bounds = self.offsets.tolist()
        return torch.cat(
            [fn(e, slice(bounds[e], bounds[e + 1])) for e in range(len(bounds) - 1)]
        ).to(dtype)

    def experts(self, fn) -> torch.Tensor:
        """``fn(rows of expert e)`` in FP64, stacked over the experts."""
        bounds = self.offsets.tolist()
        return torch.stack(
            [fn(slice(bounds[e], bounds[e + 1])) for e in range(len(bounds) - 1)]
        ).bfloat16()


def _check_gate_up_and_dx(p: _ExactProblem) -> None:
    T, D, F_, E, K = p.dims
    M = T * K
    gate, up = p.gate.double(), p.up.double()
    x_MD = p.x_TD[p.x_idx.long()].double()

    act, h = p.empty(M, F_), p.empty(M, 2 * F_)
    grouped_gemm.grouped_gemm_m(
        p.x_TD,
        p.gate,
        p.tables["gate_up"],
        w_hi=p.up,
        a_idx=p.x_idx,
        b_nk=True,
        epilogue=grouped_gemm.EPILOGUE_SWIGLU,
        c=act,
        h=h,
        role="gate_up",
    )
    h_ref = p.rows(lambda e, r: torch.cat([x_MD[r] @ gate[e].T, x_MD[r] @ up[e].T], 1))
    assert torch.equal(h, h_ref), "gate_up: saved pre-activation"
    # The sigmoid is not exact: within an ulp of the activation of the saved h.
    act_ref = F.silu(h_ref[:, :F_].double()) * h_ref[:, F_:].double()
    assert torch.isfinite(act).all()
    assert _rel(act, act_ref).item() < 4e-3, "gate_up: activation"

    dx = p.empty(M, D)
    grouped_gemm.grouped_gemm_m(
        p.dh_M2F,
        p.gate,
        p.tables["dx"],
        w_hi=p.up,
        a_idx=None,
        b_nk=False,
        epilogue=grouped_gemm.EPILOGUE_STORE,
        c=dx,
        h=None,
        role="dx",
    )
    dh = p.dh_M2F.double()
    dx_ref = p.rows(lambda e, r: dh[r, :F_] @ gate[e] + dh[r, F_:] @ up[e])
    assert torch.equal(dx, dx_ref), "dx"


@pytest.mark.parametrize("code_path", _exact_code_paths(), indirect=True)
@pytest.mark.parametrize("shape", list(_EXACT_SHAPES))
def test_grouped_gemms_are_exact(code_path, shape):
    """Every grouped GEMM, bit for bit: gathered and grouped operands, tiles
    that end in the middle of an expert / of a dim, experts without rows."""
    _check_grouped_gemms(_ExactProblem(shape))


@pytest.mark.parametrize("code_path", _exact_code_paths(), indirect=True)
def test_grouped_gemms_unaligned_operands(code_path):
    """Contiguous views that start 2 bytes past a 16-byte boundary cannot be
    TMA bases; those GEMMs use pointer loads."""
    _check_grouped_gemms(_ExactProblem("multi_tile", "unaligned"))


def _check_grouped_gemms(p: _ExactProblem) -> None:
    T, D, F_, E, K = p.dims
    M = T * K
    down = p.down.double()
    _check_gate_up_and_dx(p)

    # down: grouped act @ W_down^T
    y = p.empty(M, D)
    grouped_gemm.grouped_gemm_m(
        p.act_MF,
        p.down,
        p.tables["down"],
        w_hi=None,
        a_idx=None,
        b_nk=True,
        epilogue=grouped_gemm.EPILOGUE_STORE,
        c=y,
        h=None,
        role="down",
    )
    act = p.act_MF.double()
    assert torch.equal(y, p.rows(lambda e, r: act[r] @ down[e].T)), "down"

    # dh: gathered output gradient @ W_down, in fp32 as in backward
    da = p.empty(M, F_, dtype=torch.float32)
    grouped_gemm.grouped_gemm_m(
        p.dout_TD,
        p.down,
        p.tables["dh"],
        w_hi=None,
        a_idx=p.x_idx,
        b_nk=False,
        epilogue=grouped_gemm.EPILOGUE_STORE,
        c=da,
        h=None,
        role="dh",
    )
    dout_MD = p.dout_TD[p.x_idx.long()].double()
    da_ref = p.rows(lambda e, r: dout_MD[r] @ down[e], dtype=torch.float32)
    assert torch.equal(da, da_ref), "dh"

    # dW_down: gathered output gradient^T @ grouped act
    dw_down = p.empty(E, D, F_)
    grouped_gemm.grouped_gemm_k(
        p.dout_TD,
        p.act_MF,
        p.offsets,
        l_idx=p.x_idx,
        r_idx=None,
        dw=dw_down,
        dw_hi=None,
        role="dw_down",
    )
    assert torch.equal(dw_down, p.experts(lambda r: dout_MD[r].T @ act[r])), "dw_down"

    # [dW_gate; dW_up]: grouped dh^T @ gathered x
    dw_gate, dw_up = p.empty(E, F_, D), p.empty(E, F_, D)
    grouped_gemm.grouped_gemm_k(
        p.dh_M2F,
        p.x_TD,
        p.offsets,
        l_idx=None,
        r_idx=p.x_idx,
        dw=dw_gate,
        dw_hi=dw_up,
        role="dw_gate_up",
    )
    dh = p.dh_M2F.double()
    x_MD = p.x_TD[p.x_idx.long()].double()
    assert torch.equal(dw_gate, p.experts(lambda r: dh[r, :F_].T @ x_MD[r])), "dw_gate"
    assert torch.equal(dw_up, p.experts(lambda r: dh[r, F_:].T @ x_MD[r])), "dw_up"


@pytest.mark.parametrize("code_path", _exact_code_paths(), indirect=True)
@pytest.mark.parametrize(
    "layout", ["gate_first", "up_first", "misaligned", "far", "far_up_first"]
)
def test_gate_up_weights_anywhere_in_memory(code_path, layout):
    """The gate / up GEMMs read the gate and up weights in place: in either
    order, at an offset that is not a valid TMA stride (pointer loads), and
    over 2^31 bytes apart (64-bit offsets on gfx950)."""
    p = _ExactProblem("multi_tile", layout)
    lo, hi = (p.up, p.gate) if layout.endswith("up_first") else (p.gate, p.up)
    stride = grouped_gemm._stacked_stride(lo, hi)
    assert (stride is None) == (layout == "misaligned")
    assert grouped_gemm._stacked_stride(hi, lo) is None
    _check_gate_up_and_dx(p)
