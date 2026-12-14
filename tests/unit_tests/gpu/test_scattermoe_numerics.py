# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-token numerics of the ScatterMoE routed experts against an FP64 oracle.

ScatterMoE keeps ``dy @ W2_e`` in fp32 and rounds ``s * a'`` to bf16, where the
default path rounds ``a' @ W2_e^T`` and ``s * dy``, so the two are not bitwise
equal. Against FP64 results from the same bf16 inputs and weights:

- Outputs and weight gradients: the max, per-token and per-expert errors are
  within twice the default path's plus a rounding floor. An expert without
  tokens gets an exactly zero gradient.
- Score gradient, per slot (t, k) with expert e:
  ``|ds - ds64| <= 2 |ds_default - ds64| + 4u sqrt(sum_i (dy_ti y_i)^2 +
  sum_j (g_j a'_j)^2)`` with u = 2^-8, y = a' W2_e^T and g = dy_t W2_e. The
  second term is about 7 standard deviations of one bf16 rounding of y or a'.
- Router logits: the ``ds`` tolerance through the router's Jacobian.
"""

import copy

import pytest

pytest.importorskip("triton")

import torch
import torch.nn.functional as F

from torchtitan.models.common.moe import GroupedExperts, RoutedExperts
from torchtitan.models.common.token_dispatcher import LocalTokenDispatcher
from torchtitan.overrides.scattermoe import scattermoe_routed_experts

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# Shape suffix legend:
#   T = num tokens, D = model dimension, F = expert hidden dimension,
#   E = num experts, K = top-k, N = routed slots (T * K)

_BF16_UNIT_ROUNDOFF = 2.0**-8
_SHAPES = {
    "small": (512, 256, 128, 16, 4),
    "qwen3_30b": (4096, 2048, 768, 128, 8),  # Qwen3-30B-A3B experts
}


def _config(D, F_, E, K):
    return RoutedExperts.Config(
        inner_experts=GroupedExperts.Config(dim=D, hidden_dim=F_, num_experts=E),
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=E, top_k=K),
    )


def _modules(D, F_, E, K, seed=0):
    """The default and the ScatterMoE routed experts with the same weights."""
    torch.manual_seed(seed)
    stock = _config(D, F_, E, K).build().cuda()
    with torch.no_grad():
        for p in stock.parameters():
            p.normal_(0, 0.02)
    scatter = scattermoe_routed_experts(_config(D, F_, E, K)).build().cuda()
    scatter.load_state_dict(stock.state_dict())
    return stock, scatter


def _logical_grads(module) -> dict[str, torch.Tensor]:
    """Weight gradients under the checkpoint keys."""
    grads = copy.deepcopy(module)
    with torch.no_grad():
        for src, dst in zip(module.parameters(), grads.parameters(), strict=True):
            dst.copy_(src.grad)
    return {k.rsplit(".", 1)[-1]: v for k, v in grads.state_dict().items()}


def _routing(T, D, E, K, kind, seed):
    """Router logits, the selected experts and the upstream gradient.

    ``skewed`` sends most slots to a few hot experts; ``sparse`` leaves all but
    max(K, E // 16) experts without tokens.
    """
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x_TD = torch.randn(T, D, device="cuda", dtype=torch.bfloat16, generator=gen)
    logits_TE = torch.randn(T, E, device="cuda", generator=gen)
    if kind == "skewed":
        logits_TE += 3 * torch.randn(E, device="cuda", generator=gen)
        logits_TE[:, :2] += 4
    elif kind == "sparse":
        logits_TE[:, max(K, E // 16) :] = -1e4
    ids_TK = torch.softmax(logits_TE, -1).topk(K, dim=-1).indices
    counts_E = torch.bincount(ids_TK.view(-1), minlength=E)
    grad_out_TD = torch.randn(T, D, device="cuda", dtype=torch.bfloat16, generator=gen)
    return x_TD, logits_TE, ids_TK, counts_E, grad_out_TD


def _weights(module) -> dict[str, torch.Tensor]:
    """The bf16 expert weights both implementations compute with, under the
    checkpoint keys."""
    return {k.rsplit(".", 1)[-1]: v.bfloat16() for k, v in module.state_dict().items()}


def _scores(logits_TE, ids_TK, route_norm):
    """Softmax scores of the selected experts; with route_norm they are
    renormalized to sum to 1, as in the Qwen3 router."""
    scores_TK = torch.softmax(logits_TE, -1).gather(-1, ids_TK)
    if route_norm:
        scores_TK = scores_TK / (scores_TK.sum(-1, keepdim=True) + 1e-20)
    return scores_TK


def _run(module, x_TD, logits_TE, ids_TK, counts_E, grad_out_TD, route_norm=False):
    module.zero_grad(set_to_none=True)
    x = x_TD.clone().requires_grad_()
    logits = logits_TE.clone().requires_grad_()
    scores_TK = _scores(logits, ids_TK, route_norm)
    scores_TK.retain_grad()
    out_TD = module(x, scores_TK, ids_TK, counts_E)
    out_TD.backward(grad_out_TD)
    return dict(
        out=out_TD.detach(),
        dx=x.grad,
        ds=scores_TK.grad,
        dlogits=logits.grad,
        **_logical_grads(module),
    )


def _fp64_reference(weights, x_TD, logits_TE, ids_TK, grad_out_TD, route_norm=False):
    """FP64 routed experts from the same bf16 values, plus per slot the
    rounding scales of the error model: sum_i (dy_ti y_i)^2 over D and
    sum_j (g_j a'_j)^2 over F, and sum_j |g_j a'_j|. ``jacobian_TE`` is ``p`` without route_norm
    and the normalized scores of the selected experts (0 elsewhere) with it:
    either way ``dlogit_e = jacobian_e (ds_e [e selected] - sum_k s_k ds_k)``.
    """
    w1 = weights["w1_EFD"].double().requires_grad_()
    w3 = weights["w3_EFD"].double().requires_grad_()
    w2 = weights["w2_EDF"].double().requires_grad_()
    x = x_TD.double().requires_grad_()
    logits = logits_TE.double().requires_grad_()
    T, K = ids_TK.shape
    E = w1.shape[0]
    scores_TK = _scores(logits, ids_TK, route_norm)
    scores_TK.retain_grad()
    slot_expert_N = ids_TK.reshape(-1)
    slot_token_N = torch.arange(T * K, device="cuda") // K
    out = torch.zeros(T, w2.shape[1], device="cuda", dtype=torch.float64)
    dy = grad_out_TD.double()
    y_scale_N = torch.zeros(T * K, device="cuda", dtype=torch.float64)
    g_scale_N = torch.zeros_like(y_scale_N)
    g_abs_N = torch.zeros_like(y_scale_N)
    for e in range(E):
        rows = (slot_expert_N == e).nonzero().squeeze(1)
        if rows.numel() == 0:
            continue
        x_e = x[slot_token_N[rows]]
        a_e = F.silu(x_e @ w1[e].T) * (x_e @ w3[e].T)
        y_e = a_e @ w2[e].T
        out = out.index_add(
            0, slot_token_N[rows], y_e * scores_TK.reshape(-1)[rows, None]
        )
        with torch.no_grad():
            dy_e = dy[slot_token_N[rows]]
            y_scale_N[rows] = (dy_e * y_e).square().sum(-1)
            g_scale_N[rows] = ((dy_e @ w2[e]) * a_e).square().sum(-1)
            g_abs_N[rows] = ((dy_e @ w2[e]) * a_e).abs().sum(-1)
    out.backward(dy)
    return dict(
        out=out.detach(),
        dx=x.grad,
        ds=scores_TK.grad,
        dlogits=logits.grad,
        w1_EFD=w1.grad,
        w3_EFD=w3.grad,
        w2_EDF=w2.grad,
        probs=torch.softmax(logits.detach(), -1),
        jacobian_TE=(
            torch.zeros_like(logits).scatter(-1, ids_TK, scores_TK.detach())
            if route_norm
            else torch.softmax(logits.detach(), -1)
        ),
        rounding_scale_N=(y_scale_N + g_scale_N).sqrt(),
        g_abs_N=g_abs_N,
    )


def _max_err(x, golden, dim=None):
    err = (x.double() - golden).abs()
    return err.max() if dim is None else err.amax(dim)


def _check_outputs_and_weight_grads(got, ref, gold):
    for name, row_dims in (
        ("out", (-1,)),
        ("dx", (-1,)),
        ("w1_EFD", (1, 2)),
        ("w3_EFD", (1, 2)),
        ("w2_EDF", (1, 2)),
    ):
        golden = gold[name]
        floor = golden.to(got[name].dtype).double() - golden
        # Whole tensor, max error.
        got_err, ref_err = _max_err(got[name], golden), _max_err(ref[name], golden)
        assert got_err <= 2 * ref_err + floor.abs().max(), (name, got_err, ref_err)
        # Per token or expert, 2-norm of the error.
        got_err = (got[name].double() - golden).norm(dim=row_dims)
        ref_err = (ref[name].double() - golden).norm(dim=row_dims)
        bad = got_err > 2 * ref_err + floor.norm(dim=row_dims)
        assert not bad.any(), (
            f"{name}: {bad.sum().item()} of {bad.numel()} rows/experts out of "
            f"tolerance; worst ratio to the default path's error "
            f"{(got_err / ref_err.clamp_min(1e-300)).max().item():.3f}"
        )


def _check_against_oracle(got, ref, gold, ids_TK):
    _check_outputs_and_weight_grads(got, ref, gold)

    # Routing scores, per slot.
    T, K = ids_TK.shape
    ds_gold = gold["ds"]
    ref_err_TK = (ref["ds"].double() - ds_gold).abs()
    got_err_TK = (got["ds"].double() - ds_gold).abs()
    assert got_err_TK.max() <= 2 * ref_err_TK.max(), "ds max error"
    tol_TK = 2 * ref_err_TK + 4 * _BF16_UNIT_ROUNDOFF * gold["rounding_scale_N"].view(
        T, K
    )
    bad = got_err_TK > tol_TK
    assert not bad.any(), (
        f"{bad.sum().item()} of {bad.numel()} score gradients out of tolerance; "
        f"worst excess {(got_err_TK - tol_TK).max().item():.3e}"
    )

    # Router logits, per element: the score tolerance through the router's
    # Jacobian (see _fp64_reference).
    jac_TE = gold["jacobian_TE"]
    tol_full_TE = torch.zeros_like(jac_TE).scatter(-1, ids_TK, tol_TK)
    s_TK = jac_TE.gather(-1, ids_TK)
    tol_logits_TE = jac_TE * (tol_full_TE + (s_TK * tol_TK).sum(-1, True))
    # The router backward itself runs in fp32 in both implementations.
    ds_abs = (s_TK * ds_gold.abs()).sum(-1, True)
    fp32_floor_TE = 4 * 2.0**-24 * (gold["dlogits"].abs() + gold["probs"] * ds_abs)
    got_err_TE = (got["dlogits"].double() - gold["dlogits"]).abs()
    ref_err_TE = (ref["dlogits"].double() - gold["dlogits"]).abs()
    assert (
        got_err_TE.max() <= 2 * ref_err_TE.max() + fp32_floor_TE.max()
    ), "router-logit gradient max error"
    bad = got_err_TE > tol_logits_TE + fp32_floor_TE
    assert not bad.any(), (
        f"{bad.sum().item()} router-logit gradients out of tolerance; worst "
        f"excess {(got_err_TE - tol_logits_TE - fp32_floor_TE).max().item():.3e}"
    )


@pytest.mark.parametrize("route_norm", [False, True])
@pytest.mark.parametrize("routing", ["normal", "skewed", "sparse"])
@pytest.mark.parametrize("shape", list(_SHAPES))
def test_per_token_gradients_match_fp64_oracle(shape, routing, route_norm):
    T, D, F_, E, K = _SHAPES[shape]
    stock, scatter = _modules(D, F_, E, K)
    inputs = _routing(T, D, E, K, routing, seed=1)
    ref = _run(stock, *inputs, route_norm=route_norm)
    got = _run(scatter, *inputs, route_norm=route_norm)
    x_TD, logits_TE, ids_TK, _, grad_out_TD = inputs
    gold = _fp64_reference(
        _weights(stock), x_TD, logits_TE, ids_TK, grad_out_TD, route_norm
    )
    _check_against_oracle(got, ref, gold, ids_TK)


@pytest.mark.parametrize("routing", ["skewed", "sparse"])
def test_cuda_graph_new_routing_matches_fp64_oracle(routing):
    """A graph captured on one routing and replayed on a skewed or mostly
    empty one meets the FP64 tolerances of the new routing."""
    T, D, F_, E, K = _SHAPES["qwen3_30b"]
    stock, scatter = _modules(D, F_, E, K)
    static = [t.clone() for t in _routing(T, D, E, K, "normal", seed=0)]
    x_TD, logits_TE, ids_TK, counts_E, grad_out_TD = static
    x = x_TD.requires_grad_()
    logits = logits_TE.requires_grad_()

    def step():
        scores_TK = torch.softmax(logits, -1).gather(-1, ids_TK)
        scores_TK.retain_grad()
        out_TD = scatter(x, scores_TK, ids_TK, counts_E)
        out_TD.backward(grad_out_TD)
        return out_TD, scores_TK

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(side)
    scatter.zero_grad(set_to_none=True)
    x.grad = logits.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_TD, scores_TK = step()

    new = _routing(T, D, E, K, routing, seed=1)
    with torch.no_grad():
        for dst, src in zip(static, new, strict=True):
            dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    got = dict(
        out=out_TD.detach(),
        dx=x.grad,
        ds=scores_TK.grad,
        dlogits=logits.grad,
        **_logical_grads(scatter),
    )
    ref = _run(stock, *new)
    gold = _fp64_reference(_weights(stock), new[0], new[1], new[2], new[4])
    _check_against_oracle(got, ref, gold, new[2])


@pytest.mark.parametrize("D, F_", [(256, 128), (2048, 768)])
def test_score_gradient_of_equal_experts(D, F_):
    """Two experts with equal outputs from different hidden units: expert 0
    writes a' from every other unit to output 0, expert 1 writes a' / 2 from
    every unit to output 0 and +-a' to output 1, which cancels. The exact
    router-logit gradient is zero. With dy = [1/256, 1, 0, ...] every element
    of ``dy @ W2_1`` is +-(1 +- 1/512), so rounding it to bf16 would drop
    expert 1's score gradient.

    The default path is exact here only because both outputs round to the same
    bf16 vector, so the score and logit gradients are checked against fp32
    rounding instead of against the default path."""
    T, E, K = 2, 2, 2
    stock, scatter = _modules(D, F_, E, K)
    with torch.no_grad():
        for module in (stock, scatter):
            sd = {k: torch.zeros_like(v) for k, v in module.state_dict().items()}
            for key, w in sd.items():
                if key.endswith(("w1_EFD", "w3_EFD")):
                    w[:, :, 0] = 1
                elif key.endswith("w2_EDF"):
                    w[0, 0, ::2] = 1
                    w[1, 0, :] = 0.5
                    w[1, 1, ::2] = 1
                    w[1, 1, 1::2] = -1
            module.load_state_dict(sd)
    x_TD = torch.ones(T, D, device="cuda", dtype=torch.bfloat16)
    grad_out_TD = torch.zeros_like(x_TD)
    grad_out_TD[:, 0] = 1 / 256
    grad_out_TD[:, 1] = 1
    logits_TE = torch.zeros(T, E, device="cuda")
    ids_TK = torch.arange(E, device="cuda").expand(T, E).contiguous()
    counts_E = torch.full((E,), T, device="cuda")
    inputs = (x_TD, logits_TE, ids_TK, counts_E, grad_out_TD)
    ref = _run(stock, *inputs)
    got = _run(scatter, *inputs)
    assert torch.equal(got["out"], ref["out"])
    gold = _fp64_reference(_weights(stock), x_TD, logits_TE, ids_TK, grad_out_TD)
    assert gold["dlogits"].abs().max().item() < 1e-12
    _check_outputs_and_weight_grads(got, ref, gold)
    # ds is an fp32 dot product of dy @ W2_e and a': a few fp32 roundings of
    # sum_j |g_j a'_j|. Rounding dy @ W2_e to bf16 misses this by 10^4x.
    ds_tol_TK = 8 * 2.0**-24 * gold["g_abs_N"].view(T, K)
    ds_err_TK = (got["ds"].double() - gold["ds"]).abs()
    assert (ds_err_TK <= ds_tol_TK).all(), (ds_err_TK, ds_tol_TK)
    # Through the softmax Jacobian, plus the router backward's fp32 rounding.
    p_TE = gold["probs"]
    tol_TE = p_TE * (ds_tol_TK + (p_TE * ds_tol_TK).sum(-1, True))
    tol_TE += 4 * 2.0**-24 * p_TE * (p_TE * gold["ds"].abs()).sum(-1, True)
    dl_err_TE = (got["dlogits"].double() - gold["dlogits"]).abs()
    assert (dl_err_TE <= tol_TE).all(), (dl_err_TE, tol_TE)


def test_down_weight_gradient_cancellation_within_error_model():
    """Two copies of a token with scores 3/4 and 1/4 and gradients dy and
    -3 dy: their down-projection weight gradients cancel exactly in FP64 and
    in the default path. ScatterMoE rounds s * a', so the sum is zero only up
    to one bf16 rounding."""
    T, D, F_, E, K = 2, 64, 32, 1, 1
    stock, scatter = _modules(D, F_, E, K)
    gen = torch.Generator(device="cuda").manual_seed(3)
    x_TD = torch.randn(1, D, device="cuda", generator=gen).bfloat16().expand(T, D)
    # 4 significant bits, so 3 * dy and 3/4 * dy are exact in bf16.
    dy_D = torch.randint(-8, 9, (D,), device="cuda", generator=gen).bfloat16() / 8
    grad_out_TD = torch.stack([dy_D, -3 * dy_D])
    scores_TK = torch.tensor([[0.75], [0.25]], device="cuda")
    ids_TK = torch.zeros(T, K, device="cuda", dtype=torch.long)
    counts_E = torch.tensor([T], device="cuda")

    dw2 = {}
    for name, module in (("stock", stock), ("scatter", scatter)):
        module.zero_grad(set_to_none=True)
        module(x_TD.contiguous(), scores_TK, ids_TK, counts_E).backward(grad_out_TD)
        dw2[name] = _logical_grads(module)["w2_EDF"][0].double()
    assert torch.equal(dw2["stock"], torch.zeros_like(dw2["stock"]))

    weights = _weights(stock)
    x64 = x_TD[0].double()
    a64 = F.silu(weights["w1_EFD"][0].double() @ x64) * (
        weights["w3_EFD"][0].double() @ x64
    )
    # One bf16 rounding of s * a' per row.
    bound_DF = _BF16_UNIT_ROUNDOFF * (
        grad_out_TD.double().abs().T @ (scores_TK.double() * a64.abs())
    )
    assert (dw2["scatter"].abs() <= bound_DF).all(), (
        dw2["scatter"].abs() - bound_DF
    ).max()


def test_rejects_zero_top_k():
    """top_k == 0 would leave the output unwritten: reject it."""
    T, D, F_, E = 16, 64, 32, 4
    _, scatter = _modules(D, F_, E, 1)
    x_TD = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    scores_TK = torch.empty(T, 0, device="cuda")
    ids_TK = torch.empty(T, 0, device="cuda", dtype=torch.long)
    counts_E = torch.zeros(E, device="cuda", dtype=torch.long)
    with pytest.raises(ValueError, match="top"):
        scatter(x_TD, scores_TK, ids_TK, counts_E)
