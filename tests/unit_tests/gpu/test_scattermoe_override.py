# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import copy

import pytest

pytest.importorskip("triton")

import torch

from torchtitan.models.common.moe import GroupedExperts, RoutedExperts
from torchtitan.models.common.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)
from torchtitan.overrides.scattermoe import scattermoe_routed_experts

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


@pytest.mark.parametrize(
    "dispatcher",
    [LocalTokenDispatcher.Config, AllToAllTokenDispatcher.Config],
)
@pytest.mark.parametrize(
    "T, D, F, E, K", [(512, 256, 128, 16, 4), (1000, 512, 192, 64, 8)]
)
def test_matches_default_routed_experts(dispatcher, T, D, F, E, K):
    """Same weights and routing: the output and every gradient match the
    default path to bf16 accuracy."""
    torch.manual_seed(0)

    def config():
        return RoutedExperts.Config(
            inner_experts=GroupedExperts.Config(dim=D, hidden_dim=F, num_experts=E),
            token_dispatcher=dispatcher(num_experts=E, top_k=K),
        )

    stock = config().build().cuda()
    with torch.no_grad():
        for p in stock.parameters():
            p.normal_(0, 0.02)
    scatter = scattermoe_routed_experts(config()).build().cuda()
    scatter.load_state_dict(stock.state_dict())

    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    scores, ids = torch.softmax(torch.randn(T, E, device="cuda"), -1).topk(K, dim=-1)
    counts = (
        torch.zeros(T, E, device="cuda", dtype=torch.bool)
        .scatter_(-1, ids, True)
        .sum(0)
    )
    grad_out = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)

    results = []
    for module in (stock, scatter):
        module.zero_grad()
        xx = x.clone().requires_grad_()
        ss = scores.clone().requires_grad_()
        out = module(xx, ss, ids, counts)
        out.backward(grad_out)
        results.append(
            dict(
                out=out,
                dx=xx.grad,
                dscores=ss.grad,
                dw1=module.inner_experts.w1_EFD.grad,
                dw3=module.inner_experts.w3_EFD.grad,
                dw2=module.inner_experts.w2_EDF.grad,
            )
        )
    ref, got = results
    for name in ref:
        assert got[name].dtype == ref[name].dtype, name
        assert (
            _rel(got[name], ref[name]) < 1e-2
        ), f"{name}: {_rel(got[name], ref[name]):.3e}"


def _scattermoe_module(D, F, E, K):
    cfg = RoutedExperts.Config(
        inner_experts=GroupedExperts.Config(dim=D, hidden_dim=F, num_experts=E),
        token_dispatcher=AllToAllTokenDispatcher.Config(num_experts=E, top_k=K),
    )
    module = scattermoe_routed_experts(cfg).build().cuda()
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0, 0.02)
    return module


def _routing(T, D, E, K, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16, generator=gen)
    logits = torch.randn(T, E, device="cuda", generator=gen)
    scores, ids = torch.softmax(logits, -1).topk(K, dim=-1)
    counts = torch.bincount(ids.view(-1), minlength=E)
    grad_out = torch.randn(T, D, device="cuda", dtype=torch.bfloat16, generator=gen)
    return x, scores, ids, counts, grad_out


def _fwd_bwd(fn, module, x, scores, ids, counts, grad_out):
    module.zero_grad(set_to_none=True)
    xx = x.clone().requires_grad_()
    ss = scores.clone().requires_grad_()
    out = fn(xx, ss, ids, counts)
    out.backward(grad_out)
    return [out, xx.grad, ss.grad] + [p.grad.clone() for p in module.parameters()]


def test_cuda_graph_replay_follows_new_routing():
    """A graph captured on one routing and replayed on another gives the eager
    result of the new routing."""
    T, D, F, E, K = 512, 256, 128, 16, 4
    module = _scattermoe_module(D, F, E, K)
    # The reference runs on a copy: autograd nodes that ran on the default
    # stream cannot be captured.
    reference = copy.deepcopy(module)
    expected = _fwd_bwd(reference, reference, *_routing(T, D, E, K, seed=1))

    static = [t.clone() for t in _routing(T, D, E, K, seed=0)]
    x, scores, ids, counts, grad_out = static
    x.requires_grad_()
    scores.requires_grad_()

    def step():
        module(x, scores, ids, counts).backward(grad_out)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(side)
    module.zero_grad(set_to_none=True)
    x.grad = scores.grad = None
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = module(x, scores, ids, counts)
        out.backward(grad_out)

    with torch.no_grad():
        for dst, src in zip(static, _routing(T, D, E, K, seed=1)):
            dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    got = [out, x.grad, scores.grad] + [p.grad for p in module.parameters()]
    for i, (g, e) in enumerate(zip(got, expected)):
        assert torch.equal(g, e), i


def test_compiled_matches_eager():
    T, D, F, E, K = 512, 256, 128, 16, 4
    module = _scattermoe_module(D, F, E, K)
    inputs = _routing(T, D, E, K, seed=0)
    expected = _fwd_bwd(module, module, *inputs)
    torch._dynamo.reset()
    got = _fwd_bwd(torch.compile(module, fullgraph=True), module, *inputs)
    for i, (g, e) in enumerate(zip(got, expected)):
        assert torch.equal(g, e), i
