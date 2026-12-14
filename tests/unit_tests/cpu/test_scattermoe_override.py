# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import re
import types

import pytest

pytest.importorskip("triton")

import torch

from torchtitan.config import apply_overrides, OverrideConfig
from torchtitan.config.override import _REGISTRY
from torchtitan.kernels.functional.scattermoe import check_scattermoe_inputs
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.moe import GroupedExperts, RoutedExperts
from torchtitan.models.common.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)
from torchtitan.models.deepseek_v3.config_registry import (
    deepseek_v3_debugmodel,
    deepseek_v3_debugmodel_hybridep,
)
from torchtitan.models.deepseek_v4.config_registry import deepseek_v4_debugmodel
from torchtitan.models.gpt_trainstation.config_registry import (
    gpt_trainstation_debugmodel,
)
from torchtitan.models.qwen3.config_registry import qwen3_moe_debug
from torchtitan.models.qwen3_5.config_registry import qwen35_debugmodel_moe
from torchtitan.overrides.scattermoe import (
    scattermoe_routed_experts,
    ScatterMoEGroupedExperts,
    ScatterMoERoutedExperts,
)

_OVERRIDE = OverrideConfig(
    imports=["torchtitan.overrides.scattermoe.scattermoe_routed_experts"]
)


_OVERRIDE_TARGET = "torchtitan.overrides.scattermoe.scattermoe_routed_experts"
_SCATTERMOE_OVERRIDE = _REGISTRY[_OVERRIDE_TARGET]


@pytest.fixture(autouse=True)
def _registered_override():
    """Other tests clear the global override registry; re-importing the module
    would not register the override again."""
    _REGISTRY.setdefault(_OVERRIDE_TARGET, _SCATTERMOE_OVERRIDE)


def _routed_experts(config) -> list[RoutedExperts.Config]:
    return [c for _, c, _, _ in config.model_spec.model.traverse(RoutedExperts.Config)]


@pytest.mark.parametrize("num_routing_rows", [0, 3, 5])
def test_rejects_mismatched_routing_rows(num_routing_rows):
    x_TD = torch.zeros(4, 16, dtype=torch.bfloat16)
    gate_EFD = torch.zeros(2, 8, 16, dtype=torch.bfloat16)
    up_EFD = torch.zeros_like(gate_EFD)
    down_EDF = torch.zeros(2, 16, 8, dtype=torch.bfloat16)
    scores_TK = torch.full((num_routing_rows, 2), 0.5)
    ids_TK = torch.arange(2).repeat(num_routing_rows, 1)
    counts_E = torch.full((2,), num_routing_rows)

    with pytest.raises(ValueError, match="expected x"):
        check_scattermoe_inputs(
            x_TD, gate_EFD, up_EFD, down_EDF, scores_TK, ids_TK, counts_E
        )


@pytest.mark.parametrize(
    "config_fn",
    [
        qwen3_moe_debug,
        deepseek_v3_debugmodel,
        deepseek_v4_debugmodel,
        gpt_trainstation_debugmodel,
        qwen35_debugmodel_moe,
    ],
)
def test_replaces_every_moe_layer(config_fn):
    """Model configs use the standard dispatcher even at EP=1, so those layers
    are replaced too, not only the ones with the local dispatcher."""
    config = config_fn()
    before = _routed_experts(config)
    assert before
    stock_keys = sorted(before[0].inner_experts.build().state_dict())

    replacements = apply_overrides(_OVERRIDE, config)

    after = _routed_experts(config)
    assert len(replacements) == len(before) == len(after)
    for cfg in after:
        assert isinstance(cfg, ScatterMoERoutedExperts.Config)
        assert isinstance(cfg.inner_experts, ScatterMoEGroupedExperts.Config)
    # Checkpoints keep the default w1 / w2 / w3 keys.
    assert sorted(after[0].inner_experts.build().state_dict()) == stock_keys


def test_dist_muon_matches_default_assignment():
    """With the override, DistMuon claims every routed-expert matrix and
    orthogonalizes the same per-expert matrices as for the default model."""
    from torchtitan.distributed.flex_shard.dist_muon import (
        _matrix_batch_view_from_compute_layout,
    )
    from torchtitan.models.gpt_trainstation.config_registry import dist_muon_optimizer

    def muon_matrices(config):
        optimizer = dist_muon_optimizer(
            config.model_spec, lr=1e-3, parallelism=config.parallelism
        )
        layouts = optimizer.optimizer_factory_kwargs_by_name["DistMuon"][
            "compute_sharding_by_fqn"
        ]
        pattern = optimizer.param_groups[0].pattern
        model = config.model_spec.model.build()
        params = dict(model.named_parameters())
        matrices = {
            name
            for name, param in params.items()
            if param.ndim >= 2 and not name.startswith(("tok_embeddings", "lm_head"))
        }
        # Every matrix is in the DistMuon group (the first param group's
        # pattern decides), with a compute layout.
        assert {n for n in matrices if re.search(pattern, n)} == matrices
        assert set(layouts) == matrices
        shapes = {}
        for name in sorted(matrices):
            param = params[name]
            view = _matrix_batch_view_from_compute_layout(name, param, layouts[name])
            shape = (
                param.shape if view is None else view.matrix_batch_shape(param.shape)
            )
            # DistMuon accepts a 2D matrix or a batch-first 3D stack of them.
            assert len(shape) in (2, 3), (name, tuple(shape))
            key = "routed" if ".routed_experts." in name else name
            shapes.setdefault(key, set()).add(tuple(shape[-2:]))
        return shapes

    stock = gpt_trainstation_debugmodel()
    scatter = gpt_trainstation_debugmodel()
    apply_overrides(_OVERRIDE, scatter)
    assert any(
        isinstance(c, ScatterMoERoutedExperts.Config) for c in _routed_experts(scatter)
    )
    assert muon_matrices(scatter) == muon_matrices(stock)


def test_keeps_ep_only_dispatchers(caplog):
    config = deepseek_v3_debugmodel_hybridep()
    with caplog.at_level(logging.WARNING):
        replacements = apply_overrides(_OVERRIDE, config)
    assert not any(
        isinstance(c, ScatterMoERoutedExperts.Config) for c in _routed_experts(config)
    )
    assert "keeping the default routed experts" in caplog.text
    assert all("ScatterMoE" not in r for r in replacements)


def _routed_config(**inner_kwargs) -> RoutedExperts.Config:
    return RoutedExperts.Config(
        inner_experts=GroupedExperts.Config(
            dim=16, hidden_dim=8, num_experts=4, **inner_kwargs
        ),
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=4, top_k=2),
    )


def test_keeps_other_activations(caplog):
    cfg = _routed_config(activation_fn=SiTUGLU.Config())
    with caplog.at_level(logging.WARNING):
        assert scattermoe_routed_experts(cfg) is cfg
    assert "supports only GroupedExperts with SwiGLU" in caplog.text


@pytest.mark.parametrize(
    "dispatcher",
    [LocalTokenDispatcher.Config, AllToAllTokenDispatcher.Config],
)
def test_supported_dispatchers(dispatcher):
    cfg = _routed_config()
    cfg.token_dispatcher = dispatcher(num_experts=4, top_k=2)
    new = scattermoe_routed_experts(cfg)
    assert isinstance(new, ScatterMoERoutedExperts.Config)
    assert type(new.token_dispatcher) is dispatcher
    module = new.build()
    stock = cfg.build()
    # The parameters of GroupedExperts, unchanged.
    assert {n: (p.shape, p.dtype) for n, p in module.named_parameters()} == {
        n: (p.shape, p.dtype) for n, p in stock.named_parameters()
    }


@pytest.mark.parametrize(
    "dispatcher",
    [LocalTokenDispatcher.Config, AllToAllTokenDispatcher.Config],
)
def test_rejects_expert_parallelism(dispatcher):
    """The kernels dispatch locally: EP > 1 is rejected for every dispatcher,
    including the local one, which never gets an EP mesh."""
    cfg = _routed_config()
    cfg.token_dispatcher = dispatcher(num_experts=4, top_k=2)
    module = scattermoe_routed_experts(cfg).build()
    with pytest.raises(ValueError, match="expert_parallel_degree=1"):
        module.parallelize(types.SimpleNamespace(ep_enabled=True))


def test_state_dict_round_trip():
    """Default checkpoint -> ScatterMoE module -> checkpoint gives back the
    same tensors under the same keys, without state-dict hooks."""
    stock = _routed_config().build()
    with torch.no_grad():
        for p in stock.parameters():
            p.normal_()
    scatter = scattermoe_routed_experts(_routed_config()).build()
    scatter.load_state_dict(stock.state_dict())
    out = scatter.state_dict()
    ref = stock.state_dict()
    assert list(out) == list(ref)
    for k in ref:
        assert torch.equal(out[k], ref[k]), k
    for module in scatter.modules():
        assert not module._state_dict_hooks
        assert not module._load_state_dict_pre_hooks


def test_same_parameters_as_default():
    """Parameter names, shapes, dtypes, initialization and sharding plan are
    those of the default routed experts, for every routed-experts layer of a
    model config."""
    stock_config = gpt_trainstation_debugmodel()
    scatter_config = gpt_trainstation_debugmodel()
    apply_overrides(_OVERRIDE, scatter_config)
    stock_layers = _routed_experts(stock_config)
    scatter_layers = _routed_experts(scatter_config)
    assert stock_layers and len(stock_layers) == len(scatter_layers)
    for stock_cfg, scatter_cfg in zip(stock_layers, scatter_layers, strict=True):
        assert isinstance(scatter_cfg, ScatterMoERoutedExperts.Config)
        stock_inner, scatter_inner = stock_cfg.inner_experts, scatter_cfg.inner_experts
        assert scatter_inner.sharding_config == stock_inner.sharding_config
        assert scatter_cfg.sharding_config == stock_cfg.sharding_config
        assert list(scatter_inner.param_init) == list(stock_inner.param_init)
        torch.manual_seed(0)
        stock = stock_cfg.build()
        stock.init_states()
        torch.manual_seed(0)
        scatter = scatter_cfg.build()
        scatter.init_states()
        stock_params = dict(stock.named_parameters())
        scatter_params = dict(scatter.named_parameters())
        assert list(scatter_params) == list(stock_params)
        for name, param in stock_params.items():
            assert scatter_params[name].dtype == param.dtype, name
            assert torch.equal(scatter_params[name], param), name


def test_keeps_fused_grouped_experts(caplog):
    """Experts already replaced by fused_grouped_experts have an interleaved
    w13 parameter, which the kernels do not read: they are left unchanged."""
    from torchtitan.overrides.fused_swiglu import fused_grouped_experts

    cfg = _routed_config()
    cfg.inner_experts = fused_grouped_experts(cfg.inner_experts)
    with caplog.at_level(logging.WARNING):
        assert scattermoe_routed_experts(cfg) is cfg
    assert "supports only GroupedExperts with SwiGLU" in caplog.text


def test_adamw_update_matches_default():
    """Given the same gradients, AdamW moves the ScatterMoE parameters and
    its moment buffers exactly as it does for the default experts."""
    stock = _routed_config().build()
    with torch.no_grad():
        for p in stock.parameters():
            p.normal_()
    scatter = scattermoe_routed_experts(_routed_config()).build()
    scatter.load_state_dict(stock.state_dict())
    modules = (stock, scatter)
    optimizers = [
        torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.1) for m in modules
    ]
    for step in range(3):
        gen = torch.Generator().manual_seed(step)
        grads = {
            n: torch.randn(p.shape, generator=gen) for n, p in stock.named_parameters()
        }
        for module, optimizer in zip(modules, optimizers):
            for n, p in module.named_parameters():
                p.grad = grads[n].clone()
            optimizer.step()
    stock_params = dict(stock.named_parameters())
    for n, p in scatter.named_parameters():
        assert torch.equal(p, stock_params[n]), n
        state, ref = optimizers[1].state[p], optimizers[0].state[stock_params[n]]
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(state[key], ref[key]), (n, key)
