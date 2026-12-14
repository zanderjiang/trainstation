# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DistMuon on FSDP-sharded ScatterMoE experts gives the default experts'
update, momentum and checkpoint behaviour."""

import copy
import unittest

import pytest

pytest.importorskip("triton")

import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.optimizer.utils import (
    get_flat_optim_state_dict,
    init_optim_state,
    load_flat_optim_state_dict,
)
from torchtitan.distributed.flex_shard import (
    BucketConfig,
    build_dist_muon,
    ComputeLayout,
)
from torchtitan.models.common.moe import GroupedExperts, RoutedExperts
from torchtitan.models.common.token_dispatcher import LocalTokenDispatcher
from torchtitan.overrides.scattermoe import scattermoe_routed_experts

pytestmark = pytest.mark.multi_gpu

_D, _F, _E, _K = 32, 64, 4, 2


def _config():
    return RoutedExperts.Config(
        inner_experts=GroupedExperts.Config(dim=_D, hidden_dim=_F, num_experts=_E),
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=_E, top_k=_K),
    )


def _logical(module, storage: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Tensors in the module's parameter layout -> checkpoint keys."""
    tmp = copy.deepcopy(module)
    with torch.no_grad():
        for name, param in tmp.named_parameters():
            param.copy_(storage[name])
    return {k.rsplit(".", 1)[-1]: v.clone() for k, v in tmp.state_dict().items()}


def _checkpoint(opt) -> dict:
    """The flat (DCP) optimizer state as a separate copy: loading the live
    dict would share the momentum buffers with the optimizer that saved it."""
    return {
        k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
        for k, v in get_flat_optim_state_dict(opt).items()
    }


def _storage(module, logical: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Checkpoint keys -> tensors in the module's parameter layout."""
    tmp = copy.deepcopy(module)
    prefix = next(iter(tmp.state_dict())).rsplit(".", 1)[0]
    tmp.load_state_dict({f"{prefix}.{k}": v for k, v in logical.items()})
    return {n: p.detach().clone() for n, p in tmp.named_parameters()}


@unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA devices")
class TestScatterMoEDistMuon(DTensorTestBase):
    @property
    def world_size(self):
        return 2

    @property
    def device_type(self):
        return "cuda"

    @with_comms
    def test_matches_default_experts(self):
        mesh = init_device_mesh(
            "cuda", (self.world_size,), mesh_dim_names=("dp_shard",)
        )
        torch.manual_seed(0)
        stock = _config().build()
        with torch.no_grad():
            for p in stock.parameters():
                p.normal_(0, 0.02)
        scatter = scattermoe_routed_experts(_config()).build()
        scatter.load_state_dict(stock.state_dict())
        weights = {
            k.rsplit(".", 1)[-1]: v.clone() for k, v in stock.state_dict().items()
        }

        def shard(values: dict[str, torch.Tensor]) -> dict[str, torch.nn.Parameter]:
            # The FSDP storage layout of routed experts: Shard(0) on dp_shard.
            return {
                n: torch.nn.Parameter(distribute_tensor(v.cuda(), mesh, (Shard(0),)))
                for n, v in values.items()
            }

        def optimizer(params: dict[str, torch.nn.Parameter]):
            names = list(params)
            return build_dist_muon(
                [{"params": [params[n] for n in names], "param_names": names}],
                compute_sharding_by_fqn={
                    n: ComputeLayout(shardings_by_mesh_axis={"dp_shard": Shard(0)})
                    for n in names
                },
                bucket_configs=[
                    BucketConfig(patterns=("inner_experts.*",), name="experts")
                ],
                lr=0.02,
                weight_decay=0.1,
                momentum=0.95,
                nesterov=True,
                adjust_lr_fn="match_rms_adamw",
            )

        def full(params) -> dict[str, torch.Tensor]:
            return {n: p.full_tensor().cpu() for n, p in params.items()}

        def momentum(opt, params) -> dict[str, torch.Tensor]:
            return {
                n: opt.state[p]["momentum_buffer"].full_tensor().cpu()
                for n, p in params.items()
            }

        def step(module, opt, params, seed):
            gen = torch.Generator().manual_seed(seed)
            grads = {k: torch.randn(v.shape, generator=gen) for k, v in weights.items()}
            for n, g in _storage(module, grads).items():
                params[n].grad = distribute_tensor(g.cuda(), mesh, (Shard(0),))
            opt.step()

        stock_params = shard(_storage(stock, weights))
        scatter_params = shard(_storage(scatter, weights))
        stock_opt = optimizer(stock_params)
        # Fails unless every parameter is a 2D or batch-first 3D stack of
        # matrices, as DistMuon requires.
        scatter_opt = optimizer(scatter_params)

        same_layout = {n: p.shape for n, p in stock_params.items()} == {
            n: p.shape for n, p in scatter_params.items()
        }

        def assert_same_params(got: dict, ref: dict, what: str) -> None:
            for k in ref:
                if same_layout:
                    # Same FQNs, shapes and compute layouts: bitwise.
                    torch.testing.assert_close(got[k], ref[k], rtol=0, atol=0, msg=what)
                else:
                    # Other matrix shapes run other bf16 Newton-Schulz
                    # schedules.
                    update, ref_update = got[k] - weights[k], ref[k] - weights[k]
                    rel = (update - ref_update).norm() / ref_update.norm()
                    assert rel <= 0.05, (what, k, rel.item())

        def assert_bitwise(got: dict, ref: dict, what: str) -> None:
            for k in ref:
                torch.testing.assert_close(got[k], ref[k], rtol=0, atol=0, msg=what)

        for seed in (1, 2):
            step(stock, stock_opt, stock_params, seed)
            step(scatter, scatter_opt, scatter_params, seed)
        assert_same_params(
            _logical(scatter, full(scatter_params)),
            _logical(stock, full(stock_params)),
            "param",
        )
        # Momentum is elementwise in the gradients: bitwise in any layout.
        assert_bitwise(
            _logical(scatter, momentum(scatter_opt, scatter_params)),
            _logical(stock, momentum(stock_opt, stock_params)),
            "momentum",
        )

        # Resuming from the flat (DCP) optimizer state equals not stopping.
        flat = _checkpoint(scatter_opt)
        resumed_params = shard(
            _storage(scatter, _logical(scatter, full(scatter_params)))
        )
        resumed_opt = optimizer(resumed_params)
        init_optim_state(resumed_opt)
        load_flat_optim_state_dict(resumed_opt, flat)
        step(scatter, scatter_opt, scatter_params, 3)
        step(scatter, resumed_opt, resumed_params, 3)
        for n in scatter_params:
            torch.testing.assert_close(
                resumed_params[n].full_tensor(),
                scatter_params[n].full_tensor(),
                rtol=0,
                atol=0,
            )

        # A default run's optimizer state resumes a ScatterMoE run and the
        # reverse: checkpoints use the same FQNs.
        step(stock, stock_opt, stock_params, 3)
        cross_params = shard(_storage(scatter, _logical(stock, full(stock_params))))
        cross_opt = optimizer(cross_params)
        init_optim_state(cross_opt)
        load_flat_optim_state_dict(cross_opt, _checkpoint(stock_opt))
        step(scatter, cross_opt, cross_params, 4)
        step(stock, stock_opt, stock_params, 4)
        assert_same_params(
            _logical(scatter, full(cross_params)),
            _logical(stock, full(stock_params)),
            "cross-resumed param",
        )
