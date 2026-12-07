# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
import copy
import gc
import importlib.util
import unittest
import weakref
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch


MANAGER = Path(__file__).resolve().parents[3] / "verl" / "utils" / "checkpoint" / "megatron_checkpoint_manager.py"


class TensorValue:
    def __init__(self, value):
        self.value = value
        self.data = self

    def copy_(self, other):
        self.value = other.value


class Parameter(TensorValue):
    def __init__(self):
        super().__init__("initial-param")


class HybridDeviceOptimizer:
    def __init__(self, initialized=True, parameter=None, rng=None, realistic_restore=False):
        self.state = {object(): {"master_param": object()}} if initialized else {}
        self.parameter = parameter
        self.rng = rng
        self.dummy_steps = 0
        self.param_update_in_fp32 = realistic_restore
        if realistic_restore:
            self.native_fp32_param = Parameter()
            self.low_precision_param = Parameter()
            self.old_fp32_param = TensorValue("old-master")
            self.param_groups = [
                {"params": [self.native_fp32_param, self.low_precision_param], "lr": "initial-lr"}
            ]
            self.param_to_fp32_param = {self.low_precision_param: self.old_fp32_param}
            self.fp32_param_to_orig_param = {self.old_fp32_param: self.low_precision_param}

    def dummy_step(self):
        self.dummy_steps += 1
        self.state = {object(): {"master_param": object()}}
        if self.parameter is not None:
            self.parameter.value = "dummy-update"
        if self.rng is not None:
            self.rng.value = "dummy-consumed"

    def load_state_dict(self, state_dict):
        # MCore 0.16 HDO pre-hook: temporarily expose master params to torch.
        old_reverse_mapping = self.fp32_param_to_orig_param
        current_params = [
            self.param_to_fp32_param.get(param, param) for param in self.param_groups[0]["params"]
        ]

        # torch.optim.Optimizer.load_state_dict: saved integer ids map by group order.
        saved_params = state_dict["param_groups"][0]["params"]
        id_map = dict(zip(saved_params, current_params))
        self.state = {id_map[param_id]: value for param_id, value in state_dict["state"].items()}
        self.param_groups = [{**state_dict["param_groups"][0], "params": current_params}]

        # MCore 0.16 HDO post-hook: return old master keys to original params.
        self.state = {old_reverse_mapping.get(param, param): value for param, value in self.state.items()}
        self.param_groups[0]["params"] = [self.native_fp32_param, self.low_precision_param]

        # _init_sub_optimizers() creates a fresh master object for low-precision params;
        # native FP32 params intentionally have no param_to_fp32_param entry.
        new_fp32_param = TensorValue("new-master")
        self.param_to_fp32_param = {self.low_precision_param: new_fp32_param}
        self.fp32_param_to_orig_param = {new_fp32_param: self.low_precision_param}
        self._update_fp32_params_by_new_state()

    def _update_fp32_params_by_new_state(self):
        if not self.param_update_in_fp32:
            return
        for param, value in self.state.items():
            fp32_param = self.param_to_fp32_param[param]
            fp32_param.data.copy_(value["master_param"])


class DistributedOptimizer:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.config = SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=False)

    def _set_main_param_and_optimizer_states(self, model_param, tensors):
        group_index, group_order = self.model_param_group_index_map[model_param]
        main_param = self.optimizer.param_groups[group_index]["params"][group_order]
        optim_state = self.optimizer.state[main_param]
        if self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
            for key, value in tensors.items():
                optim_state["master_param" if key == "param" else key] = value
            return
        for key, destination in {"param": main_param, **optim_state}.items():
            destination.copy_(tensors[key])

    def load_state_dict(self, state_dict):
        groups = state_dict["optimizer"]["param_groups"]
        # Real MCore restores the non-sharded step before copying the sharded tensor payload.
        self.authoritative_step = TensorValue(groups[0]["step"])
        initial_state = {
            param_id: {**{key: TensorValue("initial") for key in ("exp_avg", "exp_avg_sq", "master_param")},
                       "step": self.authoritative_step}
            for param_id in state_dict["param_state"]
        }
        self.optimizer.load_state_dict({"state": initial_state, "param_groups": groups})
        params = self.optimizer.param_groups[0]["params"]
        self.model_param_group_index_map = {param: (0, order) for order, param in enumerate(params)}
        for param, tensors in zip(params, state_dict["param_state"].values()):
            self._set_main_param_and_optimizer_states(param, {"param": tensors["master_param"], **tensors})


class ChainedOptimizer:
    def __init__(self, *optimizers):
        self.chained_optimizers = list(optimizers)
        self.loading_flags = []
        self.loaded_states = []

    def sharded_state_dict(self, state_dict, *, is_loading, metadata):
        self.loading_flags.append(is_loading)
        hdos = [
            optimizer.optimizer
            for optimizer in self.chained_optimizers
            if isinstance(optimizer, DistributedOptimizer)
            and isinstance(optimizer.optimizer, HybridDeviceOptimizer)
        ]
        if is_loading and metadata.get("distrib_optim_sharding_type") == "dp_reshardable" and hdos:
            for hdo in hdos:
                if not hdo.state:
                    hdo.dummy_step()
            raise KeyError("param_to_fp32_param identity mismatch")
        return {"template": True}

    def load_state_dict(self, state_dict):
        self.loaded_states.append(state_dict)
        for optimizer in self.chained_optimizers:
            if isinstance(optimizer, DistributedOptimizer) and isinstance(
                optimizer.optimizer, HybridDeviceOptimizer
            ):
                if optimizer.optimizer.param_update_in_fp32:
                    optimizer.load_state_dict(state_dict)
                else:
                    optimizer.optimizer.state = state_dict


class OrdinaryOptimizer:
    def __init__(self):
        self.loading_flags = []
        self.loaded_states = []

    def sharded_state_dict(self, state_dict, *, is_loading, metadata):
        self.loading_flags.append(is_loading)
        return {"template": True}

    def load_state_dict(self, state_dict):
        self.loaded_states.append(state_dict)


class ExactOptimizer:
    def __init__(self):
        self.loading_flags = []
        self.loaded_state = None

    def sharded_state_dict(self, state_dict, *, is_loading, metadata):
        self.loading_flags.append(is_loading)
        return {"optimizer-template": True}

    def load_state_dict(self, state_dict):
        self.loaded_state = {
            "optimizer": {"param_groups": [dict(state_dict["optimizer"]["param_groups"][0])]},
            "param_state": {
                key: {name: value.clone() for name, value in values.items()}
                for key, values in state_dict["param_state"].items()
            },
        }


class Model:
    def __init__(self, parameter=None):
        self.parameter = parameter

    def sharded_state_dict(self, **kwargs):
        return {"weight": "model-template", "metadata": kwargs["metadata"]}

    def load_state_dict(self, state_dict):
        if self.parameter is not None:
            self.parameter.value = state_dict["weight"]


def _manager(optimizer, model=None, *, mcore_016=True, extra_state_provider=None, extra_state_loader=None):
    manager = SimpleNamespace(
        model=[model or Model()],
        optimizer=optimizer,
        lr_scheduler=None,
        get_rng_state=lambda: {"rng": "extra-template"},
        _build_sharded_state_dict_metadata=lambda: {
            "distrib_optim_sharding_type": "dp_reshardable",
            "chained_optim_avoid_prefix": True,
        },
        extra_state_provider=extra_state_provider,
        extra_state_loader=extra_state_loader,
    )
    manager.generate_state_dict = MethodType(_generate_state_dict(mcore_016=mcore_016), manager)
    return manager


def _production_methods(*, mcore_016=True):
    tree = ast.parse(MANAGER.read_text(encoding="utf-8"), filename=str(MANAGER))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MegatronCheckpointManager")
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in {"generate_state_dict", "load_checkpoint", "load_rng_states"}
    ]
    helpers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "_is_mcore_016_hdo_dp_reshardable_resume",
            "_prepare_mcore_016_hdo_dp_reshardable_resume",
            "_load_mcore_016_hdo_checkpoint_state",
            "_mcore_016_hdo_resume_optimizers",
            "_mcore_016_hdo_resume_needs_bootstrap",
        }
    ]
    for helper in helpers:
        helper.body = [node for node in helper.body if not isinstance(node, ast.ImportFrom)]
    namespace = {
        "torch": SimpleNamespace(distributed=SimpleNamespace(barrier=lambda: None)),
        "mpu": SimpleNamespace(
            set_virtual_pipeline_model_parallel_rank=lambda rank: None,
            get_data_parallel_group=lambda **kwargs: "dp-cp-group",
        ),
        "mcore_ge_014": True,
        "mcore_016": mcore_016,
        "ChainedOptimizer": ChainedOptimizer,
        "DistributedOptimizer": DistributedOptimizer,
        "HybridDeviceOptimizer": HybridDeviceOptimizer,
        "os": SimpleNamespace(
            path=SimpleNamespace(exists=lambda path: True, join=lambda *parts: "/".join(parts)),
            remove=lambda path: None,
        ),
        "dist_checkpointing": SimpleNamespace(
            load_content_metadata=lambda checkpoint_dir: {"distrib_optim_sharding_type": "dp_reshardable"}
        ),
        "get_dist_checkpoint_path": lambda path: f"{path}/dist_ckpt",
        "log_with_rank": lambda *args, **kwargs: None,
        "logger": None,
        "gc": gc,
    }
    nodes = [
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *helpers,
        *methods,
    ]
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(MANAGER), "exec"), namespace)
    return namespace


def _generate_state_dict(*, mcore_016=True):
    return _production_methods(mcore_016=mcore_016)["generate_state_dict"]


def _step_restore_case(step=250):
    hdo = HybridDeviceOptimizer(initialized=False)
    main_param = torch.zeros(2)
    hdo.param_groups = [{"params": [main_param]}]
    hdo.state = {main_param: {key: torch.zeros(2) for key in ("exp_avg", "exp_avg_sq", "master_param")}}
    distributed = DistributedOptimizer(hdo)
    distributed.model_param_group_index_map = {main_param: (0, 0)}
    chained = ChainedOptimizer(distributed)
    source = {key: torch.full((2,), value) for key, value in
              (("param", 1.), ("exp_avg", 2.), ("exp_avg_sq", 3.), ("master_param", 4.))}
    checkpoint = {"optimizer": {"param_groups": [{"step": step}]}, "param_state": source}
    authority = {}

    def load(state_dict):
        authority["step"] = torch.tensor(state_dict["optimizer"]["param_groups"][0]["step"])
        hdo.state[main_param]["step"] = authority["step"]
        distributed._set_main_param_and_optimizer_states(main_param, state_dict["param_state"])
        hdo._update_fp32_params_by_new_state()

    chained.load_state_dict = load
    return chained, distributed, hdo, main_param, checkpoint, authority


def _cold_restore_case(*, fail_common=False):
    events = []
    hdo = HybridDeviceOptimizer(initialized=False)
    params = [torch.zeros(2) for _ in range(4)]
    hdo.param_groups = [{"params": params[:2], "lr": -1}, {"params": params[2:], "lr": -2}]
    hdo.state = {param: {key: torch.zeros(2) for key in ("exp_avg", "exp_avg_sq", "master_param")}
                 for param in params}
    hdo.param_to_inner_param = {param: object() for param in params}
    hdo.inner_param_to_orig_param = {inner: param for param, inner in hdo.param_to_inner_param.items()}
    hdo.sub_optimizers = [SimpleNamespace(param_groups=[{"params": [hdo.param_to_inner_param[param]]}])
                          for param in params]

    def sync_metadata():
        events.append("sync_suboptimizer_metadata")
        if fail_common:
            raise RuntimeError("common restore failed")
        for sub, param in zip(hdo.sub_optimizers, params):
            group = next(group for group in hdo.param_groups if any(p is param for p in group["params"]))
            sub.param_groups[0].update({key: value for key, value in group.items() if key != "params"})

    hdo._sync_hdo_param_groups_to_sub_optimizers = sync_metadata

    def generic_load(_):
        raise AssertionError("generic Optimizer.load_state_dict would recast complete state tensors")

    hdo.load_state_dict = generic_load

    class ColdDistributed(DistributedOptimizer):
        def load_state_dict(self, payload):
            self.authoritative_steps = []
            packed_state, packed_groups = {}, []
            param_id = 0
            for current, saved in zip(hdo.param_groups, payload["optimizer"]["param_groups"]):
                packed_group = dict(saved, params=[])
                step = torch.tensor(saved["step"])
                self.authoritative_steps.append(step)
                for param in current["params"]:
                    hdo.state[param]["step"] = step
                    packed_state[param_id] = hdo.state[param]
                    packed_group["params"].append(param_id)
                    param_id += 1
                packed_groups.append(packed_group)
            hdo.load_state_dict({"state": packed_state, "param_groups": packed_groups})
            self.load_parameter_state_from_dp_reshardable(payload["param_state"])

        def load_parameter_state_from_dp_reshardable(self, payload):
            events.append("tensor_payload_copy")
            for param, source in zip(params, payload):
                self._set_main_param_and_optimizer_states(param, source)

    distributed = ColdDistributed(hdo)
    distributed.model_param_group_index_map = {
        param: (group_index, index) for group_index, group in enumerate(hdo.param_groups)
        for index, param in enumerate(group["params"])
    }
    chain = ChainedOptimizer(distributed)
    chain.load_state_dict = distributed.load_state_dict
    checkpoint = {
        "optimizer": {"param_groups": [
            {"params": [0, 1], "lr": .125, "betas": (.8, .95), "eps": 1e-9,
             "weight_decay": .01, "lr_mult": 2., "wd_mult": .5, "step": 250},
            {"params": [2, 3], "lr": .25, "betas": (.7, .98), "eps": 1e-8,
             "weight_decay": .02, "pre_lr_mult": 3., "pre_wd_mult": .25, "step": 250},
        ]},
        "param_state": [{key: torch.full((2,), float(index + 1))
                         for index, key in enumerate(("param", "exp_avg", "exp_avg_sq", "master_param"))}
                        for _ in params],
    }
    return chain, distributed, hdo, params, checkpoint, events


class TestMegatronCheckpointManagerHDOResume(unittest.TestCase):
    def test_cold_restore_rejects_common_only_checkpoint(self):
        chain, dist, hdo, params, checkpoint, events = _cold_restore_case()
        # MCore skips the sharded loader if the checkpoint has no param_state.
        chain.load_state_dict = lambda common: None
        del checkpoint["param_state"]
        with self.assertRaisesRegex(ValueError, "dp_reshardable optimizer payload"):
            _production_methods()["_load_mcore_016_hdo_checkpoint_state"](
                chain, checkpoint, {"distrib_optim_sharding_type": "dp_reshardable"}, True, cold_restore=True)

    def test_cold_restore_rejects_bootstrap_step_without_checkpoint_common_step(self):
        chain, dist, hdo, params, checkpoint, events = _cold_restore_case()
        # MCore can leave dummy state intact when no param group has a step.
        for group in checkpoint["optimizer"]["param_groups"]:
            del group["step"]
        def missing_step(payload):
            hdo.load_state_dict({"param_groups": payload["optimizer"]["param_groups"], "state": {}})
        chain.load_state_dict = missing_step
        with self.assertRaisesRegex(ValueError, "common optimizer step"):
            _production_methods()["_load_mcore_016_hdo_checkpoint_state"](
                chain, checkpoint, {"distrib_optim_sharding_type": "dp_reshardable"}, True, cold_restore=True)

    def test_cold_restore_skips_generic_cast_preserves_groups_mappings_and_tensor_ownership(self):
        chain, distributed, hdo, params, checkpoint, events = _cold_restore_case()
        helper = _production_methods()["_load_mcore_016_hdo_checkpoint_state"]
        mapping = dict(hdo.param_to_inner_param)
        states = {param: dict(hdo.state[param]) for param in params}
        original_loader = hdo.load_state_dict
        with self.assertRaisesRegex(AssertionError, "recast"):
            chain.load_state_dict(checkpoint)
        helper(chain, checkpoint, {"distrib_optim_sharding_type": "dp_reshardable"}, True,
               cold_restore=True, stage_callback=events.append)
        for current, saved in zip(hdo.param_groups, checkpoint["optimizer"]["param_groups"]):
            self.assertEqual({k: v for k, v in current.items() if k != "params"},
                             {k: v for k, v in saved.items() if k != "params"})
        for index, param in enumerate(params):
            self.assertIs(hdo.param_to_inner_param[param], mapping[param])
            self.assertIs(hdo.state[param]["step"], distributed.authoritative_steps[index // 2])
            self.assertEqual(hdo.state[param]["step"].item(), 250)
            torch.testing.assert_close(param, checkpoint["param_state"][index]["param"])
            for key in ("exp_avg", "exp_avg_sq", "master_param"):
                self.assertIs(hdo.state[param][key], states[param][key])
                torch.testing.assert_close(hdo.state[param][key], checkpoint["param_state"][index][key])
            self.assertEqual(hdo.sub_optimizers[index].param_groups[0]["lr"], .125 if index < 2 else .25)
        self.assertIs(hdo.load_state_dict, original_loader)
        for name in ("_set_main_param_and_optimizer_states", "load_parameter_state_from_dp_reshardable"):
            self.assertNotIn(name, vars(distributed))
        self.assertNotIn("_update_fp32_params_by_new_state", vars(hdo))
        order = ["before_optimizer_common_restore", "after_optimizer_common_restore",
                 "before_optimizer_param_state_restore", "tensor_payload_copy", "after_optimizer_param_state_restore"]
        self.assertEqual([events.index(stage) for stage in order], sorted(events.index(stage) for stage in order))
        with self.assertRaisesRegex(AssertionError, "recast"):
            hdo.load_state_dict({})  # No compatibility adapter remains for later training.

    def test_cold_restore_failure_restores_all_methods_and_missing_tensors_fail_fast(self):
        helper = _production_methods()["_load_mcore_016_hdo_checkpoint_state"]
        for missing in (None, "param", "exp_avg", "exp_avg_sq", "master_param"):
            with self.subTest(missing=missing):
                chain, distributed, hdo, params, checkpoint, _ = _cold_restore_case(fail_common=missing is None)
                original_loader = hdo.load_state_dict
                if missing is not None:
                    del checkpoint["param_state"][0][missing]
                with self.assertRaises(RuntimeError if missing is None else KeyError):
                    helper(chain, checkpoint, {"distrib_optim_sharding_type": "dp_reshardable"}, True,
                           cold_restore=True)
                self.assertIs(hdo.load_state_dict, original_loader)
                self.assertEqual(hdo.state[params[0]]["step"].item(), 250)
                for name in ("_set_main_param_and_optimizer_states", "load_parameter_state_from_dp_reshardable"):
                    self.assertNotIn(name, vars(distributed))
                self.assertNotIn("_update_fp32_params_by_new_state", vars(hdo))

    def test_cold_restore_scope_excludes_other_versions_metadata_partial_and_non_hdo(self):
        for mcore, sharding, full_resume in ((False, "dp_reshardable", True),
                                            (True, "fully_reshardable", True),
                                            (True, "dp_reshardable", False)):
            chain, _, hdo, _, checkpoint, events = _cold_restore_case()
            helper = _production_methods(mcore_016=mcore)["_load_mcore_016_hdo_checkpoint_state"]
            with self.assertRaisesRegex(AssertionError, "recast"):
                helper(chain, checkpoint, {"distrib_optim_sharding_type": sharding}, full_resume,
                       cold_restore=True, stage_callback=events.append)
            self.assertEqual(events, [])
            self.assertNotIn("_update_fp32_params_by_new_state", vars(hdo))
        ordinary = OrdinaryOptimizer()
        helper = _production_methods()["_load_mcore_016_hdo_checkpoint_state"]
        self.assertFalse(helper(ordinary, {}, {"distrib_optim_sharding_type": "dp_reshardable"}, True,
                                cold_restore=True))

    def test_cold_restore_supports_multiple_chained_hdos_without_cross_instance_binding(self):
        cases = [_cold_restore_case(), _cold_restore_case()]
        chain = ChainedOptimizer(*(case[1] for case in cases))
        chain.load_state_dict = lambda payload: [case[1].load_state_dict(case[4]) for case in cases]
        helper = _production_methods()["_load_mcore_016_hdo_checkpoint_state"]
        helper(chain, {}, {"distrib_optim_sharding_type": "dp_reshardable"}, True, cold_restore=True)
        for _, distributed, hdo, params, _, events in cases:
            self.assertEqual(events.count("tensor_payload_copy"), 1)
            self.assertEqual(hdo.state[params[-1]]["step"].item(), 250)
            self.assertNotIn("load_parameter_state_from_dp_reshardable", vars(distributed))

    def test_cold_manager_releases_model_payload_before_optimizer_and_restores_extra_last(self):
        chain, _, hdo, _, checkpoint, events = _cold_restore_case()
        model_refs = []
        payload_refs = []

        class Payload(dict):
            pass

        def tracked_payload(**values):
            payload = Payload(values)
            payload_refs.append(weakref.ref(payload))
            return payload

        class CopyModel:
            def load_state_dict(self, state):
                self.value = state["weight"].value
                events.append("model_load")

        model = CopyModel()
        manager = _manager(chain, model)
        methods = _production_methods()
        methods["load_checkpoint"].__globals__["get_torch_device"] = lambda: SimpleNamespace(
            synchronize=lambda: events.append("synchronize"), empty_cache=lambda: events.append("empty_cache"))

        def load_dcp(*, sharded_state_dict, ckpt_dir):
            if "model" in sharded_state_dict:
                self.assertEqual(set(sharded_state_dict), {"model"})
                tensor = TensorValue("checkpoint-model")
                model_refs.append(weakref.ref(tensor))
                return tracked_payload(model={"weight": tensor})
            self.assertIsNone(model_refs[0]())
            self.assertEqual(model.value, "checkpoint-model")
            events.append("optimizer_dcp_load")
            return tracked_payload(optimizer=checkpoint, lr_scheduler={"num_steps": 250},
                                   rng_state={"rng": 250}, eu_derpo_controller={"mctr_controller_step": 250})

        methods["load_checkpoint"].__globals__["load_dist_checkpointing"] = load_dcp
        manager.generate_state_dict = lambda *args, **kwargs: tracked_payload(
            model={"weight": "template"}, optimizer={})
        manager.checkpoint_load_contents = {"model", "optimizer", "extra"}
        manager.use_dist_checkpointing = True
        manager.use_distributed_optimizer = True
        manager.use_checkpoint_opt_param_scheduler = False
        manager.rank, manager.peft_cls = 0, None
        manager.lr_scheduler = SimpleNamespace(load_state_dict=lambda state: events.append(("scheduler", state)))
        manager.load_rng_states = lambda state: events.append(("rng", state))
        manager.extra_state_loader = lambda state: events.append(("controller", state))
        methods["load_checkpoint"](
            manager, "checkpoint", load_contents=("model", "optimizer", "extra"),
            cold_restore=True, stage_callback=events.append,
        )
        order = ["before_model_restore", "model_load", "after_model_restore", "synchronize", "empty_cache",
                 "after_model_restore_reclaim", "optimizer_dcp_load", "before_optimizer_common_restore",
                 "after_optimizer_common_restore", "before_optimizer_param_state_restore", "tensor_payload_copy",
                 "after_optimizer_param_state_restore", ("scheduler", {"num_steps": 250}),
                 ("rng", {"rng": 250}), ("controller", {"mctr_controller_step": 250})]
        positions = [events.index(stage) for stage in order]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("_update_fp32_params_by_new_state", vars(hdo))
        self.assertTrue(payload_refs)
        gc.collect()
        self.assertTrue(all(reference() is None for reference in payload_refs))

    def test_missing_sharded_step_preserves_param_group_authority_and_object(self):
        helper = _production_methods()["_load_mcore_016_hdo_checkpoint_state"]
        for saved_step in (11, 250):
            with self.subTest(step=saved_step):
                chained, distributed, hdo, param, checkpoint, authority = _step_restore_case(saved_step)
                self.assertNotIn("step", checkpoint["param_state"])
                self.assertTrue(helper(chained, checkpoint, {"distrib_optim_sharding_type": "dp_reshardable"}, True))
                torch.testing.assert_close(param, checkpoint["param_state"]["param"])
                for key in ("exp_avg", "exp_avg_sq", "master_param"):
                    torch.testing.assert_close(hdo.state[param][key], checkpoint["param_state"][key])
                self.assertIs(hdo.state[param]["step"], authority["step"])
                self.assertEqual(hdo.state[param]["step"].item(), saved_step)
                self.assertNotIn("_set_main_param_and_optimizer_states", vars(distributed))
                self.assertNotIn("_update_fp32_params_by_new_state", vars(hdo))

    def test_missing_tensor_state_still_fails_and_restores_both_methods(self):
        helper = _production_methods()["_load_mcore_016_hdo_checkpoint_state"]
        for missing_key in ("param", "exp_avg", "exp_avg_sq", "master_param"):
            with self.subTest(missing=missing_key):
                chained, distributed, hdo, param, checkpoint, authority = _step_restore_case()
                del checkpoint["param_state"][missing_key]
                with self.assertRaises(KeyError) as error:
                    helper(chained, checkpoint, {"distrib_optim_sharding_type": "dp_reshardable"}, True)
                self.assertEqual(error.exception.args, (missing_key,))
                self.assertIs(hdo.state[param]["step"], authority["step"])
                self.assertNotIn("_set_main_param_and_optimizer_states", vars(distributed))
                self.assertNotIn("_update_fp32_params_by_new_state", vars(hdo))

    def test_source_step_and_precision_aware_path_keep_original_behavior(self):
        helper = _production_methods()["_load_mcore_016_hdo_checkpoint_state"]
        for precision_aware, source_step in ((False, True), (True, True), (True, False)):
            with self.subTest(precision_aware=precision_aware, source_step=source_step):
                chained, distributed, hdo, param, checkpoint, authority = _step_restore_case()
                distributed.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8 = precision_aware
                if source_step:
                    checkpoint["param_state"]["step"] = torch.tensor(17)
                helper(chained, checkpoint, {"distrib_optim_sharding_type": "dp_reshardable"}, True)
                self.assertEqual(hdo.state[param]["step"].item(), 17 if source_step else 250)
                if precision_aware and source_step:
                    self.assertIs(hdo.state[param]["step"], checkpoint["param_state"]["step"])
                else:
                    self.assertIs(hdo.state[param]["step"], authority["step"])

    def test_step_and_existing_instance_methods_restore_after_copy_failure(self):
        helper = _production_methods()["_load_mcore_016_hdo_checkpoint_state"]
        chained, distributed, hdo, param, checkpoint, authority = _step_restore_case()

        def fail_copy(model_param, tensors):
            self.assertNotIn("step", hdo.state[param])
            raise RuntimeError("copy failed")

        original_hook = hdo._update_fp32_params_by_new_state
        distributed._set_main_param_and_optimizer_states = fail_copy
        hdo._update_fp32_params_by_new_state = original_hook
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            helper(chained, checkpoint, {"distrib_optim_sharding_type": "dp_reshardable"}, True)
        self.assertIs(hdo.state[param]["step"], authority["step"])
        self.assertIs(distributed._set_main_param_and_optimizer_states, fail_copy)
        self.assertIs(hdo._update_fp32_params_by_new_state, original_hook)

    def test_rng_loader_restores_all_actor_rng_domains(self):
        restored = {}
        methods = _production_methods()
        load = methods["load_rng_states"]
        load.__globals__.update(
            random=SimpleNamespace(setstate=lambda state: restored.update(python=state)),
            np=SimpleNamespace(random=SimpleNamespace(set_state=lambda state: restored.update(numpy=state))),
            torch=SimpleNamespace(set_rng_state=lambda state: restored.update(torch=state)),
            get_device_name=lambda: "cuda",
            get_torch_device=lambda: SimpleNamespace(set_rng_state=lambda state: restored.update(cuda=state)),
            tensor_parallel=SimpleNamespace(get_cuda_rng_tracker=lambda: SimpleNamespace(
                set_states=lambda state: restored.update(tracker=state))),
        )
        load(None, [{"random_rng_state": "python", "np_rng_state": "numpy", "torch_rng_state": "torch",
                     "cuda_rng_state": "cuda", "rng_tracker_states": {"tracker": 250}}])
        self.assertEqual(restored, {"python": "python", "numpy": "numpy", "torch": "torch",
                                    "cuda": "cuda", "tracker": {"tracker": 250}})

    def test_eu_derpo_controller_extra_state_survives_mocked_dcp_round_trip(self):
        eu_path = MANAGER.parents[2] / "trainer" / "ppo" / "eu_derpo.py"
        spec = importlib.util.spec_from_file_location("eu_derpo_checkpoint_test", eu_path)
        eu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(eu)
        for mode in ("adaptive", "fixed"):
            with self.subTest(mode=mode):
                self._round_trip_controller(eu, mode)

    def _round_trip_controller(self, eu, mode):
        saved_controller = eu.P95MCTRController(0.012, 0.0027, 0.012, 0.018, mode=mode)
        saved_controller.update(0.018, 7)
        restored_controller = eu.P95MCTRController(0.012, 0.0027, 0.012, 0.018, mode=mode)
        manager = _manager(
            OrdinaryOptimizer(),
            extra_state_provider=saved_controller.state_dict,
            extra_state_loader=restored_controller.load_state_dict,
        )
        methods = _production_methods()
        manager.generate_state_dict = MethodType(methods["generate_state_dict"], manager)
        manager.load_checkpoint = MethodType(methods["load_checkpoint"], manager)
        manager.checkpoint_load_contents = {"extra"}
        manager.use_dist_checkpointing = True
        manager.use_distributed_optimizer = False
        manager.rank = 0
        manager.peft_cls = None
        manager.load_rng_states = lambda state: None

        storage = {}

        def save_dist_checkpointing(*, sharded_state_dict, ckpt_dir):
            storage[ckpt_dir] = copy.deepcopy(sharded_state_dict)

        save_template = manager.generate_state_dict(
            generate_model=False, generate_optimizer=False, generate_extra=True
        )
        save_dist_checkpointing(sharded_state_dict=save_template, ckpt_dir="checkpoint/dist_ckpt")
        methods["load_checkpoint"].__globals__["load_dist_checkpointing"] = (
            lambda *, sharded_state_dict, ckpt_dir: copy.deepcopy(storage[ckpt_dir])
        )
        manager.load_checkpoint("checkpoint", load_contents=("extra",), del_local_after_load=False)

        self.assertEqual(restored_controller.delta_current, saved_controller.delta_current)
        self.assertEqual(restored_controller.controller_step, saved_controller.controller_step)
        other_mode = "adaptive" if mode == "fixed" else "fixed"
        other = eu.P95MCTRController(0.012, 0.0027, 0.012, 0.018, mode=other_mode)
        manager.extra_state_loader = other.load_state_dict
        with self.assertRaisesRegex(ValueError, "MCTR mode"):
            manager.load_checkpoint("checkpoint", load_contents=("extra",), del_local_after_load=False)
        wrong_beta = eu.P95MCTRController(0.012, 0.01, 0.012, 0.018, mode=mode)
        with self.assertRaisesRegex(ValueError, "differs from resolved config"):
            wrong_beta.load_state_dict(storage["checkpoint/dist_ckpt"]["eu_derpo_controller"])

    def test_staged_load_clears_template_and_payload_on_failure(self):
        class TrackedDict(dict):
            cleared = False

            def clear(self):
                self.cleared = True
                super().clear()

        class FailingOptimizer:
            def load_state_dict(self, state_dict):
                raise RuntimeError("optimizer restore failed")

        template = TrackedDict({"optimizer": {"template": True}})
        payload = TrackedDict({"optimizer": {"checkpoint": True}})
        manager = _manager(FailingOptimizer())
        methods = _production_methods()
        manager.generate_state_dict = lambda *args, **kwargs: template
        manager.load_checkpoint = MethodType(methods["load_checkpoint"], manager)
        manager.checkpoint_load_contents = {"optimizer"}
        manager.use_dist_checkpointing = True
        manager.use_distributed_optimizer = True
        manager.use_checkpoint_opt_param_scheduler = False
        manager.rank = 0
        manager.peft_cls = None
        methods["load_checkpoint"].__globals__["load_dist_checkpointing"] = lambda **kwargs: payload

        with self.assertRaisesRegex(RuntimeError, "optimizer restore failed"):
            manager.load_checkpoint("checkpoint", load_contents=("optimizer",))

        self.assertTrue(template.cleared)
        self.assertTrue(payload.cleared)

    def test_staged_load_reuses_metadata_and_restores_exact_state_once(self):
        optimizer = ExactOptimizer()
        model_parameter = SimpleNamespace(value=torch.tensor([-1.0]))
        scheduler = SimpleNamespace(loaded=[], state_dict=lambda: {"step": -1})
        scheduler.load_state_dict = lambda state: scheduler.loaded.append(dict(state))
        manager = _manager(optimizer, Model(model_parameter))
        methods = _production_methods()
        manager.generate_state_dict = MethodType(methods["generate_state_dict"], manager)
        manager.load_checkpoint = MethodType(methods["load_checkpoint"], manager)
        manager.checkpoint_load_contents = {"model", "optimizer", "extra"}
        manager.use_dist_checkpointing = True
        manager.use_distributed_optimizer = True
        manager.use_hf_checkpoint = False
        # Formal Qwen3 keeps configured LR/decay values but must still restore scheduler num_steps.
        manager.use_checkpoint_opt_param_scheduler = False
        manager.lr_scheduler = scheduler
        manager.rank = 0
        manager.peft_cls = None
        manager.vanilla_bridge = True

        metadata = {"distrib_optim_sharding_type": "dp_reshardable"}
        metadata_loads = []
        methods["load_checkpoint"].__globals__["dist_checkpointing"].load_content_metadata = (
            lambda **kwargs: metadata_loads.append(kwargs) or metadata
        )
        checkpoint_optimizer = {
            "optimizer": {
                "param_groups": [
                    {
                        "lr": 1.0e-6,
                        "betas": (0.9, 0.95),
                        "eps": 1.0e-15,
                        "weight_decay": 0.0,
                        "step": 100,
                    }
                ]
            },
            "param_state": {
                0: {
                    "exp_avg": torch.tensor([1.25, -2.5]),
                    "exp_avg_sq": torch.tensor([3.5, 4.75]),
                    "master_param": torch.tensor([5.0, 6.0]),
                }
            },
        }
        rng_state = {"python": "python-rng", "numpy": "numpy-rng", "torch": "torch-rng"}
        stage_keys = []

        def load_dist_checkpointing(*, sharded_state_dict, ckpt_dir):
            stage_keys.append(tuple(sharded_state_dict))
            if "model" in sharded_state_dict:
                return {"model": {"weight": torch.tensor([42.0])}, "rng_state": rng_state}
            return {
                "optimizer": checkpoint_optimizer,
                "lr_scheduler": {"step": 100, "last_lr": 1.0e-6},
            }

        methods["load_checkpoint"].__globals__["load_dist_checkpointing"] = load_dist_checkpointing
        restored_rng = []
        manager.load_rng_states = lambda state: restored_rng.append(dict(state))

        loaded_metadata = manager.load_checkpoint(
            "checkpoint", load_contents=("model", "extra"), del_local_after_load=False
        )
        template_events = []
        manager.load_checkpoint(
            "checkpoint",
            load_contents=("optimizer",),
            sharded_sd_metadata=loaded_metadata,
            stage_callback=template_events.append,
            del_local_after_load=False,
        )

        self.assertIs(loaded_metadata, metadata)
        self.assertEqual(len(metadata_loads), 1)
        self.assertEqual(stage_keys, [("model", "rng_state"), ("optimizer", "lr_scheduler")])
        self.assertEqual(template_events, ["after_optimizer_template"])
        self.assertTrue(torch.equal(model_parameter.value, torch.tensor([42.0])))
        self.assertEqual(restored_rng, [rng_state])
        self.assertEqual(scheduler.loaded, [{"step": 100, "last_lr": 1.0e-6}])
        self.assertEqual(
            optimizer.loaded_state["optimizer"]["param_groups"],
            checkpoint_optimizer["optimizer"]["param_groups"],
        )
        for name, expected in checkpoint_optimizer["param_state"][0].items():
            self.assertTrue(torch.equal(optimizer.loaded_state["param_state"][0][name], expected))

    def test_hdo_resume_template_avoids_parameter_identity_reload(self):
        optimizer = ChainedOptimizer(DistributedOptimizer(HybridDeviceOptimizer(initialized=True)))

        state_dict = _manager(optimizer).generate_state_dict(is_loading=True)

        self.assertEqual(optimizer.loading_flags, [False])
        self.assertEqual(state_dict["optimizer"], {"template": True})

    def test_empty_hdo_is_prepared_before_template_generation(self):
        hdo = HybridDeviceOptimizer(initialized=False)
        optimizer = ChainedOptimizer(DistributedOptimizer(hdo))

        state_dict = _manager(optimizer).generate_state_dict(is_loading=True)

        self.assertEqual(hdo.dummy_steps, 1)
        self.assertTrue(hdo.state)
        self.assertEqual(optimizer.loading_flags, [False])
        self.assertEqual(state_dict["optimizer"], {"template": True})

    def test_cold_empty_hdo_fails_before_dummy_or_checkpoint_io(self):
        hdo = HybridDeviceOptimizer(initialized=False)
        optimizer = ChainedOptimizer(DistributedOptimizer(hdo))
        manager = _manager(optimizer)
        with self.assertRaisesRegex(RuntimeError, "HDO cold resume state bootstrap missing"):
            manager.generate_state_dict(is_loading=True, cold_restore=True)
        self.assertEqual(hdo.dummy_steps, 0)
        self.assertEqual(optimizer.loading_flags, [])

    def test_bootstrap_query_is_scoped_and_template_does_not_repeat_dummy(self):
        methods = _production_methods()
        needs = methods["_mcore_016_hdo_resume_needs_bootstrap"]
        prepare = methods["_prepare_mcore_016_hdo_dp_reshardable_resume"]
        metadata = {"distrib_optim_sharding_type": "dp_reshardable"}
        hdos = [HybridDeviceOptimizer(initialized=False), HybridDeviceOptimizer(initialized=True)]
        optimizer = ChainedOptimizer(*(DistributedOptimizer(hdo) for hdo in hdos))
        self.assertTrue(needs(optimizer, metadata, True))
        self.assertFalse(needs(optimizer, metadata, False))
        self.assertFalse(needs(optimizer, {"distrib_optim_sharding_type": "other"}, True))
        self.assertFalse(needs(OrdinaryOptimizer(), metadata, True))
        self.assertFalse(needs(ChainedOptimizer(DistributedOptimizer(object())), metadata, True))
        self.assertFalse(_production_methods(mcore_016=False)["_mcore_016_hdo_resume_needs_bootstrap"](
            optimizer, metadata, True))
        prepare(optimizer, True, metadata, True)
        self.assertFalse(needs(optimizer, metadata, True))
        _manager(optimizer).generate_state_dict(is_loading=True, cold_restore=True)
        _manager(optimizer).generate_state_dict(is_loading=True, cold_restore=True)
        self.assertEqual([hdo.dummy_steps for hdo in hdos], [1, 0])

    def test_cold_checkpoint_tensors_override_every_dummy_bootstrap_value(self):
        chain, distributed, hdo, params, checkpoint, events = _cold_restore_case()
        methods = _production_methods()
        hdo.state.clear()

        def dummy():
            hdo.dummy_steps += 1
            for group in hdo.param_groups:
                for param in group["params"]:
                    param.fill_(-999)
                    hdo.state[param] = {"exp_avg": torch.full_like(param, 111),
                                        "exp_avg_sq": torch.full_like(param, 222),
                                        "master_param": torch.full_like(param, 333), "step": torch.tensor(1)}

        hdo.dummy_step = dummy
        metadata = {"distrib_optim_sharding_type": "dp_reshardable"}
        methods["_prepare_mcore_016_hdo_dp_reshardable_resume"](chain, True, metadata, True)
        self.assertEqual(hdo.dummy_steps, 1)
        original_load = hdo.load_state_dict
        methods["_load_mcore_016_hdo_checkpoint_state"](chain, checkpoint, metadata, True, cold_restore=True)
        for param, source in zip(params, checkpoint["param_state"]):
            torch.testing.assert_close(param, source["param"])
            for key in ("exp_avg", "exp_avg_sq", "master_param"):
                torch.testing.assert_close(hdo.state[param][key], source[key])
            self.assertEqual(hdo.state[param]["step"].item(), 250)
        self.assertIs(hdo.load_state_dict, original_load)
        self.assertNotIn("_set_main_param_and_optimizer_states", vars(distributed))

    def test_scope_excludes_save_ordinary_and_other_format(self):
        save_optimizer = ChainedOptimizer(DistributedOptimizer(HybridDeviceOptimizer(initialized=True)))
        _manager(save_optimizer).generate_state_dict(is_loading=False)
        self.assertEqual(save_optimizer.loading_flags, [False])

        ordinary_optimizer = OrdinaryOptimizer()
        _manager(ordinary_optimizer).generate_state_dict(is_loading=True)
        self.assertEqual(ordinary_optimizer.loading_flags, [True])

        non_hdo = ChainedOptimizer(DistributedOptimizer(object()))
        _manager(non_hdo).generate_state_dict(is_loading=True)
        self.assertEqual(non_hdo.loading_flags, [True])

        other_mcore = ChainedOptimizer(DistributedOptimizer(HybridDeviceOptimizer(initialized=True)))
        with self.assertRaisesRegex(KeyError, "param_to_fp32_param identity mismatch"):
            _manager(other_mcore, mcore_016=False).generate_state_dict(is_loading=True)
        self.assertEqual(other_mcore.loading_flags, [True])

        other_format = ChainedOptimizer(DistributedOptimizer(HybridDeviceOptimizer(initialized=True)))
        manager = _manager(other_format)
        manager.generate_state_dict(
            is_loading=True,
            metadata={"distrib_optim_sharding_type": "fully_reshardable"},
        )
        self.assertEqual(other_format.loading_flags, [True])

    def test_partial_loads_do_not_trigger_full_resume_preparation(self):
        model_only = ChainedOptimizer(DistributedOptimizer(HybridDeviceOptimizer(initialized=False)))
        _manager(model_only).generate_state_dict(generate_optimizer=False, is_loading=True)
        self.assertEqual(model_only.loading_flags, [])

        optimizer_only = ChainedOptimizer(DistributedOptimizer(HybridDeviceOptimizer(initialized=True)))
        with self.assertRaisesRegex(KeyError, "param_to_fp32_param identity mismatch"):
            _manager(optimizer_only).generate_state_dict(
                generate_model=False,
                generate_optimizer=True,
                generate_extra=False,
                is_loading=True,
            )
        self.assertEqual(optimizer_only.loading_flags, [True])

    def test_model_optimizer_and_extra_templates_remain_present(self):
        optimizer = ChainedOptimizer(DistributedOptimizer(HybridDeviceOptimizer(initialized=True)))

        state_dict = _manager(optimizer).generate_state_dict(is_loading=True)

        self.assertEqual(state_dict["model"]["weight"], "model-template")
        self.assertIn("optimizer", state_dict)
        self.assertEqual(state_dict["rng_state"], {"rng": "extra-template"})

    def test_final_optimizer_restore_preserves_checkpoint_state(self):
        self._check_full_hdo_restore(explicit=False)

    def test_explicit_full_hdo_restore_includes_scheduler_and_controller(self):
        self._check_full_hdo_restore(explicit=True)

    def _check_full_hdo_restore(self, *, explicit):
        parameter = SimpleNamespace(value="initial-model")
        rng = SimpleNamespace(value="initial-rng")
        scheduler = SimpleNamespace(step_calls=0, state_dict=lambda: {"scheduler": "initial"})
        scheduler.loaded = []
        scheduler.load_state_dict = lambda state: scheduler.loaded.append(dict(state))
        controller_states = []
        hdo = HybridDeviceOptimizer(initialized=True, parameter=parameter, rng=rng, realistic_restore=True)
        optimizer = ChainedOptimizer(DistributedOptimizer(hdo))
        manager = _manager(optimizer, Model(parameter))
        methods = _production_methods()
        checkpoint_optimizer_state = {
            "optimizer": {
                "param_groups": [
                    {
                        "params": [0, 1],
                        "lr": 0.125,
                        "betas": (0.8, 0.95),
                        "weight_decay": 0.01,
                        "step": 250,
                    }
                ]
            },
            "param_state": {
                0: {
                    "exp_avg": TensorValue("native-exp-avg"),
                    "exp_avg_sq": TensorValue("native-exp-avg-sq"),
                    "master_param": TensorValue("native-master"),
                },
                1: {
                    "exp_avg": TensorValue("low-exp-avg"),
                    "exp_avg_sq": TensorValue("low-exp-avg-sq"),
                    "master_param": TensorValue("low-master"),
                },
            },
        }
        methods["load_checkpoint"].__globals__["load_dist_checkpointing"] = lambda **kwargs: {
            "model": {"weight": "checkpoint-model"},
            "optimizer": checkpoint_optimizer_state,
            "rng_state": {"value": "checkpoint-rng"},
            "lr_scheduler": {"num_steps": 250},
            "eu_derpo_controller": {"mctr_delta_current": 0.013, "mctr_controller_step": 250},
        }
        manager.generate_state_dict = MethodType(methods["generate_state_dict"], manager)
        manager.load_checkpoint = MethodType(methods["load_checkpoint"], manager)
        manager.should_load_model = True
        manager.should_load_optimizer = True
        manager.should_load_extra = True
        manager.checkpoint_load_contents = {"model", "optimizer", "extra"}
        manager.use_dist_checkpointing = True
        manager.use_distributed_optimizer = True
        manager.use_hf_checkpoint = False
        manager.use_checkpoint_opt_param_scheduler = False
        manager.lr_scheduler = scheduler
        manager.rank = 0
        manager.peft_cls = None
        manager.global_step = 1
        manager.load_rng_states = lambda state: setattr(rng, "value", state["value"])
        manager.extra_state_loader = lambda state: controller_states.append(dict(state))

        manager.load_checkpoint(
            "checkpoint", del_local_after_load=False,
            load_contents=("model", "optimizer", "extra") if explicit else None,
        )

        self.assertEqual(hdo.dummy_steps, 0)
        self.assertEqual(parameter.value, "checkpoint-model")
        self.assertEqual(optimizer.loaded_states, [checkpoint_optimizer_state])
        self.assertEqual(set(hdo.state), {hdo.native_fp32_param, hdo.low_precision_param})
        self.assertIn(hdo.low_precision_param, hdo.param_to_fp32_param)
        self.assertNotIn(hdo.native_fp32_param, hdo.param_to_fp32_param)
        for param, prefix in (
            (hdo.native_fp32_param, "native"),
            (hdo.low_precision_param, "low"),
        ):
            self.assertEqual(hdo.state[param]["exp_avg"].value, f"{prefix}-exp-avg")
            self.assertEqual(hdo.state[param]["exp_avg_sq"].value, f"{prefix}-exp-avg-sq")
            self.assertEqual(hdo.state[param]["master_param"].value, f"{prefix}-master")
            self.assertEqual(hdo.state[param]["step"].value, 250)
            self.assertIs(hdo.state[param]["step"], optimizer.chained_optimizers[0].authoritative_step)
        self.assertEqual(hdo.param_groups[0]["lr"], 0.125)
        self.assertEqual(hdo.param_groups[0]["betas"], (0.8, 0.95))
        self.assertEqual(hdo.param_groups[0]["weight_decay"], 0.01)
        self.assertNotIn("_set_main_param_and_optimizer_states", vars(optimizer.chained_optimizers[0]))
        self.assertNotIn("_update_fp32_params_by_new_state", vars(hdo))
        self.assertEqual(rng.value, "checkpoint-rng")
        self.assertEqual(manager.global_step, 1)
        self.assertEqual(scheduler.step_calls, 0)
        self.assertEqual(scheduler.loaded, [{"num_steps": 250}] if explicit else [])
        self.assertEqual(controller_states, [{"mctr_delta_current": 0.013, "mctr_controller_step": 250}])

    def test_final_restore_compatibility_scope_is_exact(self):
        checkpoint_state = {"checkpoint": "state"}
        metadata = {"distrib_optim_sharding_type": "dp_reshardable"}

        ordinary = OrdinaryOptimizer()
        helper = _production_methods()["_load_mcore_016_hdo_checkpoint_state"]
        self.assertFalse(helper(ordinary, checkpoint_state, metadata, full_resume=True))
        self.assertEqual(ordinary.loaded_states, [checkpoint_state])

        non_hdo = DistributedOptimizer(OrdinaryOptimizer())
        non_hdo_chain = ChainedOptimizer(non_hdo)
        self.assertFalse(helper(non_hdo_chain, checkpoint_state, metadata, full_resume=True))
        self.assertEqual(non_hdo_chain.loaded_states, [checkpoint_state])
        self.assertNotIn("_set_main_param_and_optimizer_states", vars(non_hdo))

        for helper_metadata, full_resume in (
            ({"distrib_optim_sharding_type": "fully_reshardable"}, True),
            (metadata, False),
        ):
            hdo = HybridDeviceOptimizer(initialized=True)
            optimizer = ChainedOptimizer(DistributedOptimizer(hdo))
            self.assertFalse(helper(optimizer, checkpoint_state, helper_metadata, full_resume=full_resume))
            self.assertEqual(optimizer.loaded_states, [checkpoint_state])

        hdo = HybridDeviceOptimizer(initialized=True)
        optimizer = ChainedOptimizer(DistributedOptimizer(hdo))
        other_version_helper = _production_methods(mcore_016=False)[
            "_load_mcore_016_hdo_checkpoint_state"
        ]
        self.assertFalse(other_version_helper(optimizer, checkpoint_state, metadata, full_resume=True))
        self.assertEqual(optimizer.loaded_states, [checkpoint_state])

    @unittest.skipUnless((importlib.util.find_spec("megatron") is not None
                              and importlib.util.find_spec("megatron.core") is not None), "Megatron-Core is not installed")
    def test_real_mcore_cold_restore_avoids_generic_state_recast(self):
        import megatron.core
        from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer as RealHDO
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer as RealDistributed
        from megatron.core.optimizer.optimizer import param_group_identifier_keys
        from packaging import version
        from verl.utils.checkpoint.megatron_checkpoint_manager import _load_mcore_016_hdo_checkpoint_state

        if version.parse(megatron.core.__version__).release[:2] != (0, 16):
            self.skipTest("requires Megatron-Core 0.16.x")
        param = torch.zeros(2)
        hdo = object.__new__(RealHDO)
        torch.optim.Optimizer.__init__(hdo, [param], {"lr": -1.})
        hdo.param_update_in_fp32 = True
        hdo.param_to_fp32_param, hdo.fp32_param_to_orig_param = {}, {}
        hdo.param_to_inner_param = {param: param}
        hdo.inner_param_to_orig_param = {param: param}
        hdo.state[param] = {key: torch.zeros(2) for key in ("exp_avg", "exp_avg_sq", "master_param")}
        hdo.cpu_optimizers = [torch.optim.AdamW([param], lr=1e-6)]
        hdo.cpu_optimizers[0].state[param] = hdo.state[param]
        hdo.gpu_optimizer = None
        hdo._register_load_state_dict_hooks()
        for key in param_group_identifier_keys:
            hdo.param_groups[0][key] = 1.
        saved_group = {**hdo.param_groups[0], "params": [0], "lr": .125, "betas": (.8, .95),
                       "eps": 1e-9, "weight_decay": .01, "step": 250}
        distributed = object.__new__(RealDistributed)
        distributed.optimizer = hdo
        distributed.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
        distributed.config = SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=False, fp16=False)
        distributed.grad_scaler = None
        distributed.model_param_group_index_map = {param: (0, 0)}
        source = {key: torch.full((2,), float(index + 1))
                  for index, key in enumerate(("param", "exp_avg", "exp_avg_sq", "master_param"))}
        payload = {"optimizer": {"param_groups": [saved_group]}, "param_state": source,
                   "param_state_sharding_type": "dp_reshardable"}

        def restore_payload(self, state):
            # Real DistributedOptimizer.load_state_dict dispatches here after the real inner-HDO load.
            self._set_main_param_and_optimizer_states(param, state)

        distributed.load_parameter_state_from_dp_reshardable = MethodType(restore_payload, distributed)
        original_param_loader = distributed.load_parameter_state_from_dp_reshardable
        with patch.object(torch.optim.Optimizer, "_process_value_according_to_param_policy",
                          side_effect=RuntimeError("generic state tensor recast")) as recast:
            with self.assertRaisesRegex(RuntimeError, "generic state tensor recast"):
                distributed.load_state_dict(payload)  # Actual MCore load reaches actual torch generic casting.
            self.assertGreater(recast.call_count, 0)
            recast.reset_mock()
            self.assertTrue(_load_mcore_016_hdo_checkpoint_state(
                distributed, payload, {"distrib_optim_sharding_type": "dp_reshardable"}, True, cold_restore=True,
            ))
            self.assertEqual(recast.call_count, 0)
        torch.testing.assert_close(param, source["param"])
        for key in ("exp_avg", "exp_avg_sq", "master_param"):
            torch.testing.assert_close(hdo.state[param][key], source[key])
        self.assertEqual(hdo.state[param]["step"].item(), 250)
        for key in ("lr", "betas", "eps", "weight_decay", "step", *param_group_identifier_keys):
            self.assertEqual(hdo.param_groups[0][key], saved_group[key])
            self.assertEqual(hdo.cpu_optimizers[0].param_groups[0][key], saved_group[key])
        self.assertIs(distributed.load_parameter_state_from_dp_reshardable, original_param_loader)
        self.assertNotIn("load_state_dict", vars(hdo))
        self.assertNotIn("_update_fp32_params_by_new_state", vars(hdo))
        self.assertNotIn("_set_main_param_and_optimizer_states", vars(distributed))

    @unittest.skipUnless((importlib.util.find_spec("megatron") is not None
                              and importlib.util.find_spec("megatron.core") is not None), "Megatron-Core is not installed")
    def test_real_mcore_final_restore_compatibility(self):
        import megatron.core
        from megatron.core.optimizer import ChainedOptimizer as RealChainedOptimizer
        from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer as RealHybridDeviceOptimizer
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer as RealDistributedOptimizer
        from packaging import version

        if version.parse(megatron.core.__version__).release[:2] != (0, 16):
            self.skipTest("requires Megatron-Core 0.16.x")

        hdo = object.__new__(RealHybridDeviceOptimizer)
        model_param = torch.zeros(2)
        main_param = torch.zeros(2)
        hdo.param_update_in_fp32 = True
        authoritative_step = torch.tensor(250)
        hdo.state = {main_param: {
            "exp_avg": torch.zeros(2), "exp_avg_sq": torch.zeros(2),
            "master_param": torch.zeros(2), "step": authoritative_step,
        }}
        hdo.param_groups = [{"params": [main_param], "step": 250}]
        hdo.param_to_fp32_param = {}
        with self.assertRaises(KeyError):
            hdo._update_fp32_params_by_new_state()

        distributed = object.__new__(RealDistributedOptimizer)
        distributed.optimizer = hdo
        distributed.config = SimpleNamespace(use_precision_aware_optimizer_no_fp8_or_ds_fp8=False)
        distributed.model_param_group_index_map = {model_param: (0, 0)}
        source = {key: torch.full((2,), value) for key, value in
                  (("param", 1.), ("exp_avg", 2.), ("exp_avg_sq", 3.), ("master_param", 4.))}
        self.assertNotIn("step", source)
        with self.assertRaises(KeyError) as error:
            RealDistributedOptimizer._set_main_param_and_optimizer_states(distributed, model_param, source)
        self.assertEqual(error.exception.args, ("step",))
        main_param.zero_()
        for key in ("exp_avg", "exp_avg_sq", "master_param"):
            hdo.state[main_param][key].zero_()

        chained = object.__new__(RealChainedOptimizer)
        chained.chained_optimizers = [distributed]
        load_calls = []

        def load_state_dict(optimizer, state_dict):
            load_calls.append(state_dict)
            # Dispatch through the instance wrapper into the real, failing MCore setter.
            optimizer.chained_optimizers[0]._set_main_param_and_optimizer_states(model_param, source)
            optimizer.chained_optimizers[0].optimizer._update_fp32_params_by_new_state()

        chained.load_state_dict = MethodType(load_state_dict, chained)
        from verl.utils.checkpoint.megatron_checkpoint_manager import (
            _load_mcore_016_hdo_checkpoint_state as helper,
        )

        self.assertTrue(
            helper(
                chained,
                {"checkpoint": "optimizer-state"},
                metadata={"distrib_optim_sharding_type": "dp_reshardable"},
                full_resume=True,
            )
        )
        self.assertEqual(load_calls, [{"checkpoint": "optimizer-state"}])
        torch.testing.assert_close(main_param, source["param"])
        for key in ("exp_avg", "exp_avg_sq", "master_param"):
            torch.testing.assert_close(hdo.state[main_param][key], source[key])
        self.assertIs(hdo.state[main_param]["step"], authoritative_step)
        self.assertEqual(authoritative_step.item(), 250)
        self.assertNotIn("_set_main_param_and_optimizer_states", vars(distributed))
        self.assertNotIn("_update_fp32_params_by_new_state", vars(hdo))
        self.assertIs(distributed._set_main_param_and_optimizer_states.__func__,
                      RealDistributedOptimizer._set_main_param_and_optimizer_states)
        with self.assertRaises(KeyError):
            hdo._update_fp32_params_by_new_state()


if __name__ == "__main__":
    unittest.main()
