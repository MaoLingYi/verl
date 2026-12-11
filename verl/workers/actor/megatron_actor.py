# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""
Megatron Actor.
In megatron actor, the differences are:
1. We only make minibatch

Note that our model doesn't have to be `MegatronModule` because we don't share embedding in the last layer
"""

import itertools
import logging
import os
import time
from functools import partial
from typing import Iterable

import torch
import torch.distributed
from megatron.core import parallel_state as mpu
from megatron.core.distributed import finalize_model_grads

# from megatron.core.optimizer import DistributedOptimizer
from megatron.core.optimizer import DistributedOptimizer
from megatron.core.pipeline_parallel import get_forward_backward_func
from omegaconf import OmegaConf
from tensordict import TensorDict
from torch import nn

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.trainer.ppo import eu_derpo_v18, eu_derpo_v182, eu_derpo_v183
from verl.trainer.ppo.eu_derpo import (
    P95MCTRController,
    audit_optimizer_minibatches,
    cluster_statistics,
    distribution_stats,
    distributed_exact_p95,
    edppo_token_coefficients,
    normalize_group_utility,
    teacher_diagnostic_metrics,
    route_match_fraction,
    validate_prompt_groups,
)
from verl.utils.device import get_device_id, get_torch_device
from verl.utils.debug.eu_derpo import EUDERPOObserver, clear_eu_derpo_on_error
from verl.utils.moonlight import is_moonlight
from verl.utils.megatron.pipeline_parallel import make_batch_generator
from verl.utils.megatron.router_replay_patch import RouterReplay, RouterReplayAction
from verl.utils.megatron.router_replay_utils import (
    RouterReplayHelper,
    merge_router_topk_indices,
    pp_gather,
    reorder_and_merge_vpp_layers,
    set_router_replay_data,
)
from verl.utils.debug.router_shift import RouterShiftObserver, clear_router_shift_on_error
from verl.utils.megatron.tensor_parallel import vocab_parallel_entropy, vocab_parallel_log_probs_from_logits
from verl.utils.megatron_utils import get_megatron_mtp_loss, get_model_config, megatron_model_cpu_data_bytes, unwrap_model
from verl.utils.logger import print_rank_0
from verl.utils.memory_utils import log_eu_derpo_memory, log_r3_cuda_phase
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import broadcast_dict_tensor
from verl.workers.actor import BasePPOActor
from verl.workers.config import MtpConfig

__all__ = ["MegatronPPOActor"]


logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _gather_diagnostic_values(values: torch.Tensor) -> torch.Tensor:
    """Gather detached diagnostics across PP and dense-DP groups for logging only."""
    values = values.detach().float().flatten().to(get_device_id())
    for world_size, group in (
        (mpu.get_pipeline_model_parallel_world_size(), mpu.get_pipeline_model_parallel_group()),
        (mpu.get_data_parallel_world_size(), mpu.get_data_parallel_group()),
    ):
        if world_size == 1:
            continue
        size = torch.tensor([values.numel()], dtype=torch.int64, device=values.device)
        sizes = [torch.zeros_like(size) for _ in range(world_size)]
        torch.distributed.all_gather(sizes, size, group=group)
        maximum = max(item.item() for item in sizes)
        padded = torch.zeros(maximum, dtype=torch.float32, device=values.device)
        padded[: values.numel()] = values
        gathered = [torch.empty_like(padded) for _ in sizes]
        torch.distributed.all_gather(gathered, padded, group=group)
        values = torch.cat([item[: length.item()] for item, length in zip(gathered, sizes, strict=True)])
    return values.cpu()


def _global_mctr_outward_p95(values: torch.Tensor) -> tuple[float | None, int]:
    """Exact global quantile with TP-rank-0 ownership of replicated cluster metadata."""
    if mpu.get_pipeline_model_parallel_world_size() != 1:
        raise RuntimeError("EU-DERPO V1.6 MCTR ownership contract requires PP=1")
    owned = values.detach().float().flatten()
    if mpu.get_tensor_model_parallel_rank() != 0:
        owned = owned[:0]
    q_owned, count_owned = distributed_exact_p95(owned.to(get_device_id()), mpu.get_data_parallel_group())
    if mpu.get_tensor_model_parallel_rank() == 0 and count_owned:
        q_raw = float(q_owned) if q_owned is not None else float("nan")
        count = count_owned
    else:
        q_raw = float("nan")
        count = 0
    payload = torch.tensor([q_raw, count], dtype=torch.float64, device=get_device_id())
    if mpu.get_tensor_model_parallel_world_size() > 1:
        torch.distributed.broadcast(
            payload,
            src=mpu.get_tensor_model_parallel_src_rank(),
            group=mpu.get_tensor_model_parallel_group(),
        )
    count = int(payload[1].item())
    if count and torch.isfinite(payload[0]):
        bounds = torch.tensor([payload[0], payload[0]], dtype=torch.float64, device=payload.device)
        torch.distributed.all_reduce(bounds[:1], op=torch.distributed.ReduceOp.MIN)
        torch.distributed.all_reduce(bounds[1:], op=torch.distributed.ReduceOp.MAX)
        if not torch.isclose(bounds[0], bounds[1], rtol=0, atol=1.0e-12):
            raise RuntimeError("EU-DERPO V1.6 MCTR delta input differs across actor ranks")
        return payload[0].item(), count
    if count:
        return float("nan"), count
    return None, 0


def _append_eu_derpo_scalar_metrics(metrics, observer_metrics):
    structured = {"first_route_mismatch", "route_phase_execution", "route_attribution"}
    by_layer = {
        "layer_mismatch_count",
        "gradient_hook_count_by_layer",
        "utility_edge_count_by_layer",
        "aux_reduce_count_by_layer",
        "main_grad_add_count_by_layer",
    }
    for key, value in observer_metrics.items():
        if key in structured:
            continue
        if key in by_layer:
            for layer, count in enumerate(value):
                metrics[f"actor/eu_derpo/{key}_{layer}"] = [count]
        elif not isinstance(value, list):
            metrics[f"actor/eu_derpo/{key}"] = [value]


class _GroupBoundedTeacher:
    """Keep compact full-minibatch diagnostics while consuming each actual-F row once.

    The observer supplies a complete group's already TP-summed utility scratch.
    No collective, model call, or parameter-gradient mutation occurs here.
    """

    def __init__(self, observer, batch, utility_config, delta, diagnostics_only, anchor, importance_cap=5.0):
        self.observer = observer
        self.data = {
            name: batch[name].detach().cpu()
            for name in ("eu_derpo_sample_ids", "eu_derpo_prompt_group", "rollout_log_probs",
                         "advantages", "response_mask")
        }
        self.batch_size = len(self.data["eu_derpo_sample_ids"])
        self.utility_config = utility_config
        self.importance_cap = importance_cap
        self.delta = float(delta)
        self.diagnostics_only = diagnostics_only
        self.anchor = anchor
        self.cursor = 0
        self.compact = {}
        self.coefficient_totals = eu_derpo_v183.coefficient_accumulator()
        self.teacher_totals = {}
        self.normalized = None
        self.skipped = None
        self.total_active = None
        self.numerator = torch.zeros((), dtype=torch.float64)
        self.post_backward_seconds = 0.0
        self._stats_type = None

    @torch.no_grad()
    def __call__(self, first, stop, utility_sum, utility_sum_sq, utility_count):
        first, stop = int(first), int(stop)
        if first != self.cursor or not first < stop <= self.batch_size:
            raise RuntimeError("EU-DERPO group teacher rows are incomplete, duplicated, or out of order")
        span = slice(first, stop)
        groups = self.data["eu_derpo_prompt_group"]
        if (not torch.all(groups[span] == groups[first])
                or int((groups == groups[first]).sum()) != stop - first):
            raise RuntimeError("EU-DERPO group teacher requires one complete prompt group")
        utility_sum = utility_sum.detach().cpu()
        utility_count = utility_count.detach().cpu()
        if utility_sum.shape != utility_count.shape or utility_sum.shape[0] != stop - first:
            raise RuntimeError("EU-DERPO group teacher utility rows do not match the closed group")
        if utility_sum_sq is not None and utility_sum_sq.shape != utility_sum.shape:
            raise RuntimeError("EU-DERPO group teacher squared utility shape differs")

        started = time.perf_counter()
        seen = 0
        for offset, row in enumerate(self.observer.consume_post_backward_rows(
            self.data["eu_derpo_sample_ids"][span]
        )):
            if offset >= stop - first:
                raise RuntimeError("EU-DERPO group teacher received an extra actual-F row")
            local_row = first + offset
            row_span = slice(local_row, local_row + 1)
            # Preserve legacy's FP64 numerator addition in original response order.
            # Each call still uses the unchanged production statistics implementation.
            stats, numerator = eu_derpo_v183.post_backward_statistics(
                (row,), self.data["rollout_log_probs"][row_span],
                self.data["advantages"][row_span], self.data["response_mask"][row_span],
                self.observer.num_experts, self.delta, self.diagnostics_only, self.anchor, self.importance_cap, self.coefficient_totals,
            )
            self.numerator += numerator
            for name in ("count", "rho", "divergence", "mask", "advantage",
                         "directional_outward", "log_arithmetic_ratio"):
                value = getattr(stats, name)
                if name not in self.compact:
                    self.compact[name] = value.new_empty((self.batch_size, *value.shape[1:]))
                self.compact[name][row_span].copy_(value)
            self._stats_type = type(stats)
            seen += 1
        if seen != stop - first:
            raise RuntimeError("EU-DERPO group teacher missed an actual-F response")
        self.post_backward_seconds += time.perf_counter() - started
        stats = self._stats_type(**{name: value[span] for name, value in self.compact.items()})
        if not torch.equal(stats.count, utility_count):
            raise RuntimeError("EU-DERPO group teacher actual-F and TP-summed utility edge counts differ")
        normalized, skipped = normalize_group_utility(
            utility_sum, utility_count, groups[span], self.utility_config.eps_u,
            self.utility_config.min_group_size, self.utility_config.min_std,
            diagnostics=self.teacher_totals, keep_mask=stats.mask,
        )
        active = stats.active.sum((1, 2)).float()
        if self.normalized is None:
            self.normalized = normalized.new_empty((self.batch_size, *normalized.shape[1:]))
            self.skipped = skipped.new_empty((self.batch_size, *skipped.shape[1:]))
            self.total_active = active.new_empty(self.batch_size)
        self.normalized[span].copy_(normalized)
        self.skipped[span].copy_(skipped)
        self.total_active[span].copy_(active)
        self.cursor = stop
        return stats, normalized, active

    def finish(self):
        if self.cursor != self.batch_size or self._stats_type is None:
            raise RuntimeError("EU-DERPO group teacher did not cover the complete optimizer minibatch")
        stats = self._stats_type(**self.compact)
        return stats, self.numerator, self.normalized, self.skipped, self.total_active


class MegatronPPOActor(BasePPOActor):
    def __init__(
        self,
        config,
        model_config,
        hf_config,
        tf_config,
        actor_module: nn.ModuleList,
        actor_optimizer: DistributedOptimizer,
        mtp_config: MtpConfig = None,
    ):
        """MeagtronPPOActor class. This class implements the simple PPO logics when the model is built with Megatron.

        Args:
            config (OmegaConf): the basic config that contains the hyper-parameters of PPO Actor. It must contain

                ``ppo_micro_batch_size_per_gpu``: micro batch size when updating ppo.

                ``ppo_mini_batch_size``: minibatch size when updating ppo using the batch data.

                ``ppo_epochs``: number of epochs to update the actor using the batch data.

                ``shuffle``: whether to shuffle the data after each ppo epoch.

                ``clip_ratio``: clip ratio of the ppo algorithm. See https://arxiv.org/abs/1707.06347.

                ``entropy_coeff``: entropy coefficient of the PPO loss. See https://arxiv.org/abs/1707.06347.
            model_config (OmegaConf): model configuration. It must contains ``model_config.vocab_size`` and
                ``model_config.hidden_size``
            hf_config (PretrainedConfig): huggingface config
            tf_config (TransformerConfig): mcore transformer config
            mtp_config (MtpConfig): mtp config, default None
            actor_module (nn.ModuleList): actor module is a ModuleList that contains a list of nn.Module in this
                pp stage.
                each nn.Module in this rank holds a vpp module chunk. See https://arxiv.org/pdf/2104.04473.pdf for
                more details.
                The actor module has some constraints to follow in order to use the updating logics implemented here

                1. It must implement unpad_input before any computation and pad_input after all the computation.
                Remove padding is an
                optimization that removes the padding tokens. See unpad_input and pad_input function in flash-attn
                (https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/bert_padding.py).

                2. Each pp stage must return the hidden state with the same shape [total_nnz, 1, hidden_size],
                where total_nnz is the number of valid tokens in this batch. If sequence parallel is enabled, the size
                of the hidden state is [total_nnz // tp, 1, hidden_size].
            actor_optimizer (DistributedOptimizer): currently, we only support DistributedOptimizer in Megatron.
                It implements
                zero1 optimizer that shards the optimizer state across dp ranks.

        >>> from megatron.training import get_model
        >>> from megatron.optimizer import get_megatron_optimizer
        >>> actor_module = get_model(megatron_actor_model_provider, wrap_with_ddp=True)
        >>> actor_module = nn.ModuleList(actor_module)
        >>> actor_optimizer = get_megatron_optimizer(actor_module)
        >>> actor = MegatronPPOActor(config=config,
        >>>                          model_config=actor_model_config,
        >>>                          hf_config=hf_config,
        >>>                          tf_config=tf_config,
        >>>                          actor_module=actor_module,
        >>>                          actor_optimizer=actor_optimizer)
        """
        super().__init__(config)
        self._validate_config(config)
        self.model_config = model_config
        self.hf_config = hf_config
        self.tf_config = tf_config
        self.mtp_config = mtp_config
        self.actor_module = actor_module
        self.actor_optimizer: DistributedOptimizer = actor_optimizer

        if self.mtp_config:
            assert self.mtp_config.enable, "MTP requires mtp_config.enable to be True"

        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if getattr(self.mtp_config, "enable", False) and self.use_fused_kernels:
            self.use_fused_kernels = False
            logger.warning_once(
                "MTP is not compatible with fused kernels for now. Automatically disable use_fused_kernels."
            )
        if self.use_fused_kernels and not getattr(self.config, "overlap_moe_expert_parallel_comm", False):
            # do not patch if overlap_moe_expert_parallel_comm is enabled
            logger.warning_once(
                "Recommend to disable use_fused_kernels since the fused kernel's performance is broken for triton>=3.3"
                "Unless you are using a very old version of triton < 3.3"
            )
            from verl.models.mcore.model_forward_fused import patch_fused_forward

            for model in self.actor_module:
                patch_fused_forward(model)
        else:
            from verl.models.mcore.mtp_patch import patch_postprocess

            for model in self.actor_module:
                if self.mtp_config:
                    from verl.models.mcore.mtp_patch import patch_mtp_layer_get_embeddings

                    patch_postprocess(model)

                    if self.mtp_config.detach_encoder:
                        patch_mtp_layer_get_embeddings(model)

        self.optimizer_step_args = OmegaConf.create(
            {
                "skip_grad": None,
                "overlap_dp_param_comm": False,
                "overlap_dp_grad_comm": False,
                "gradient_accumulation_steps": 1,
                "sequence_parallel": self.tf_config.sequence_parallel,
                "DDP_impl": "local",
                "layernorm_allreduce_bucket_threshold": 0,
                "reduce_grads_use_alltoall": False,
            }
        )

        self.router_replay = self.config.router_replay
        self.enable_routing_replay = self.router_replay.mode != "disabled"
        if self.enable_routing_replay:
            self.mini_layer_topk_idx_list = []
        self.router_shift_observer = None
        if (
            self.config.router_shift_diagnostics.enabled
            or self.config.router_shift_weighting.enabled
        ):
            self.router_shift_observer = RouterShiftObserver(
                [unwrap_model(model) for model in self.actor_module], self.tf_config
            )
        self.eu_derpo_observer = None
        self._eu_derpo_rollout_routes = None
        self._eu_derpo_rollout_route_mask = None
        self._eu_derpo_optimizer_generation = 0
        self._eu_derpo_delta_current = None
        self.mctr_controller = None
        if self.config.eu_derpo.enabled:
            if float(self.actor_optimizer.get_loss_scale().item()) != 1.0:
                raise ValueError("EU-DERPO V1.2.1 alpha sensitivity requires unit BF16 loss scale")
            optimizer_override = self.config.optim.override_optimizer_config or {}
            expected_replay = (
                "R3_OLD_ONLY" if self.config.eu_derpo.version in {"1.3", "1.4", "1.6"} else "disabled"
            )
            conflicts = {
                "router_replay": self.config.router_replay.mode != expected_replay,
                "router_shift_diagnostics": self.config.router_shift_diagnostics.enabled,
                "router_shift_weighting": self.config.router_shift_weighting.enabled,
                "entropy": self.config.entropy_coeff != 0 or self.config.calculate_entropy,
                "kl_loss": self.config.use_kl_loss,
                "mtp_loss": bool(self.mtp_config and self.mtp_config.enable_train),
                "ppo_epochs": self.config.ppo_epochs != 1,
                "shuffle": self.config.shuffle,
                "dynamic_batch": self.config.use_dynamic_bsz,
                "micro_batch": self.config.ppo_micro_batch_size_per_gpu != 1,
                "loss_aggregation": self.config.loss_agg_mode != "token-mean",
                "phase_offload": (
                    not self.config.megatron.param_offload
                    or not self.config.megatron.optimizer_offload
                    or self.config.megatron.grad_offload
                ),
                "native_hdo_cpu_offload": (
                    optimizer_override.get("optimizer_cpu_offload") is not True
                    or optimizer_override.get("optimizer_offload_fraction") != 0.75
                ),
            }
            enabled_conflicts = [name for name, enabled in conflicts.items() if enabled]
            if enabled_conflicts:
                raise ValueError(f"EU-DERPO V1.2.1 incompatible actor settings: {enabled_conflicts}")
            print_rank_0(
                "EU-DERPO optimizer_cpu_offload_enabled=1 optimizer_offload_fraction=0.75"
            )
            self.eu_derpo_observer = EUDERPOObserver(
                [unwrap_model(model) for model in self.actor_module],
                self.tf_config,
                diagnostics=self.config.eu_derpo.routing_utility.diagnostics,
                route_attribution=self.config.eu_derpo.route_attribution,
                staging_mib=self.config.eu_derpo.staging_mib,
                cache_backend=self.config.eu_derpo.cache_backend,
                cache_root=self.config.eu_derpo.cache_root,
                cache_attempt_id=self.config.eu_derpo.cache_attempt_id,
                cache_ram_node_bytes=self.config.eu_derpo.cache_ram_node_bytes,
                cache_io_batch_mib=self.config.eu_derpo.cache_io_batch_mib,
                cache_ram_soft_fraction=self.config.eu_derpo.cache_ram_soft_fraction,
                cache_pressure_evict_mib=self.config.eu_derpo.cache_pressure_evict_mib,
                utility_execution_mode=self.config.eu_derpo.utility_execution_mode,
                moonlight=is_moonlight(hf_config),
                utility_async_prefetch=self.config.eu_derpo.utility_async_prefetch,
                lambda_u=self.config.eu_derpo.routing_utility.lambda_u,
            )
            if self.config.eu_derpo.version in {"1.6", "1.7", "1.8", "1.8.2", "1.8.3"}:
                dppo = self.config.eu_derpo.expert_cluster_dppo
                mctr = self.config.eu_derpo.mctr
                self.mctr_controller = P95MCTRController(
                    dppo.delta_e, mctr.beta, mctr.delta_min, mctr.delta_max, mode=mctr.mode
                )

        config = get_model_config(self.actor_module[0])
        print(config)
        config.finalize_model_grads_func = finalize_model_grads

    def set_eu_derpo_rollout_route_diagnostic(self, routes: torch.Tensor, response_mask: torch.Tensor) -> None:
        if self.config.eu_derpo.version not in {"1.3", "1.4", "1.6"}:
            raise RuntimeError("rollout/current route diagnostic requires partial alignment")
        if routes.device.type != "cpu" or routes.dtype != torch.uint8:
            raise RuntimeError("V1.3 rollout route diagnostic must be a CPU uint8 tensor")
        if routes.ndim != 4 or response_mask.shape != routes.shape[:2]:
            raise RuntimeError("V1.3 rollout route diagnostic shape contract failed")
        self._eu_derpo_rollout_routes = routes
        self._eu_derpo_rollout_route_mask = response_mask.detach().cpu().bool()

    def clear_eu_derpo_rollout_route_diagnostic(self) -> None:
        self._eu_derpo_rollout_routes = None
        self._eu_derpo_rollout_route_mask = None

    def eu_derpo_checkpoint_state(self):
        return self.mctr_controller.state_dict() if self.mctr_controller is not None else None

    def load_eu_derpo_checkpoint_state(self, state):
        if self.mctr_controller is None or state is None:
            raise ValueError("EU-DERPO V1.6 resume requires MCTR controller checkpoint state")
        self.mctr_controller.load_state_dict(state)

    def _validate_config(self, config) -> None:
        """Validate config options not implemented for Megatron backend"""
        assert config.get("ulysses_sequence_parallel_size", 1) == 1
        if config.get("shuffle", False):
            assert config.data_loader_seed is not None, "If shuffle dataloader, seed must be manually set"
        if config.megatron.tensor_model_parallel_size == 1:
            print("[Warining] Because actor tp size == 1, set sp to False")
            config.megatron.sequence_parallel = False
        self.config = config

    @GPUMemoryLogger(role="megatron actor", logger=logger)
    @clear_eu_derpo_on_error
    @clear_router_shift_on_error
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            DataProto: torch.Tensor: the log_prob tensor
        """
        prev_modes = [m.training for m in self.actor_module]
        for module in self.actor_module:
            module.eval()
        use_dynamic_bsz = data.meta_info.get("use_dynamic_bsz", False)
        micro_batch_size = data.meta_info.get("micro_batch_size", None)
        max_token_len = data.meta_info.get("max_token_len", None)
        if use_dynamic_bsz:
            assert max_token_len is not None, "max_token_len must be set when use_dynamic_bsz is True"
            max_token_len = max_token_len * self.config.megatron.context_parallel_size
        else:
            assert micro_batch_size is not None, (
                "micro batch size is needed for forward compute when use_dynamic_bsz is False"
            )

        def compute_logprobs_fn(output, data, use_dynamic_bsz=False, indices=None):
            response = data["responses"]
            response_length = response.size(1)
            log_probs = output["log_probs"][:, -response_length - 1 : -1].contiguous()
            return {"log_probs": log_probs}

        # We make recompute_old_log_prob by default here.
        # TODO (zhangchi.usc1992): actually, this function should only return log_prob and this logic should be
        # handled by user outside
        recompute_old_log_prob = self.config.get("recompute_old_log_prob", True)

        entropys = torch.Tensor()
        if recompute_old_log_prob:
            select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
            if self.router_shift_observer is not None:
                select_keys.append("router_shift_sample_ids")

            if self.enable_routing_replay and self.config.router_replay.mode in {"R3", "R3_OLD_ONLY"}:
                assert "routed_experts" in data.batch.keys(), "routed_experts must be in data.batch.keys()"
                select_keys.append("routed_experts")
                if self.config.router_replay.mode == "R3_OLD_ONLY":
                    select_keys.append("response_mask")

            batch = data.select(batch_keys=select_keys).batch
            input_ids = batch["input_ids"]
            batch_size = input_ids.size(0)
            response = batch["responses"]
            response_length = response.size(1)
            if self.router_shift_observer is not None:
                self.router_shift_observer.start_old_batch()
            with torch.no_grad():
                output = self.forward_backward_batch(
                    data,
                    forward_only=True,
                    post_process_fn=compute_logprobs_fn,
                    calculate_entropy=calculate_entropy,
                    use_dynamic_bsz=use_dynamic_bsz,
                    micro_batch_size=micro_batch_size,
                    max_token_len=max_token_len,
                )
                if mpu.is_pipeline_last_stage(ignore_virtual=True):
                    # only on last rank. It should be on every tp rank
                    if calculate_entropy:
                        log_probs = [o[0]["log_probs"] for o in output["output"]]  # (bs, seq_size)
                    else:
                        log_probs = [o["log_probs"] for o in output["output"]]  # (bs, seq_size)
                    log_probs = torch.cat(log_probs, dim=0).to(torch.float32)
                    if use_dynamic_bsz:
                        indices = output["indices"]
                        indices = list(itertools.chain.from_iterable(indices))
                        assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
                        revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
                        log_probs = log_probs[revert_indices]
                else:
                    log_probs = torch.empty(
                        size=(batch_size, response_length), dtype=torch.float32, device=input_ids.device
                    )
                log_probs = log_probs.to(get_device_id())
                # broadcast across pp ranks
                torch.distributed.broadcast(
                    tensor=log_probs,
                    src=mpu.get_pipeline_model_parallel_last_rank(),
                    group=mpu.get_pipeline_model_parallel_group(),
                    async_op=False,
                )
                log_probs = log_probs.to("cpu")
                if calculate_entropy:
                    # Note that o[0] is metrics, o[1] is entropy
                    if mpu.is_pipeline_last_stage(ignore_virtual=True):
                        entropys = torch.cat([o[1] for o in output["output"]], dim=0)
                        entropys = entropys.to(torch.float32)
                        if use_dynamic_bsz:
                            indices = output["indices"]
                            indices = list(itertools.chain.from_iterable(indices))
                            assert len(indices) == entropys.size(0), f"{len(indices)} vs. {entropys.size()}"
                            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
                            entropys = entropys[revert_indices]
                    else:
                        entropys = torch.empty(
                            size=(batch_size, response_length), dtype=torch.float32, device=input_ids.device
                        )
                    # broadcast across pp ranks
                    entropys = entropys.to(get_device_id())
                    torch.distributed.broadcast(
                        tensor=entropys,
                        src=mpu.get_pipeline_model_parallel_last_rank(),
                        group=mpu.get_pipeline_model_parallel_group(),
                        async_op=False,
                    )
                    entropys = entropys.to("cpu")
                layers_topk_idx = None

                if RouterReplayHelper.is_r2_record_action(self.tf_config):
                    # (bs, max_seq_len/response_len,local_layer_num,topk)
                    layers_topk_idx = output["mini_layer_topk_idx_tensor"].to(torch.uint8)
                    if use_dynamic_bsz:
                        indices = output["indices"]
                        indices = list(itertools.chain.from_iterable(indices))
                        assert len(indices) == layers_topk_idx.size(0), f"{len(indices)} vs. {layers_topk_idx.size()}"
                        revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
                        layers_topk_idx = layers_topk_idx[revert_indices]
                    layers_topk_idx = pp_gather(layers_topk_idx, self.tf_config)
                if self.router_shift_observer is not None:
                    self.router_shift_observer.finish_old_batch()
        # add empty cache after each compute
        get_torch_device().empty_cache()

        for module, mode in zip(self.actor_module, prev_modes, strict=False):
            module.train(mode)
        return log_probs, entropys, layers_topk_idx

    def make_minibatch_iterator(self, data: DataProto) -> Iterable[DataProto]:
        """Make minibatch iterator for updating the actor

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64, where
                ``sequence_length = prompt_length + response_length``

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64

                ``responses``: tensor of shape [batch_size, response_length]. torch.int64. Note that
                responses = input_ids[:, -response_length:]

                ``old_log_probs``: tensor of shape [batch_size, response_length]. torch.float32. The log probability
                of responses.

                ``advantages``: tensor of shape [batch_size, response_length]. torch.float32. The advantages of
                responses.
                See PPO paper for details. https://arxiv.org/abs/1707.06347

        Returns:

        """
        select_keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "response_mask",
            "position_ids",
            "advantages",
        ]
        if self.eu_derpo_observer is None or self.config.eu_derpo.version in {"1.3", "1.4", "1.6"}:
            select_keys.append("old_log_probs")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        # Include pre-computed IS weights if present in batch
        # Weights are computed centrally in trainer and added to batch when algorithm.rollout_is=True
        if "rollout_is_weights" in data.batch.keys():
            select_keys.append("rollout_is_weights")
        # Include rollout_log_probs for computing rollout_corr metrics in bypass mode
        if "rollout_log_probs" in data.batch.keys():
            select_keys.append("rollout_log_probs")
        if self.router_shift_observer is not None:
            select_keys.append("router_shift_sample_ids")
        if self.eu_derpo_observer is not None:
            select_keys.extend(["eu_derpo_sample_ids", "eu_derpo_prompt_group"])
        self.has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        # router replay
        if self.config.router_replay.mode in {"R2", "R3"}:
            select_keys.append("routed_experts")
        if self.has_multi_modal_inputs:
            data = data.select(select_keys, ["multi_modal_inputs"])
        else:
            data = data.select(batch_keys=select_keys)

        if self.eu_derpo_observer is not None:
            yielded = audit_optimizer_minibatches(
                len(data), self.config.ppo_epochs, self.config.ppo_mini_batch_size
            )
            rollout_n = int(data.meta_info.get("eu_derpo_rollout_n", 0))
            validate_prompt_groups(data.batch["eu_derpo_prompt_group"], rollout_n)
            if yielded != 1:
                raise RuntimeError(
                    "EU-DERPO V1.2.1 F-single-source implementation requires one actual optimizer mini-step; "
                    f"expanded_batch={len(data)}, normalized_mini_batch={self.config.ppo_mini_batch_size}, "
                    f"ppo_epochs={self.config.ppo_epochs}, yielded={yielded}"
                )
            data.meta_info["eu_derpo_expanded_batch_size"] = len(data)
            data.meta_info["eu_derpo_expected_optimizer_minibatches"] = yielded

        return data.make_iterator(
            mini_batch_size=self.config.ppo_mini_batch_size,
            epochs=self.config.ppo_epochs,
            seed=self.config.data_loader_seed,
            dataloader_kwargs={"shuffle": self.config.shuffle},
        )

    @clear_router_shift_on_error
    def forward_backward_batch(
        self,
        data: DataProto,
        forward_only=False,
        post_process_fn=None,
        calculate_entropy=False,
        use_dynamic_bsz=False,
        micro_batch_size=None,
        max_token_len=None,
        mini_batch_size=None,
    ):
        """
        We assume:
        - The model takes input: (input_ids, attention_mask, position_ids). No rmpad for the input
        - The communication shape is (total_nnz_pad_to_sp // tp_size, 1, hidden_size) if sequence parallel is enabled
        """
        # broadcast from last pp rank to all other pp ranks
        # TODO: actually, we just need to control the sampling order.
        cpu_microbatch_staging = mpu.get_pipeline_model_parallel_world_size() == 1 and (
            self.config.router_replay.mode == "R3"
            or self.config.policy_loss.loss_mode in {"dppo_tv", "dppo_kl"}
            or (self.config.eu_derpo.enabled and self.config.eu_derpo.version == "1.8.3"
                and self.config.policy_loss.loss_mode == "vanilla" and not forward_only
                and not use_dynamic_bsz and micro_batch_size == 1
                and all(isinstance(value, torch.Tensor) and value.device.type == "cpu"
                        for value in data.batch.values()))
        )
        if cpu_microbatch_staging:
            # PP1 already owns every layer; preserve CPU rows until each microbatch H2D.
            mini_batch = data
            if not use_dynamic_bsz and (
                "multi_modal_inputs" in data.non_tensor_batch or data.batch["position_ids"].dim() == 3
            ):
                # Only the local containers may be mutated; tensor leaves and payloads stay shared.
                mini_batch = DataProto(
                    batch=TensorDict(
                        dict(data.batch.items()), batch_size=data.batch.batch_size,
                        device=data.batch.device, names=data.batch.names,
                    ),
                    non_tensor_batch=data.non_tensor_batch.copy(),
                    meta_info=data.meta_info,
                )
            mini_batch = mini_batch.to("cpu")
        else:
            data.to(get_device_id())
            data.batch = data.batch.contiguous()
            mini_batch = data
            broadcast_dict_tensor(
                mini_batch.batch,
                src=mpu.get_pipeline_model_parallel_last_rank(),
                group=mpu.get_pipeline_model_parallel_group(),
            )
            mini_batch.to("cpu")
        # Fixed PP1 batches can be locked; forward_step converts each attention mask locally.
        if use_dynamic_bsz or not cpu_microbatch_staging:
            mini_batch.batch["attention_mask"] = mini_batch.batch["attention_mask"].to(bool)
        self.has_multi_modal_inputs = "multi_modal_inputs" in mini_batch.non_tensor_batch.keys()
        if self.has_multi_modal_inputs:
            mini_batch.batch["multi_modal_inputs"] = mini_batch.non_tensor_batch["multi_modal_inputs"]
            mini_batch.batch["multi_modal_inputs_idx"] = torch.Tensor(
                list(range(len(mini_batch.non_tensor_batch["multi_modal_inputs"])))
            ).to(torch.int64)

        if mini_batch.batch["position_ids"].dim() == 3:  # qwen2vl mrope [bs, 3, seq_len]
            mini_batch.batch["position_ids"] = mini_batch.batch["position_ids"][
                :, 0
            ]  # mcore patch recompute qwen2vl's pos ids during forward

        indices = None
        temperature = data.meta_info["temperature"]
        if use_dynamic_bsz:
            assert max_token_len is not None, "max_token_len must be set when use_dynamic_bsz is True"
            dp_group = mpu.get_data_parallel_group()
            vpp_size = mpu.get_virtual_pipeline_model_parallel_world_size()
            if vpp_size is not None and vpp_size > 1:
                microbatch_group_size_per_vp_stage = self.tf_config.microbatch_group_size_per_vp_stage
                micro_batches, indices = rearrange_micro_batches(
                    batch=mini_batch.batch,
                    num_batches_divided_by=microbatch_group_size_per_vp_stage,
                    max_token_len=max_token_len,
                    dp_group=dp_group,
                )
                assert len(micro_batches) % self.tf_config.microbatch_group_size_per_vp_stage == 0, (
                    f"micro_batches {micro_batches} must be divisible by microbatch_group_size_per_vp_stage "
                    f"{microbatch_group_size_per_vp_stage} for megatron backend"
                )
            else:
                micro_batches, indices = rearrange_micro_batches(
                    batch=mini_batch.batch, max_token_len=max_token_len, dp_group=dp_group
                )
            total_seqlen = max_token_len
        else:
            assert micro_batch_size is not None, (
                "micro_batch_size is needed to be passed in when not using dynamic batch size"
            )
            micro_batches = mini_batch.batch.split(micro_batch_size)
            seq_len = micro_batches[0]["input_ids"].shape[1]
            total_seqlen = micro_batch_size * seq_len
        # compute input shapes for pp stages
        n_micro_batch = len(micro_batches)
        model_forward_seconds = 0.0

        forward_backward_func = get_forward_backward_func()

        def loss_func(output, data, meta_info, eu_derpo_sample_ids=None, eu_derpo_f_routes=None):
            # For memory efficiency
            # We move calculation of entropy to compute_log_probs, forward_only == True
            log_probs = None
            entropy = None
            if isinstance(output, dict):
                log_probs = output["log_probs"]
                if "entropy" in output:
                    entropy = output["entropy"]
            else:
                assert isinstance(output, torch.Tensor)
                log_probs = output

            device = log_probs.device
            metrics = {}
            if forward_only:
                if post_process_fn is None:
                    pass
                    # metrics["logits"] = output
                else:
                    stats = post_process_fn(output, data)
                    metrics.update(stats)
                if not calculate_entropy:
                    return torch.tensor(1.0, device=device), metrics

            responses = data["responses"]
            response_length = responses.size(1)
            response_mask = data["response_mask"].to(bool)
            loss_agg_mode = self.config.loss_agg_mode
            # compute policy loss
            log_prob = log_probs[:, -response_length - 1 : -1].contiguous()
            ret_entropy = None
            stats = {}
            if not forward_only:
                advantages = data["advantages"]

                entropy_coeff = self.config.entropy_coeff
                loss_agg_mode = self.config.loss_agg_mode

                loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                if self.config.eu_derpo.enabled:
                    if eu_derpo_f_routes is None or eu_derpo_sample_ids is None:
                        raise RuntimeError("EU-DERPO loss closure is missing its actual-F route snapshot")
                    routes = eu_derpo_f_routes.to(device)
                    dppo = self.config.eu_derpo.expert_cluster_dppo
                    eu_stats = (eu_derpo_v18.cluster_statistics if self.config.eu_derpo.version in {"1.8", "1.8.2", "1.8.3"} else cluster_statistics)(
                        log_prob.detach(),
                        data.get("rollout_log_probs"),
                        advantages,
                        response_mask,
                        routes,
                        self.eu_derpo_observer.num_experts,
                        self._eu_derpo_delta_current if self.mctr_controller is not None else dppo.delta_e,
                        dppo.diagnostics_only,
                        **({"importance_cap": dppo.importance_cap} if self.config.eu_derpo.version == "1.8.3" else {}),
                        aligned_old_logp=(
                            data.get("old_log_probs")
                            if self.config.eu_derpo.version in {"1.3", "1.4", "1.6"}
                            else None
                        ),
                        optimization_anchor=self.config.eu_derpo.behavior_expert_is.behavior_source,
                    )
                    active_total = eu_stats.active.sum((1, 2)).float()
                    if self.config.eu_derpo.version == "1.8.3":
                        coefficient = eu_derpo_v183.schedule_coefficients(
                            eu_stats, routes, response_mask, mini_batch.meta_info["v183_global_tokens"],
                            n_micro_batch, mpu.get_data_parallel_world_size(),
                        )
                    elif self.config.eu_derpo.version == "1.8.2":
                        coefficient, _ = eu_derpo_v182.edppo_token_coefficients(eu_stats, routes, response_mask)
                    else:
                        coefficient, _ = (eu_derpo_v18.edppo_token_coefficients if self.config.eu_derpo.version == "1.8" else edppo_token_coefficients)(
                            eu_stats, routes, response_mask, active_total
                        )
                    if coefficient.shape != log_prob.shape or not torch.isfinite(coefficient).all():
                        raise RuntimeError("EU-DERPO actual-F token coefficient is non-finite or misaligned")
                    self.eu_derpo_observer.record_main_logprobs(
                        eu_derpo_sample_ids, eu_derpo_f_routes, log_prob.detach()
                    )
                    # The schedule averages these per-microbatch surrogates. Its scalar value
                    # differs from J_E-DPPO; its pure-math test checks the first-order gradient.
                    main_log_prob = (log_prob.masked_fill(~response_mask.bool(), 0)
                                     if self.config.eu_derpo.version in {"1.8.2", "1.8.3"} else log_prob)
                    pg_loss = -(coefficient * main_log_prob.float()).sum()
                    pg_metrics = {"actor/eu_derpo/surrogate_loss": pg_loss.detach().item()}
                else:
                    old_log_prob = data["old_log_probs"]
                    policy_loss_fn = get_policy_loss_fn(loss_mode)
                    if self.config.router_shift_weighting.enabled and loss_mode not in {"vanilla", "gspo"}:
                        raise RuntimeError("router-shift weighting is currently connected only to vanilla and GSPO losses")

                    # Extract pre-computed rollout correction weights if present
                    # Weights are computed centrally in trainer and added when algorithm.rollout_is=True
                    rollout_is_weights = data.get("rollout_is_weights", None)
                    policy_loss_kwargs = {}
                    if loss_mode in {"dppo_tv", "dppo_kl"}:
                        policy_loss_kwargs.update(rollout_log_probs=data.get("rollout_log_probs"),
                                                  dppo_stats=self._dppo_stats)
                    if self.config.router_shift_weighting.enabled:
                        policy_loss_kwargs["router_shift_gamma"] = data["router_shift_gamma"]
                    pg_loss, pg_metrics = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        loss_agg_mode=loss_agg_mode,
                        config=self.config,
                        rollout_is_weights=rollout_is_weights,
                        **policy_loss_kwargs,
                    )
                stats.update(pg_metrics)

                # Skip if using bypass_mode loss (metrics already computed in pg_metrics)
                rollout_log_prob = data.get("rollout_log_probs", None)
                if loss_mode != "bypass_mode" and rollout_log_prob is not None:
                    # Compute metrics using CURRENT policy π_θ vs π_rollout
                    # Tracks evolving off-policy gap as π_θ updates during mini-batch training
                    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_corr_metrics_from_logprobs

                    rollout_corr_metrics = compute_rollout_corr_metrics_from_logprobs(
                        log_prob=log_prob,
                        rollout_log_prob=rollout_log_prob,
                        response_mask=response_mask,
                    )
                    stats.update(rollout_corr_metrics)

                stats["actor/pg_loss"] = pg_loss.detach().item()
                policy_loss = pg_loss

            if calculate_entropy:
                entropy = output["entropy"][:, -response_length - 1 : -1].contiguous()
                if not forward_only:
                    entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                    entropy_coeff = meta_info["entropy_coeff"]
                    policy_loss = pg_loss - entropy_coeff * entropy_loss
                else:
                    ret_entropy = entropy

            if forward_only:
                policy_loss = torch.tensor(1.0, device=device)
            else:
                if self.config.use_kl_loss:
                    ref_log_prob = data["ref_log_prob"]
                    # compute kl loss
                    kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                    kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=self.config.loss_agg_mode)

                    policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                    metrics["actor/kl_loss"] = kl_loss.detach().item()
                    metrics["actor/kl_coef"] = self.config.kl_loss_coef

                # return loss and stats

            append_to_dict(metrics, stats)
            return policy_loss, [metrics, ret_entropy]

        diag_microbatches = 0

        def forward_step(batch_iter, model, return_schedule_plan: bool = False):
            """
            Args:
                batch_iter: the batch iterator
                model: the model
                return_schedule_plan: whether to return the schedule plan, for 1f1b overlap
            """
            nonlocal diag_microbatches
            # In the PP1 schedule, the preceding microbatch backward has returned here.
            if not forward_only and self.config.router_replay.mode == "R3" and mpu.get_pipeline_model_parallel_world_size() == 1:
                if diag_microbatches and diag_microbatches % 16 == 0:
                    log_r3_cuda_phase(f"after_microbatch_backward_{diag_microbatches}",
                                      self.actor_optimizer, self.actor_module, r3_enabled=True)
                diag_microbatches += 1
            if return_schedule_plan:
                assert self.tf_config.overlap_moe_expert_parallel_comm, (
                    "overlap_moe_expert_parallel_comm must be enabled to return the schedule plan"
                )
                # TODO: Fix this
                assert not calculate_entropy, "calculate_entropy must be disabled to return the schedule plan"
                from megatron.core.models.gpt.gpt_model import GPTModel

                assert isinstance(model, GPTModel), "model must be a GPTModel"
                assert self.use_fused_kernels, "use_fused_kernels must be enabled to return the schedule plan"
                # TODO: support VLM with MoE
                from verl.models.mcore.model_forward_1f1b_overlap import gptmodel_forward_1f1b_overlap

            eu_derpo_observer = getattr(self, "eu_derpo_observer", None)
            if (not forward_only and eu_derpo_observer is not None
                    and eu_derpo_observer.mode == "main"
                    and getattr(eu_derpo_observer, "utility_execution_mode", "legacy") == "group_bounded"):
                # In PP1 the previous MB has completed backward at this entry.
                # Close its group before installing the next MB's metadata.
                eu_derpo_observer.before_main_forward()
            batch = next(batch_iter)
            # Capture CPU row metadata AFTER split/reorder, BEFORE microbatch H2D.
            # Keep the tensor in the batch contract; do not read its CUDA copy in observer hooks.
            router_shift_sample_ids = (
                batch["router_shift_sample_ids"] if self.router_shift_observer is not None else None
            )
            eu_derpo_sample_ids = (
                batch["eu_derpo_sample_ids"] if eu_derpo_observer is not None else None
            )
            eu_derpo_response_mask = (
                batch["response_mask"] if eu_derpo_observer is not None else None
            )
            batch = batch.to(get_device_id())
            batch = batch.contiguous()

            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"].to(bool)
            position_ids = batch["position_ids"]

            unwrapped_model = unwrap_model(model)
            if hasattr(unwrapped_model, "vp_stage"):
                vp_rank = unwrapped_model.vp_stage
            else:
                vp_rank = 0

            multi_modal_inputs = {}
            if "multi_modal_inputs" in batch:
                from verl.utils.model import extract_multi_modal_inputs

                indices = batch.get("multi_modal_inputs_idx", None)
                multi_modal_inputs = extract_multi_modal_inputs(batch["multi_modal_inputs"], indices)
            responses = batch["responses"]
            response_length = responses.size(1)
            if self.router_shift_observer is not None:
                if self.router_shift_observer.mode == "old":
                    self.router_shift_observer.begin_old_microbatch()
                elif self.router_shift_observer.mode == "current":
                    self.router_shift_observer.begin_current_microbatch(
                        input_ids,
                        attention_mask,
                        router_shift_sample_ids,
                        response_length,
                    )
            eu_derpo_f_routes = None
            if eu_derpo_observer is not None:
                if eu_derpo_observer.mode == "prepass":
                    eu_derpo_observer.begin_prepass_microbatch()
                elif eu_derpo_observer.mode == "main":
                    eu_derpo_observer.begin_main_microbatch(
                        input_ids, attention_mask, eu_derpo_sample_ids, eu_derpo_response_mask, response_length
                    )
                elif eu_derpo_observer.mode == "aux":
                    eu_derpo_observer.begin_aux_microbatch(
                        input_ids, attention_mask, eu_derpo_sample_ids, eu_derpo_response_mask, response_length
                    )
            label = position_ids.clone()
            label[:, -response_length - 1 : -1] = responses
            label_mask = attention_mask.clone()
            label_mask[:, : -response_length - 1] = False
            label_mask[:, -1] = False

            if RouterReplayHelper.is_replay_backward_action(self.tf_config, vp_rank):
                router_instance_list = RouterReplayHelper.get_micro_batch_router_list(self.tf_config, vp_rank)
                for router in router_instance_list:
                    router.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)

            if RouterReplayHelper.is_replay_forward_action(self.tf_config, vp_rank):
                layers_topk_idx = batch["routed_experts"]
                replay_token_mask = None
                if self.config.router_replay.mode == "R3_OLD_ONLY":
                    replay_token_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
                    replay_token_mask[:, -response_length - 1 : -1] = batch["response_mask"].bool()
                set_router_replay_data(
                    layers_topk_idx,
                    attention_mask,
                    self.tf_config,
                    vp_rank,
                    replay_token_mask=replay_token_mask,
                    retain_for_backward=not (forward_only and self.config.router_replay.mode == "R3"),
                )

            from verl.models.mcore import get_mcore_forward_fn, get_mcore_forward_fused_fn

            nonlocal model_forward_seconds
            model_forward_started = time.perf_counter()
            if self.use_fused_kernels:
                forward_fn = get_mcore_forward_fused_fn(self.hf_config)
                if return_schedule_plan:
                    forward_fn = gptmodel_forward_1f1b_overlap
                # return dict of [logits, entropy]
                output = forward_fn(
                    model=model,
                    input_ids=input_ids,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    labels=label,
                    labels_mask=label_mask,
                    temperature=temperature,
                    multi_modal_inputs=multi_modal_inputs,
                )
            else:
                forward_fn = get_mcore_forward_fn(self.hf_config)

                def logits_processor(logits, label, label_mask):
                    assert logits.shape[:2] == label.shape[:2]
                    assert label.shape == label_mask.shape
                    logits.div_(temperature)
                    ret = {}
                    if calculate_entropy:
                        logits_bak = logits.clone()
                        # # disable the hint until the fused_kernel is optimized for triton>=3.3
                        # logger.warning_once(
                        #     "For memory-efficient computation, enable fused kernels via "
                        #     "`actor_rollout_ref.model.use_fused_kernels=True`. "
                        #     "The current `clone()` operation ensures correctness but increases memory usage."
                        # )
                        entropy = vocab_parallel_entropy(logits)
                        ret["entropy"] = entropy
                    else:
                        logits_bak = logits
                    log_probs = vocab_parallel_log_probs_from_logits(logits_bak, label)
                    log_probs = log_probs.masked_fill(~label_mask, 0.0)
                    ret["log_probs"] = log_probs
                    return ret

                logits_processor_args = {"label": label, "label_mask": label_mask}
                output = forward_fn(
                    model=model,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    multi_modal_inputs=multi_modal_inputs,
                    logits_processor=logits_processor,
                    logits_processor_args=logits_processor_args,
                    data_format="thd" if self.config.megatron.use_remove_padding else "bshd",
                    mtp_config=None if forward_only else self.mtp_config,
                )
            model_forward_seconds += time.perf_counter() - model_forward_started

            if self.router_shift_observer is not None:
                if self.router_shift_observer.mode == "old":
                    self.router_shift_observer.finish_old_microbatch(
                        input_ids,
                        attention_mask,
                        router_shift_sample_ids,
                        response_length,
                    )
                elif self.router_shift_observer.mode == "current":
                    self.router_shift_observer.finish_current_microbatch(
                        input_ids,
                        attention_mask,
                        batch["response_mask"],
                        response_length,
                    )
            if eu_derpo_observer is not None:
                if eu_derpo_observer.mode == "prepass":
                    eu_derpo_observer.finish_prepass_microbatch(
                        input_ids, attention_mask, eu_derpo_sample_ids, response_length
                    )
                elif eu_derpo_observer.mode == "main":
                    eu_derpo_f_routes = eu_derpo_observer.finish_main_microbatch(
                        input_ids, attention_mask, eu_derpo_sample_ids, response_length
                    )
                elif eu_derpo_observer.mode == "aux":
                    eu_derpo_observer.finish_aux_microbatch()

            if forward_only:
                meta_info = None
            else:
                clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                meta_info = {
                    "clip_ratio": self.config.clip_ratio,
                    "entropy_coeff": self.config.entropy_coeff,
                    "clip_ratio_c": clip_ratio_c,
                }

            if RouterReplayHelper.is_r2_record_action(self.tf_config, vp_rank):
                merge_router_topk_indices(
                    attention_mask, input_ids, self.mini_layer_topk_idx_list, self.tf_config, vp_rank
                )

            if RouterReplayHelper.is_replay_forward_action(self.tf_config, vp_rank):
                router_instance_list = RouterReplayHelper.get_micro_batch_router_list(self.tf_config, vp_rank)
                for router in router_instance_list:
                    router.set_router_replay_action(RouterReplayAction.REPLAY_BACKWARD)

            return output, partial(
                loss_func,
                data=batch,
                meta_info=meta_info,
                eu_derpo_sample_ids=eu_derpo_sample_ids,
                eu_derpo_f_routes=eu_derpo_f_routes,
            )

        # batch should be a list of batches inside micro-batches
        batch_generator = make_batch_generator(micro_batches, vpp_size=len(self.actor_module))

        # TODO: we may use the new schedule instead
        # for flash-attn: (seq_len, batch_size, hidden_size) = (mbs*seq_len, 1, hidden_size)
        if mpu.get_pipeline_model_parallel_world_size() > 1:
            losses_reduced = forward_backward_func(
                forward_step_func=forward_step,
                data_iterator=batch_generator,
                model=self.actor_module,
                num_microbatches=n_micro_batch,
                seq_length=total_seqlen,  # no use when input_shapes was set
                micro_batch_size=1,  # no use when input_shapes was set
                forward_only=forward_only,
            )
        else:
            losses_reduced = forward_backward_func(
                forward_step_func=forward_step,
                data_iterator=batch_generator,
                model=self.actor_module,
                num_microbatches=n_micro_batch,
                seq_length=total_seqlen,  # in use for pp = 1
                micro_batch_size=1,  # in use for pp = 1
                forward_only=forward_only,
            )
        if not forward_only:
            log_r3_cuda_phase("after_full_backward", self.actor_optimizer, self.actor_module,
                              r3_enabled=self.config.router_replay.mode == "R3")
        # loss_reduces contains the stats returned from loss_func

        if self.has_multi_modal_inputs:
            mini_batch.batch.pop("multi_modal_inputs")
            mini_batch.batch.pop("multi_modal_inputs_idx")
            mini_batch.non_tensor_batch.pop("multi_modal_inputs")

        losses_reduced = {"output": losses_reduced}
        losses_reduced["model_forward_seconds"] = model_forward_seconds
        if use_dynamic_bsz:
            losses_reduced["indices"] = indices
        if RouterReplayHelper.is_r2_record_action(self.tf_config):
            if self.tf_config.virtual_pipeline_model_parallel_size is not None:
                # config = self.actor_module[0].module.module.config
                vp_size = len(self.actor_module)
                microbatch_group_size_per_vp_stage = self.tf_config.microbatch_group_size_per_vp_stage
                bs = n_micro_batch
                losses_reduced["mini_layer_topk_idx_tensor"] = reorder_and_merge_vpp_layers(
                    self.mini_layer_topk_idx_list, bs, vp_size, microbatch_group_size_per_vp_stage
                )
            else:
                losses_reduced["mini_layer_topk_idx_tensor"] = torch.cat(self.mini_layer_topk_idx_list, dim=0)
            self.mini_layer_topk_idx_list = []
        if self.router_shift_observer is not None and self.router_shift_observer.mode == "current":
            losses_reduced["router_shift"] = self.router_shift_observer.finish_current_batch(
                need_gamma_by_sample=self.config.router_shift_weighting.enabled
            )

        # Collect and pass MTP metrics to losses_reduced
        if not forward_only and self.mtp_config and self.mtp_config.enable_train:
            metrics = get_megatron_mtp_loss(n_micro_batch)
            losses_reduced["mtp_losses"] = [metrics]

        return losses_reduced

    @GPUMemoryLogger(role="megatron actor", logger=logger)
    @clear_eu_derpo_on_error
    @clear_router_shift_on_error
    def update_policy(self, dataloader: Iterable[DataProto], enable_mtp: bool = False) -> dict:
        """Update the policy with an iterator of DataProto

        Args:
            dataloader (Iterable[DataProto]): an iterator over the DataProto that returns by ``make_minibatch_iterator``
                The keys of each data batch is described in the make_minibatch_iterator.

            enable_mtp (bool, optional): whether to enable MTP communication

        Returns:
            Dict: a dictionary containing the statistics. Note that the statistics are only valid in the last pp stage
            and users have to combine the output in each dp rank manually.

        """
        from verl.trainer.ppo.dppo import DPPOStats
        dppo_mode = self.config.policy_loss.loss_mode in {"dppo_tv", "dppo_kl"}
        self._dppo_stats = DPPOStats() if dppo_mode else None
        metrics = {}
        router_shift_totals = {"gamma_sum": 0.0, "clip_sum": 0.0, "token_count": 0}
        rs_weight_sum = 0.0
        rs_token_count = 0
        eu_yielded_minibatches = 0
        eu_optimizer_steps = 0
        eu_optimizer_minibatch_sizes = []
        eu_expanded_batch_size = None
        for data in dataloader:
            if self.eu_derpo_observer is not None:
                eu_yielded_minibatches += 1
                eu_optimizer_minibatch_sizes.append(len(data))
                eu_expanded_batch_size = int(data.meta_info["eu_derpo_expanded_batch_size"])
            step_started = time.perf_counter()
            if self.mctr_controller is not None:
                self._eu_derpo_delta_current = self.mctr_controller.delta_current
            if self.config.router_replay.mode in ["R2", "R3"]:
                RouterReplay.set_global_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
            self.actor_optimizer.zero_grad()
            # use use_contiguous_buffers_in_local_ddp and no overlap_dp_param_comm
            for chunk in self.actor_module:
                # if use distributed optimizer, zero grad buffer will be handled by optimizer
                chunk.zero_grad_buffer()

            calculate_entropy = self.config.entropy_coeff != 0
            if data.meta_info.get("micro_batch_size", None) is not None:
                micro_batch_size = data.meta_info["micro_batch_size"]
            else:
                micro_batch_size = self.config.ppo_micro_batch_size_per_gpu
            max_token_len = None
            if self.config.use_dynamic_bsz:
                max_token_len = self.config.ppo_max_token_len_per_gpu * self.config.megatron.context_parallel_size
            eu_state = None
            group_teacher = None
            original_finalize = self.tf_config.finalize_model_grads_func
            if self.eu_derpo_observer is not None:
                required = {
                    "rollout_log_probs",
                    "advantages",
                    "response_mask",
                    "eu_derpo_sample_ids",
                    "eu_derpo_prompt_group",
                }
                missing = required.difference(data.batch.keys())
                if missing:
                    raise RuntimeError(f"EU-DERPO missing required DataProto fields: {sorted(missing)}")
                sample_ids = data.batch["eu_derpo_sample_ids"].cpu()
                self.eu_derpo_observer.start_main_batch(
                    sample_ids,
                    data.batch["eu_derpo_prompt_group"].cpu(),
                    data.batch["attention_mask"].cpu(),
                    data.batch["response_mask"].cpu(),
                    data.batch["responses"].shape[1],
                    self._eu_derpo_optimizer_generation,
                    optimizer=self.actor_optimizer,
                )
                if self.config.eu_derpo.utility_execution_mode == "group_bounded":
                    group_teacher = _GroupBoundedTeacher(
                        self.eu_derpo_observer, data.batch, self.config.eu_derpo.routing_utility,
                        self._eu_derpo_delta_current,
                        self.config.eu_derpo.expert_cluster_dppo.diagnostics_only,
                        self.config.eu_derpo.behavior_expert_is.behavior_source,
                        self.config.eu_derpo.expert_cluster_dppo.importance_cap,
                    )
                    self.eu_derpo_observer.group_teacher = group_teacher
                self.tf_config.finalize_model_grads_func = self.eu_derpo_observer.wrap_native_finalize(
                    original_finalize
                )
                eu_state = sample_ids
            if self.config.router_shift_weighting.enabled:
                self.router_shift_observer.start_current_batch()
                with torch.no_grad():
                    router_shift_prepass = self.forward_backward_batch(
                        data,
                        forward_only=True,
                        calculate_entropy=False,
                        use_dynamic_bsz=self.config.use_dynamic_bsz,
                        micro_batch_size=micro_batch_size,
                        max_token_len=max_token_len,
                        mini_batch_size=self.config.ppo_mini_batch_size,
                    )
                partial = router_shift_prepass["router_shift"]
                try:
                    data.batch["router_shift_gamma"] = torch.stack(
                        [
                            partial["gamma_by_sample"][sample_id]
                            for sample_id in data.batch["router_shift_sample_ids"].tolist()
                        ]
                    )
                except KeyError as exc:
                    raise RuntimeError(
                        f"missing current router-shift gamma for sample id {exc.args[0]}"
                    ) from exc
                response_mask = data.batch["response_mask"].bool()
                valid_weight = data.batch["router_shift_gamma"].clamp_min(
                    self.config.router_shift_weighting.gamma_min
                )[response_mask]
                rs_weight_sum += valid_weight.sum().item()
                rs_token_count += valid_weight.numel()
                if self.config.router_shift_diagnostics.enabled:
                    for key in router_shift_totals:
                        router_shift_totals[key] += partial[key]
            elif self.router_shift_observer is not None:
                self.router_shift_observer.start_current_batch()
            try:
                metric_micro_batch = self.forward_backward_batch(
                    data,
                    calculate_entropy=calculate_entropy,
                    use_dynamic_bsz=self.config.use_dynamic_bsz,
                    micro_batch_size=micro_batch_size,
                    max_token_len=max_token_len,
                    mini_batch_size=self.config.ppo_mini_batch_size,
                )
                if self.eu_derpo_observer is not None:
                    log_eu_derpo_memory("post_backward_before_statistics", self.actor_optimizer,
                                        megatron_model_cpu_data_bytes(self.actor_module))
                    main_finished = time.perf_counter()
                    utility_sum, utility_sum_sq, utility_count, eu_metrics = self.eu_derpo_observer.finish_main_batch()
                    aggregation_started = time.perf_counter()
                    sample_ids = eu_state
                    dppo = self.config.eu_derpo.expert_cluster_dppo
                    global_token_mean = self.config.eu_derpo.version == "1.8.3"
                    coefficient_totals = group_teacher.coefficient_totals if group_teacher else eu_derpo_v183.coefficient_accumulator()
                    teacher_totals = group_teacher.teacher_totals if group_teacher else {}
                    if group_teacher is not None:
                        stats_eu, objective, normalized, skipped, active_total = group_teacher.finish()
                    elif global_token_mean:
                        stats_eu, objective = eu_derpo_v183.post_backward_statistics(
                            self.eu_derpo_observer.consume_post_backward_rows(sample_ids),
                            data.batch["rollout_log_probs"], data.batch["advantages"], data.batch["response_mask"],
                            self.eu_derpo_observer.num_experts, self._eu_derpo_delta_current,
                            dppo.diagnostics_only, self.config.eu_derpo.behavior_expert_is.behavior_source,
                            dppo.importance_cap, coefficient_totals,
                        )
                    else:
                        routes = self.eu_derpo_observer.routes_for(sample_ids)
                        current_log_probs = self.eu_derpo_observer.current_logprobs_for(sample_ids)
                        stats_eu = (eu_derpo_v18.cluster_statistics if self.config.eu_derpo.version in {"1.8", "1.8.2", "1.8.3"} else cluster_statistics)(
                            current_log_probs,
                            data.batch["rollout_log_probs"].cpu(),
                            data.batch["advantages"].cpu(),
                            data.batch["response_mask"].cpu(),
                            routes,
                            self.eu_derpo_observer.num_experts,
                            self._eu_derpo_delta_current if self.mctr_controller is not None else dppo.delta_e,
                            dppo.diagnostics_only,
                            aligned_old_logp=(
                                data.batch["old_log_probs"].cpu()
                                if self.config.eu_derpo.version in {"1.3", "1.4", "1.6"}
                                else None
                            ),
                            optimization_anchor=self.config.eu_derpo.behavior_expert_is.behavior_source,
                        )
                    if self.config.eu_derpo.version in {"1.3", "1.4", "1.6"}:
                        if self._eu_derpo_rollout_routes is None or self._eu_derpo_rollout_route_mask is None:
                            raise RuntimeError("EU-DERPO V1.3 current-route diagnostic payload is missing")
                        eu_metrics["route_match_rollout_current"] = route_match_fraction(
                            self._eu_derpo_rollout_routes,
                            routes,
                            self._eu_derpo_rollout_route_mask,
                        )
                    if group_teacher is None:
                        active_total = stats_eu.active.sum((1, 2)).float()
                    mctr_observation = None
                    if self.mctr_controller is not None:
                        mctr_observation = _global_mctr_outward_p95(
                            stats_eu.divergence[stats_eu.directional_outward]
                        )
                    if self.config.eu_derpo.version == "1.8.2":
                        _, objective = eu_derpo_v182.edppo_token_coefficients(stats_eu, routes, data.batch["response_mask"].cpu())
                    elif not global_token_mean:
                        _, objective = (eu_derpo_v18.edppo_token_coefficients if self.config.eu_derpo.version == "1.8" else edppo_token_coefficients)(
                            stats_eu, routes, data.batch["response_mask"].cpu(), active_total
                        )
                    aggregation_seconds = time.perf_counter() - aggregation_started
                    if group_teacher is not None:
                        aggregation_seconds += group_teacher.post_backward_seconds
                    if "alpha_min" in eu_metrics:
                        alpha_min = torch.tensor(eu_metrics["alpha_min"], device=get_device_id())
                        if mpu.get_pipeline_model_parallel_world_size() > 1:
                            torch.distributed.all_reduce(
                                alpha_min,
                                op=torch.distributed.ReduceOp.MIN,
                                group=mpu.get_pipeline_model_parallel_group(),
                            )
                        eu_metrics["alpha_min"] = alpha_min.item()
                    utility_cfg = self.config.eu_derpo.routing_utility
                    if group_teacher is None:
                        normalized, skipped = normalize_group_utility(
                            utility_sum,
                            utility_count,
                            data.batch["eu_derpo_prompt_group"].cpu(),
                            utility_cfg.eps_u,
                            utility_cfg.min_group_size,
                            utility_cfg.min_std,
                            diagnostics=teacher_totals if global_token_mean else None, keep_mask=stats_eu.mask,
                        )
                    statistics_seconds = time.perf_counter() - aggregation_started
                    log_eu_derpo_memory("post_statistics_before_step_e", self.actor_optimizer,
                                        megatron_model_cpu_data_bytes(self.actor_module))
                    auxiliary_started = time.perf_counter()
                    finish_utility = (
                        self.eu_derpo_observer.finish_streaming_utility
                        if self.config.eu_derpo.utility_execution_mode == "streaming_diagnostic"
                        else self.eu_derpo_observer.run_router_only_step_e
                    )
                    auxiliary_metrics = finish_utility(
                        sample_ids,
                        stats_eu,
                        normalized,
                        active_total,
                        utility_cfg.lambda_u,
                        self._eu_derpo_optimizer_generation,
                    )
                    statistics_seconds += auxiliary_metrics.get("group_teacher_seconds", 0.0)
                    if global_token_mean:
                        auxiliary_metrics.update(self.eu_derpo_observer.hidden_store_metrics(
                            eu_metrics, auxiliary_metrics, statistics_seconds
                        ))
                    log_eu_derpo_memory("after_step_e", self.actor_optimizer)
                    auxiliary_objective = torch.tensor(
                        auxiliary_metrics["utility_objective"], dtype=torch.float32, device=get_device_id()
                    )
                    if mpu.get_tensor_model_parallel_world_size() > 1:
                        torch.distributed.all_reduce(
                            auxiliary_objective, group=mpu.get_tensor_model_parallel_group()
                        )
                    if mpu.get_pipeline_model_parallel_world_size() > 1:
                        torch.distributed.all_reduce(
                            auxiliary_objective, group=mpu.get_pipeline_model_parallel_group()
                        )
                    auxiliary_metrics["utility_objective"] = auxiliary_objective.item()
                    if global_token_mean:
                        # Statistics are already TP-complete. Gather only scalars from distinct dense-DP replicas.
                        keys = sorted(teacher_totals)
                        packed = torch.cat([coefficient_totals, torch.tensor(
                            [teacher_totals[k] for k in keys], dtype=torch.float64)]).to(get_device_id())
                        peers = [torch.empty_like(packed) for _ in range(mpu.get_data_parallel_world_size())]
                        torch.distributed.all_gather(peers, packed, group=mpu.get_data_parallel_group())
                        rows = torch.stack(peers).cpu()
                        calibration = eu_derpo_v183.coefficient_metrics(rows[:, :8])
                        teacher = teacher_diagnostic_metrics(dict(zip(keys, rows[:, 8:].sum(0).tolist())))
                        metrics.update({f"actor/v183/{k}": [v] for k, v in calibration.items()})
                        metrics.update({f"actor/teacher/{k}": [v] for k, v in teacher.items()})
                    objective_device = objective.to(get_device_id())
                    if mpu.get_data_parallel_world_size() > 1:
                        torch.distributed.all_reduce(objective_device, group=mpu.get_data_parallel_group())
                        if not global_token_mean:
                            objective_device /= mpu.get_data_parallel_world_size()
                        torch.distributed.all_reduce(auxiliary_objective, group=mpu.get_data_parallel_group())
                        auxiliary_objective /= mpu.get_data_parallel_world_size()
                    if global_token_mean:
                        tokens = data.meta_info["v183_global_tokens"]
                        responses = data.meta_info["v183_global_responses"]
                        objective_device /= tokens
                        metrics["actor/v183/global_valid_response_tokens"] = [tokens]
                        metrics["actor/v183/global_accepted_responses"] = [responses]
                        metrics["actor/v183/mean_response_tokens"] = [tokens / responses]
                    objective_log = objective_device.item()
                    auxiliary_metrics["utility_objective"] = auxiliary_objective.item()
                    metrics["actor/eu_derpo/objective_edppo"] = [objective_log]
                    metrics["actor/eu_derpo/objective_utility"] = [auxiliary_metrics["utility_objective"]]
                    metrics["actor/eu_derpo/objective_utility_weighted"] = [
                        utility_cfg.lambda_u * auxiliary_metrics["utility_objective"]
                    ]
                    metrics["actor/eu_derpo/objective_total"] = [
                        objective_log + utility_cfg.lambda_u * auxiliary_metrics["utility_objective"]
                    ]
                    _append_eu_derpo_scalar_metrics(metrics, eu_metrics | auxiliary_metrics)
                    if utility_cfg.diagnostics:
                        active = stats_eu.active
                        cluster_utility = utility_sum / utility_count.masked_fill(utility_count == 0, 1)
                        for prefix, values in (
                            ("rho_e", stats_eu.rho[active]),
                            ("d_e", stats_eu.divergence[active]),
                            ("U", cluster_utility[utility_count > 0]),
                            ("u_hat", normalized[utility_count > 0]),
                            ("cluster_size", utility_count[utility_count > 0]),
                        ):
                            # V1.8 reports raw arithmetic shift in log space below; rho is saturated.
                            if self.config.eu_derpo.version in {"1.8", "1.8.2", "1.8.3"} and prefix == "rho_e":
                                continue
                            values = _gather_diagnostic_values(values)
                            for key, value in distribution_stats(values, tuple(dppo.log_quantiles)).items():
                                metrics[f"actor/eu_derpo/{prefix}_{key}"] = [value]
                        if self.config.eu_derpo.version == "1.3":
                            for prefix, values in (
                                ("rho_e_upd", stats_eu.rho[active]),
                                ("rho_e_raw", stats_eu.rho_raw[active]),
                                ("d_eng", stats_eu.divergence_engine[active]),
                                ("d_upd", stats_eu.divergence[active]),
                                ("d_raw", stats_eu.divergence_raw[active]),
                                ("delta_eng", stats_eu.delta_engine[active]),
                                ("abs_delta_eng", stats_eu.delta_engine[active].abs()),
                                ("delta_upd", stats_eu.delta_update[active]),
                                ("abs_delta_upd", stats_eu.delta_update[active].abs()),
                                ("delta_tot", stats_eu.delta_total[active]),
                            ):
                                values = _gather_diagnostic_values(values)
                                for key, value in distribution_stats(values, (0.5, 0.9, 0.95, 0.99)).items():
                                    metrics[f"actor/eu_derpo/{prefix}_{key}"] = [value]
                        elif self.config.eu_derpo.version in {"1.4", "1.6"}:
                            for prefix, values in (
                                ("rho_e_beh", stats_eu.rho[active]),
                                ("rho_e_align", stats_eu.rho_align[active]),
                                ("d_beh", stats_eu.divergence[active]),
                                ("d_align", stats_eu.divergence_align[active]),
                                ("d_eng", stats_eu.divergence_engine[active]),
                                ("delta_beh", stats_eu.delta_total[active]),
                                ("delta_align", stats_eu.delta_update[active]),
                                ("delta_eng", stats_eu.delta_engine[active]),
                            ):
                                values = _gather_diagnostic_values(values)
                                for key, value in distribution_stats(values, (0.5, 0.9, 0.95, 0.99)).items():
                                    metrics[f"actor/eu_derpo/{prefix}_{key}"] = [value]
                        elif self.config.eu_derpo.version in {"1.7", "1.8", "1.8.2", "1.8.3"}:
                            ratio_diagnostic = (
                                ("log_arithmetic_ratio", stats_eu.log_arithmetic_ratio[active])
                                if self.config.eu_derpo.version in {"1.8", "1.8.2", "1.8.3"}
                                else ("rho_e_beh", stats_eu.rho[active])
                            )
                            for prefix, values in (
                                ratio_diagnostic,
                                ("d_beh", stats_eu.divergence[active]),
                            ):
                                values = _gather_diagnostic_values(values)
                                for key, value in distribution_stats(values, (0.5, 0.9, 0.95, 0.99)).items():
                                    metrics[f"actor/eu_derpo/{prefix}_{key}"] = [value]
                        outward = active & ~stats_eu.mask
                        positive = active & (stats_eu.advantage[:, None, None] > 0)
                        negative = active & (stats_eu.advantage[:, None, None] < 0)
                        valid_uhat = (utility_count > 0) & ~skipped
                        counts = torch.stack(
                            [outward.sum(), active.sum(), (outward & positive).sum(), positive.sum(),
                             (outward & negative).sum(), negative.sum(), skipped[utility_count > 0].sum(),
                             (utility_count > 0).sum(), (normalized[valid_uhat] > 0).sum(),
                             (normalized[valid_uhat] < 0).sum(), valid_uhat.sum()]
                        ).double().to(get_device_id())
                        edge_moments = torch.stack(
                            [utility_sum.sum(), utility_sum_sq.sum(), utility_count.sum()]
                        ).double().to(get_device_id())
                        if mpu.get_pipeline_model_parallel_world_size() > 1:
                            torch.distributed.all_reduce(counts, group=mpu.get_pipeline_model_parallel_group())
                            torch.distributed.all_reduce(edge_moments, group=mpu.get_pipeline_model_parallel_group())
                        if mpu.get_data_parallel_world_size() > 1:
                            torch.distributed.all_reduce(counts, group=mpu.get_data_parallel_group())
                            torch.distributed.all_reduce(edge_moments, group=mpu.get_data_parallel_group())
                        global_edge_mean = edge_moments[0] / edge_moments[2]
                        global_edge_variance = (edge_moments[1] / edge_moments[2] - global_edge_mean.square()).clamp_min(0)
                        metrics["actor/eu_derpo/mask_fraction"] = [(counts[0] / counts[1]).item()]
                        metrics["actor/eu_derpo/positive_outward_mask_fraction"] = [(counts[2] / counts[3].clamp_min(1)).item()]
                        metrics["actor/eu_derpo/negative_outward_mask_fraction"] = [(counts[4] / counts[5].clamp_min(1)).item()]
                        metrics["actor/eu_derpo/u_mean"] = [global_edge_mean.item()]
                        metrics["actor/eu_derpo/u_std"] = [global_edge_variance.sqrt().item()]
                        metrics["actor/eu_derpo/u_finite_fraction"] = [1.0]
                        metrics["actor/eu_derpo/var_u_edges"] = [global_edge_variance.item()]
                        metrics["actor/eu_derpo/var_U_clusters"] = [metrics["actor/eu_derpo/U_std"][0] ** 2]
                        metrics["actor/eu_derpo/u_hat_positive_fraction"] = [(counts[8] / counts[10].clamp_min(1)).item()]
                        metrics["actor/eu_derpo/u_hat_negative_fraction"] = [(counts[9] / counts[10].clamp_min(1)).item()]
                        metrics["actor/eu_derpo/skipped_group_fraction"] = [(counts[6] / counts[7]).item()]
                        local_layer_moments = torch.zeros(
                            len(self.eu_derpo_observer.routers) * mpu.get_pipeline_model_parallel_world_size(),
                            3,
                            dtype=torch.float64,
                            device=get_device_id(),
                        )
                        offset = mpu.get_pipeline_model_parallel_rank() * len(self.eu_derpo_observer.routers)
                        for layer in range(len(self.eu_derpo_observer.routers)):
                            values = cluster_utility[:, layer][utility_count[:, layer] > 0].double().to(get_device_id())
                            local_layer_moments[offset + layer] = torch.stack(
                                (
                                    values.sum(),
                                    values.square().sum(),
                                    torch.as_tensor(values.numel(), dtype=torch.float64, device=values.device),
                                )
                            )
                        if mpu.get_pipeline_model_parallel_world_size() > 1:
                            torch.distributed.all_reduce(
                                local_layer_moments, group=mpu.get_pipeline_model_parallel_group()
                            )
                        if mpu.get_data_parallel_world_size() > 1:
                            torch.distributed.all_reduce(local_layer_moments, group=mpu.get_data_parallel_group())
                        for layer, (value_sum, square_sum, count) in enumerate(local_layer_moments.tolist()):
                            variance = square_sum / count - (value_sum / count) ** 2 if count else 0.0
                            metrics[f"actor/eu_derpo/U_layer_{layer}_variance"] = [max(0.0, variance)]
                        metrics["actor/eu_derpo/timing_utility_aggregation_s"] = [aggregation_seconds]
                        main_total_seconds = main_finished - step_started
                        main_excluding_group_utility = max(
                            0.0, main_total_seconds - auxiliary_metrics.get("group_close_seconds", 0.0),
                        )
                        if group_teacher is not None:
                            metrics["actor/eu_derpo/timing_main_forward_backward_excluding_group_utility_s"] = [
                                main_excluding_group_utility
                            ]
                        main_forward_seconds = metric_micro_batch["model_forward_seconds"]
                        metrics["actor/eu_derpo/timing_main_forward_s"] = [main_forward_seconds]
                        metrics["actor/eu_derpo/timing_main_backward_and_pipeline_s"] = [
                            max(0.0, main_excluding_group_utility - main_forward_seconds)
                        ]
                        metrics["actor/eu_derpo/timing_main_forward_backward_s"] = [main_total_seconds]
                        metrics["actor/eu_derpo/timing_aux_forward_s"] = [0.0]
                        metrics["actor/eu_derpo/timing_aux_router_s"] = [time.perf_counter() - auxiliary_started]
                        memory = torch.tensor(
                            [get_torch_device().max_memory_allocated(), get_torch_device().max_memory_reserved()],
                            dtype=torch.float64,
                            device=get_device_id(),
                        )
                        if mpu.get_data_parallel_world_size() > 1:
                            torch.distributed.all_reduce(
                                memory, op=torch.distributed.ReduceOp.MAX, group=mpu.get_data_parallel_group()
                            )
                        metrics["actor/eu_derpo/max_memory_allocated_bytes"] = [memory[0].item()]
                        metrics["actor/eu_derpo/max_memory_reserved_bytes"] = [memory[1].item()]
            finally:
                self.tf_config.finalize_model_grads_func = original_finalize
                if group_teacher is not None:
                    self.eu_derpo_observer.group_teacher = None
                    group_teacher = None
            if self.router_shift_observer is not None and not self.config.router_shift_weighting.enabled:
                partial = metric_micro_batch.pop("router_shift")
                for key in router_shift_totals:
                    router_shift_totals[key] += partial[key]

            mtp_losses = metric_micro_batch.get("mtp_losses", None)
            if mtp_losses is not None:
                # mtp_losses is now in format: [{"mtp_losses/mtp_1_loss": [value1], "mtp_losses/mtp_2_loss": [value2]}]
                for mtp_metrics_dict in mtp_losses:
                    append_to_dict(metrics, mtp_metrics_dict)

            metric_micro_batch = metric_micro_batch["output"]
            for metric in metric_micro_batch:
                # Note that o[0] is metrics, o[1] is entropy, o[2] is response_mask
                append_to_dict(metrics, metric[0])  # append the metric from this micro-batch to global metrics.

            if self.eu_derpo_observer is not None:
                self.eu_derpo_observer.validate_before_optimizer_step(
                    self._eu_derpo_optimizer_generation
                )
                if global_token_mean and (
                    self.eu_derpo_observer.cache_backend == "ram_nfs_hybrid"
                    or self.config.eu_derpo.utility_execution_mode in {"streaming_diagnostic", "group_bounded"}
                ):
                    # All CPU consumers have finished. Only scalars, including the P95
                    # observation, are needed across optimizer.step and its HDO allocations.
                    del stats_eu, active_total, utility_sum, utility_sum_sq, utility_count, normalized, skipped
                    if utility_cfg.diagnostics:
                        del active, cluster_utility, outward, positive, negative, valid_uhat, ratio_diagnostic
                    self.eu_derpo_observer.reclaim_step_e_payloads()
                log_eu_derpo_memory("before_optimizer_step", self.actor_optimizer)
            log_r3_cuda_phase("before_optimizer_step", self.actor_optimizer, self.actor_module,
                              r3_enabled=self.config.router_replay.mode == "R3")
            optimizer_call_started = time.perf_counter()
            try:
                update_successful, grad_norm, num_zeros_in_grad = self.actor_optimizer.step()
            except Exception:
                log_r3_cuda_phase("optimizer_step_exception", self.actor_optimizer, self.actor_module,
                                  r3_enabled=self.config.router_replay.mode == "R3")
                raise
            log_r3_cuda_phase("after_optimizer_step", self.actor_optimizer, self.actor_module,
                              r3_enabled=self.config.router_replay.mode == "R3")
            if self.eu_derpo_observer is not None:
                optimizer_call_seconds = time.perf_counter() - optimizer_call_started
                metrics["actor/eu_derpo/timing_optimizer_call_s"] = [optimizer_call_seconds]
                if global_token_mean and (
                    self.eu_derpo_observer.cache_backend == "ram_nfs_hybrid"
                    or self.config.eu_derpo.utility_execution_mode == "group_bounded"
                ):
                    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                    print(f"EU-DERPO optimizer call rank={rank} generation={self._eu_derpo_optimizer_generation} "
                          f"seconds={optimizer_call_seconds} scope=host_call_wall", flush=True)
                log_eu_derpo_memory("after_optimizer_step", self.actor_optimizer)
                eu_optimizer_steps += 1
                self._eu_derpo_optimizer_generation += 1
                cleanup_metrics = self.eu_derpo_observer.finish_optimizer_step(
                    self._eu_derpo_optimizer_generation
                )
                for key, value in cleanup_metrics.items():
                    metrics[f"actor/eu_derpo/{key}"] = [value]
                if self.mctr_controller is not None and update_successful:
                    q_raw, outward_count = mctr_observation
                    for key, value in self.mctr_controller.update(q_raw, outward_count).items():
                        metrics[f"actor/eu_derpo/{key}"] = [value]
                    self._eu_derpo_delta_current = None
            data = {"actor/grad_norm": grad_norm}
            append_to_dict(metrics, data)

            if update_successful:
                # allgather already execute in optimizer.step in new megatron
                pass
            else:
                raise NotImplementedError

            if self.config.router_replay.mode in ["R2", "R3"]:
                RouterReplay.clear_global_router_replay_action()
                RouterReplay.clear_global_indices()

        self.actor_optimizer.zero_grad()
        if eu_expanded_batch_size is not None:
            if eu_yielded_minibatches != 1 or eu_optimizer_steps != eu_yielded_minibatches:
                raise RuntimeError(
                    "EU-DERPO optimizer-step audit failed: "
                    f"yielded={eu_yielded_minibatches}, optimizer_steps={eu_optimizer_steps}"
                )
            metrics["actor/eu_derpo/rollout_expanded_batch_size"] = [eu_expanded_batch_size]
            metrics["actor/eu_derpo/yielded_optimizer_minibatches"] = [eu_yielded_minibatches]
            metrics["actor/eu_derpo/optimizer_minibatch_size"] = [eu_optimizer_minibatch_sizes[0]]
            metrics["actor/eu_derpo/optimizer_step_count"] = [eu_optimizer_steps]
        if self.router_shift_observer is not None:
            self.router_shift_observer.clear_old_cache()
        if self.config.router_shift_diagnostics.enabled:
            count = router_shift_totals["token_count"]
            metrics["diag/router_shift/ratio_mean"] = [router_shift_totals["gamma_sum"] / count]
            metrics["diag/router_shift/clipfrac_gamma_0_8"] = [router_shift_totals["clip_sum"] / count]
        if self.config.router_shift_weighting.enabled:
            if rs_token_count == 0:
                raise RuntimeError("router-shift weighting requires at least one valid response token")
            metrics["actor/rs/weight_mean"] = [rs_weight_sum / rs_token_count]
        get_torch_device().empty_cache()
        if dppo_mode:
            kind = "tv" if self.config.policy_loss.loss_mode == "dppo_tv" else "kl"
            delta = getattr(self.config.policy_loss, "dppo_delta_" + kind)
            group = mpu.get_data_parallel_group() if mpu.get_data_parallel_world_size() > 1 else None
            for key, value in self._dppo_stats.metrics(delta, kind, group).items():
                metrics[key] = [value]
            self._dppo_stats = None
        return metrics
