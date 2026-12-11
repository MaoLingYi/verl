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

from dataclasses import dataclass, field
from typing import Any, Optional

from omegaconf import MISSING

from verl.base_config import BaseConfig
from verl.trainer.config import CheckpointConfig, RolloutCorrectionConfig
from verl.utils.profiler.config import ProfilerConfig
from verl.utils.qat import QATConfig

from .engine import FSDPEngineConfig, McoreEngineConfig, TorchtitanEngineConfig, VeOmniEngineConfig
from .model import HFModelConfig
from .optimizer import OptimizerConfig

__all__ = [
    "PolicyLossConfig",
    "BehaviorExpertISConfig",
    "ExpertClusterDPPOConfig",
    "RoutingUtilityConfig",
    "MCTRConfig",
    "EUDERPOConfig",
    "RouterShiftDiagnosticsConfig",
    "RouterShiftWeightingConfig",
    "RouterReplayConfig",
    "ActorConfig",
    "FSDPActorConfig",
    "McoreActorConfig",
    "VeOmniActorConfig",
    "QATConfig",
    "TorchTitanActorConfig",
]


@dataclass
class BehaviorExpertISConfig(BaseConfig):
    enabled: bool = False
    behavior_source: str = "rollout"
    require_rollout_logprob: bool = True


@dataclass
class ExpertClusterDPPOConfig(BaseConfig):
    enabled: bool = False
    divergence_type: str = "binary_tv"
    delta_e: Optional[float] = None
    diagnostics_only: bool = False
    importance_cap: float = 5.0
    log_quantiles: tuple[float, ...] = (0.5, 0.75, 0.9, 0.95, 0.99)


@dataclass
class RoutingUtilityConfig(BaseConfig):
    enabled: bool = False
    lambda_u: Optional[float] = None
    eps_u: float = 1.0e-6
    min_group_size: int = 2
    min_std: float = 1.0e-6
    diagnostics: bool = False


@dataclass
class MCTRConfig(BaseConfig):
    enabled: bool = False
    beta: Optional[float] = None
    delta_min: Optional[float] = None
    delta_max: Optional[float] = None
    mode: str = "adaptive"


@dataclass
class EUDERPOConfig(BaseConfig):
    enabled: bool = False
    version: str = "1.2.1"
    partial_rollout_old_alignment: bool = False
    current_route_mode: str = "natural"
    skip_post_checkpoint_optimizer_offload: bool = False
    preserve_hdo_optimizer_residency_between_steps: bool = False
    release_actor_cuda_cache_before_rollout_wakeup: bool = False
    offload_optimizer_copy_params_for_rollout: bool = False
    route_attribution: bool = False
    utility_execution_mode: str = "legacy"
    utility_async_prefetch: bool = False
    step_e_implementation: str = "actual_f_router_only"
    hidden_source: str = "actual_f"
    support_source: str = "actual_f"
    cache_backend: str = "cpu_pageable"
    cache_ram_node_bytes: int = 0
    cache_io_batch_mib: int = 4
    cache_ram_soft_fraction: Optional[float] = None
    cache_pressure_evict_mib: int = 64
    cache_root: Optional[str] = None
    cache_attempt_id: Optional[str] = None
    staging_mib: int = 64
    natural_topk_step_e: bool = False
    full_aux_forward: bool = False
    behavior_expert_is: BehaviorExpertISConfig = field(default_factory=BehaviorExpertISConfig)
    expert_cluster_dppo: ExpertClusterDPPOConfig = field(default_factory=ExpertClusterDPPOConfig)
    routing_utility: RoutingUtilityConfig = field(default_factory=RoutingUtilityConfig)
    mctr: MCTRConfig = field(default_factory=MCTRConfig)

    def __post_init__(self):
        if not self.enabled:
            return
        if self.utility_execution_mode not in {"legacy", "streaming_diagnostic", "group_bounded"}:
            raise ValueError("Unknown EU-DERPO utility_execution_mode")
        grouped = self.utility_execution_mode == "group_bounded"
        if self.utility_async_prefetch and not grouped:
            raise ValueError("Asynchronous Utility prefetch requires group_bounded")
        if grouped and (
            self.version != "1.8.3" or not (self.routing_utility.lambda_u is not None and self.routing_utility.lambda_u > 0)
            or self.cache_backend != "cpu_pageable" or self.cache_root or self.cache_attempt_id
            or type(self.cache_ram_node_bytes) is not int or not 0 < self.cache_ram_node_bytes <= 192 * 1024**3
        ):
            raise ValueError("group_bounded requires V1.8.3, positive lambda_u and bounded pageable RAM")
        if self.utility_execution_mode == "streaming_diagnostic" and (
            self.version != "1.8.3" or self.routing_utility.lambda_u != 0.0
        ):
            raise ValueError("Streaming Utility requires V1.8.3 and lambda_u=0")
        if self.version not in {"1.2.1", "1.3", "1.4", "1.6", "1.7", "1.8", "1.8.2", "1.8.3"}:
            raise ValueError("EU-DERPO production implementation requires version 1.2.1, 1.3, 1.4, 1.6, or 1.7")
        if self.current_route_mode != "natural":
            raise ValueError("EU-DERPO current route mode must remain natural")
        if self.partial_rollout_old_alignment != (self.version in {"1.3", "1.4", "1.6"}):
            raise ValueError("EU-DERPO V1.3/V1.4/V1.6 require rollout-to-old partial alignment")
        step_e_contract = (
            self.step_e_implementation,
            self.hidden_source,
            self.support_source,
            self.staging_mib,
            self.natural_topk_step_e,
            self.full_aux_forward,
        )
        if step_e_contract != (
            "actual_f_router_only", "actual_f", "actual_f", 64, False, False
        ):
            raise ValueError("EU-DERPO V1.2.1 Step E contract is frozen to actual-F Router-only replay")
        if self.cache_backend != "cpu_pageable" and not (
            self.version == "1.8.3" and self.cache_backend in {"nfs_direct", "ram_nfs_hybrid"}
            and (self.utility_execution_mode == "streaming_diagnostic" or (self.cache_root and self.cache_attempt_id))
        ):
            raise ValueError("File-backed cache requires V1.8.3, cache_root and a unique cache_attempt_id")
        if self.cache_backend == "ram_nfs_hybrid" and (
            type(self.cache_ram_node_bytes) is not int or self.cache_ram_node_bytes < 0
        ):
            raise ValueError("cache_ram_node_bytes must be a nonnegative integer")
        if type(self.cache_io_batch_mib) is not int or self.cache_io_batch_mib not in (4, 16, 64):
            raise ValueError("cache_io_batch_mib must be one of 4, 16, 64")
        if self.cache_ram_soft_fraction is not None and (
            isinstance(self.cache_ram_soft_fraction, bool) or not 0 < self.cache_ram_soft_fraction < 1
        ):
            raise ValueError("cache_ram_soft_fraction must be between zero and one")
        if type(self.cache_pressure_evict_mib) is not int or not 4 <= self.cache_pressure_evict_mib <= 64:
            raise ValueError("cache_pressure_evict_mib must be an integer in [4, 64]")
        if self.cache_io_batch_mib != 4 and (
            self.version != "1.8.3" or self.cache_backend not in {"nfs_direct", "ram_nfs_hybrid"}
        ):
            raise ValueError("Larger I/O batches require a V1.8.3 file-backed cache")
        if not self.behavior_expert_is.enabled or not self.expert_cluster_dppo.enabled or not self.routing_utility.enabled:
            raise ValueError("EU-DERPO requires behavior ExpertIS, Expert-cluster DPPO, and Routing Utility")
        expected_source = "aligned_old" if self.version == "1.3" else "rollout"
        if self.behavior_expert_is.behavior_source != expected_source or not self.behavior_expert_is.require_rollout_logprob:
            raise ValueError(f"EU-DERPO {self.version} requires behavior_source={expected_source} and raw rollout logprob")
        dppo = self.expert_cluster_dppo
        if dppo.divergence_type != "binary_tv":
            raise ValueError("EU-DERPO V1.2.1 requires binary_tv")
        if not dppo.diagnostics_only and dppo.delta_e is None:
            raise ValueError("EU-DERPO requires explicit delta_e outside diagnostics-only mode")
        if dppo.delta_e is not None and not 0 < dppo.delta_e < 1:
            raise ValueError("EU-DERPO delta_e must be in (0, 1)")
        if any(not 0 <= quantile <= 1 for quantile in dppo.log_quantiles):
            raise ValueError("EU-DERPO diagnostic quantiles must be in [0, 1]")
        if self.version == "1.8.3" and not 0 < dppo.importance_cap < float("inf"):
            raise ValueError("importance_cap must be finite and positive")
        if self.version in {"1.8", "1.8.2"} and dppo.importance_cap != 5.0:
            raise ValueError("V1.8 freezes token importance_cap=5")
        utility = self.routing_utility
        if self.version in {"1.7", "1.8", "1.8.2", "1.8.3"}:
            if utility.lambda_u is None or not 0 <= utility.lambda_u < float("inf"):
                raise ValueError("EU-DERPO V1.7 requires explicit finite nonnegative lambda_u")
        elif utility.lambda_u is None or utility.lambda_u <= 0:
            raise ValueError("EU-DERPO requires explicit positive lambda_u")
        if self.version in {"1.3", "1.4", "1.6", "1.7", "1.8", "1.8.2", "1.8.3"}:
            if dppo.diagnostics_only or not utility.diagnostics:
                raise ValueError("EU-DERPO V1.3/V1.4/V1.6 require the live DPPO mask and mandatory diagnostics")
        if self.version == "1.3" and (dppo.delta_e != 0.02 or utility.lambda_u != 0.10):
            raise ValueError("EU-DERPO V1.3 freezes delta_e=0.02 and lambda_u=0.10")
        if self.version == "1.8.3" and not (0 < utility.min_std < float("inf") and 0 < utility.eps_u < float("inf")):
            raise ValueError("V1.8.3 teacher thresholds must be positive and finite")
        if utility.min_group_size < 2 or utility.eps_u <= 0 or utility.min_std < 0:
            raise ValueError("invalid Routing Utility normalization configuration")
        mctr = self.mctr
        if mctr.mode not in ("adaptive", "fixed"):
            raise ValueError(f"Unknown MCTR mode: {mctr.mode}")
        if mctr.mode == "fixed" and self.version != "1.8.3":
            raise ValueError("Fixed MCTR mode requires V1.8.3 with an explicit delta_e")
        if self.version in {"1.6", "1.7", "1.8", "1.8.2", "1.8.3"}:
            values = (mctr.beta, mctr.delta_min, mctr.delta_max, dppo.delta_e)
            if not mctr.enabled or any(value is None for value in values):
                raise ValueError("EU-DERPO V1.6 requires explicit MCTR beta, bounds, and delta_0")
            if self.version != "1.8.3" and (mctr.delta_min, mctr.delta_max) != (0.012, 0.018):
                raise ValueError("EU-DERPO V1.6 freezes MCTR bounds to [0.012, 0.018]")
            if not 0 < mctr.delta_min < mctr.delta_max < 1:
                raise ValueError("MCTR requires ordered bounds in (0,1)")
            if not 0 < mctr.beta <= 1 or (mctr.mode == "adaptive" and not mctr.delta_min <= dppo.delta_e <= mctr.delta_max):
                raise ValueError("EU-DERPO V1.6 requires beta in (0,1] and delta_0 inside MCTR bounds")
        elif mctr.enabled or any(value is not None for value in (mctr.beta, mctr.delta_min, mctr.delta_max)):
            raise ValueError("EU-DERPO MCTR is valid only in V1.6/V1.7")


@dataclass
class RouterShiftDiagnosticsConfig(BaseConfig):
    """Observer-only old/current training-router diagnostics."""

    enabled: bool = False


@dataclass
class RouterShiftWeightingConfig(BaseConfig):
    """Detached RSPO-style router-shift importance-ratio weighting."""

    enabled: bool = False
    gamma_min: float = 0.8

    def __post_init__(self):
        if not 0.0 < self.gamma_min <= 1.0:
            raise ValueError("router-shift gamma_min must be in (0, 1]")


@dataclass
class RouterReplayConfig(BaseConfig):
    """Configuration for router replay in MoE models.

    This configuration controls the routing behavior for Mixture of Experts (MoE) models,
    allowing for deterministic training through route recording and replay.

    Args:
        mode (str): Router replay mode. Options: 'disabled', 'R2', 'R3'.
            - 'disabled': No router replay functionality
            - 'R2': Use Router Replay routing strategy
            - 'R3': Use Rollout Router Replay routing strategy
        record_file (Optional[str]): File path to save recorded routing decisions.
            Required when mode is 'record', 'R2', or 'R3'.
        replay_file (Optional[str]): File path to load recorded routing decisions for replay.
            Required when mode is 'replay'.
    """

    mode: str = "disabled"
    record_file: Optional[str] = None
    replay_file: Optional[str] = None

    def __post_init__(self):
        """Validate router replay configuration."""
        valid_modes = ["disabled", "R2", "R3", "R3_OLD_ONLY"]
        if self.mode not in valid_modes:
            raise ValueError(f"Invalid router_replay mode: {self.mode}. Must be one of {valid_modes}")


@dataclass
class PolicyLossConfig(BaseConfig):
    """Configuration for policy loss computation.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        loss_mode (str): Loss function mode. Options: 'vanilla', 'clip-cov', 'kl-cov', 'gpg'.
        clip_cov_ratio (float): Ratio of tokens to be clipped for clip-cov loss.
        clip_cov_lb (float): Lower bound for clip-cov loss.
        clip_cov_ub (float): Upper bound for clip-cov loss.
        kl_cov_ratio (float): Ratio of tokens to be applied KL penalty for kl-cov loss.
        ppo_kl_coef (float): KL divergence penalty coefficient.
        rollout_correction (RolloutCorrectionConfig): Configuration for rollout correction.
    """

    loss_mode: str = "vanilla"
    dppo_delta_tv: float = 0.20
    dppo_delta_kl: float = 0.05
    dppo_importance_cap: float = 5.0
    clip_cov_ratio: float = 0.0002
    clip_cov_lb: float = 1.0
    clip_cov_ub: float = 5.0
    kl_cov_ratio: float = 0.0002
    ppo_kl_coef: float = 0.1
    rollout_correction: RolloutCorrectionConfig = field(default_factory=RolloutCorrectionConfig)


@dataclass
class ActorConfig(BaseConfig):
    """Configuration for actor model training.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy. Must be specified.
        ppo_mini_batch_size (int): Mini-batch size for PPO training.
        ppo_micro_batch_size (Optional[int]): Micro-batch size for PPO training.
            If None, uses ppo_micro_batch_size_per_gpu.
        ppo_micro_batch_size_per_gpu (Optional[int]): Micro-batch size per GPU for PPO training.
        use_dynamic_bsz (bool): Whether to use dynamic batch sizing.
        ppo_max_token_len_per_gpu (int): Maximum token length per GPU for PPO training.
        clip_ratio (float): PPO clipping ratio for policy loss.
        clip_ratio_low (float): Lower bound for PPO clipping ratio.
        clip_ratio_high (float): Upper bound for PPO clipping ratio.
        policy_loss (PolicyLossConfig): Configuration for policy loss computation.
        clip_ratio_c (float): Clipping ratio for critic loss.
        loss_agg_mode (str): Loss aggregation mode. Options: 'token-mean', 'sample-mean'.
        loss_scale_factor (Optional[int]): Scale factor for 'seq-mean-token-sum-norm' loss aggregation mode.
            If None, uses response_length. Set to a constant to ensure consistent normalization.
        entropy_coeff (float): Entropy coefficient for regularization.
        tau_pos (float): Positive tau for SAPO smoothing (>= 1.0 keeps rewards stable).
        tau_neg (float): Negative tau for SAPO smoothing (> tau_pos for asymmetry).
        use_kl_loss (bool): Whether to use KL divergence loss.
        use_torch_compile (bool): Whether to use torch.compile for optimization.
        kl_loss_coef (float): KL divergence loss coefficient.
        kl_loss_type (str): Type of KL loss to use.
        ppo_epochs (int): Number of PPO epochs per training step.
        shuffle (bool): Whether to shuffle data during training.
        checkpoint (CheckpointConfig): Configuration for checkpointing.
        optim (OptimizerConfig): Configuration for optimizer.
        use_fused_kernels (bool): Whether to use custom fused kernels (e.g., FlashAttention, fused MLP).
        data_loader_seed (int): Seed for data loader. If None, uses global seed.
        router_replay (RouterReplayConfig): Configuration for router replay in MoE models.
    """

    _mutable_fields = BaseConfig._mutable_fields | {
        "ppo_mini_batch_size",
        "ppo_micro_batch_size",
        "ppo_micro_batch_size_per_gpu",
        "ppo_infer_micro_batch_size_per_gpu",
        "engine",
        "model_config",
    }

    strategy: str = MISSING
    ppo_mini_batch_size: int = 256
    ppo_micro_batch_size: Optional[int] = None  # deprecate
    ppo_micro_batch_size_per_gpu: Optional[int] = None
    ppo_infer_micro_batch_size_per_gpu: Optional[int] = None
    use_dynamic_bsz: bool = False
    ppo_max_token_len_per_gpu: int = 16384
    ppo_infer_max_token_len_per_gpu: int = 16384
    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    freeze_vision_tower: bool = False
    policy_loss: PolicyLossConfig = field(default_factory=PolicyLossConfig)
    clip_ratio_c: float = 3.0
    loss_agg_mode: str = "token-mean"
    loss_scale_factor: Optional[int] = None
    entropy_coeff: float = 0
    tau_pos: float = 1.0
    tau_neg: float = 1.05
    calculate_entropy: bool = False
    use_kl_loss: bool = False
    # Whether to enable PrefixGrouper-based shared-prefix forward
    use_prefix_grouper: bool = False
    use_torch_compile: bool = True
    kl_loss_coef: float = 0.001
    kl_loss_type: str = "low_var_kl"
    ppo_epochs: int = 1
    shuffle: bool = False
    data_loader_seed: int = 1
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    use_fused_kernels: bool = False
    profiler: ProfilerConfig = field(default_factory=ProfilerConfig)
    engine: BaseConfig = field(default_factory=BaseConfig)
    rollout_n: int = MISSING  # must be override by sampling config
    model_config: HFModelConfig = field(default_factory=BaseConfig)
    router_shift_diagnostics: RouterShiftDiagnosticsConfig = field(default_factory=RouterShiftDiagnosticsConfig)
    router_shift_weighting: RouterShiftWeightingConfig = field(default_factory=RouterShiftWeightingConfig)
    router_replay: RouterReplayConfig = field(default_factory=RouterReplayConfig)
    eu_derpo: EUDERPOConfig = field(default_factory=EUDERPOConfig)

    # Store global batch info for loss aggregation:
    # dp_size: data parallel size
    # batch_num_tokens: number of valid tokens in global batch
    # global_batch_size: global batch size
    global_batch_info: dict = field(default_factory=dict)

    def __post_init__(self):
        """Validate actor configuration parameters."""
        assert self.strategy != MISSING
        assert self.rollout_n != MISSING
        if not self.use_dynamic_bsz:
            if self.ppo_micro_batch_size is not None and self.ppo_micro_batch_size_per_gpu is not None:
                raise ValueError(
                    "[actor] You have set both 'actor.ppo_micro_batch_size' AND 'actor.ppo_micro_batch_size_per_gpu'. "
                    "Please remove 'actor.ppo_micro_batch_size' because only '*_ppo_micro_batch_size_per_gpu' is "
                    "supported (the former is deprecated)."
                )
            else:
                assert not (self.ppo_micro_batch_size is None and self.ppo_micro_batch_size_per_gpu is None), (
                    "[actor] Please set at least one of 'actor.ppo_micro_batch_size' or "
                    "'actor.ppo_micro_batch_size_per_gpu' if use_dynamic_bsz is not enabled."
                )

        valid_loss_agg_modes = [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ]
        if self.loss_agg_mode not in valid_loss_agg_modes:
            raise ValueError(f"Invalid loss_agg_mode: {self.loss_agg_mode}")

    def validate(self, n_gpus: int, train_batch_size: int, model_config: dict = None):
        """Validate actor configuration with runtime parameters."""
        if not self.use_dynamic_bsz:
            if train_batch_size < self.ppo_mini_batch_size:
                raise ValueError(
                    f"train_batch_size ({train_batch_size}) must be >= "
                    f"actor.ppo_mini_batch_size ({self.ppo_mini_batch_size})"
                )

            sp_size = getattr(self, "ulysses_sequence_parallel_size", 1)
            if self.ppo_micro_batch_size is not None:
                if self.ppo_mini_batch_size % self.ppo_micro_batch_size != 0:
                    raise ValueError(
                        f"ppo_mini_batch_size ({self.ppo_mini_batch_size}) must be divisible by "
                        f"ppo_micro_batch_size ({self.ppo_micro_batch_size})"
                    )
                if self.ppo_micro_batch_size * sp_size < n_gpus:
                    raise ValueError(
                        f"ppo_micro_batch_size ({self.ppo_micro_batch_size}) * "
                        f"ulysses_sequence_parallel_size ({sp_size}) must be >= n_gpus ({n_gpus})"
                    )

    @staticmethod
    def _check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
        """Validate mutually exclusive micro batch size configuration options."""
        param = "ppo_micro_batch_size"
        param_per_gpu = f"{param}_per_gpu"

        if mbs is None and mbs_per_gpu is None:
            raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

        if mbs is not None and mbs_per_gpu is not None:
            raise ValueError(
                f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove "
                f"'{name}.{param}' because only '*_{param_per_gpu}' is supported (the former is deprecated)."
            )


@dataclass
class McoreActorConfig(ActorConfig):
    """Configuration for Megatron actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'megatron' for Megatron parallelism.
        load_weight (bool): Whether to load model weights from checkpoint.
        megatron (dict[str, Any]): Configuration for Megatron parallelism settings.
        profile (dict[str, Any]): Configuration for profiling settings.
    """

    strategy: str = "megatron"
    load_weight: bool = True
    megatron: McoreEngineConfig = field(default_factory=McoreEngineConfig)
    profile: dict[str, Any] = field(default_factory=dict)
    use_rollout_log_probs: bool = False

    def __post_init__(self):
        """Validate FSDP actor configuration parameters."""
        super().__post_init__()
        self.engine = self.megatron


@dataclass
class FSDPActorConfig(ActorConfig):
    """Configuration for FSDP actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'fsdp' for Fully Sharded Data Parallel.
        grad_clip (float): Gradient clipping threshold.
        ulysses_sequence_parallel_size (int): [DEPRECATED] Ulysses sequence parallel size for long sequences.
        entropy_from_logits_with_chunking (bool): Whether to compute entropy from logits
            with chunking for memory efficiency.
        entropy_checkpointing (bool): Whether to use gradient checkpointing for entropy computation.
        fsdp_config (dict[str, Any]): Configuration for FSDP settings.
        use_remove_padding (bool): Whether to remove padding tokens in inputs during training
    """

    strategy: str = "fsdp"
    grad_clip: float = 1.0
    ulysses_sequence_parallel_size: int = 1
    entropy_from_logits_with_chunking: bool = False
    entropy_checkpointing: bool = False
    fsdp_config: FSDPEngineConfig = field(default_factory=FSDPEngineConfig)
    use_remove_padding: bool = False
    use_rollout_log_probs: bool = False
    calculate_sum_pi_squared: bool = False
    sum_pi_squared_checkpointing: bool = False
    qat: QATConfig = field(default_factory=QATConfig)

    def __post_init__(self):
        """Validate FSDP actor configuration parameters."""
        super().__post_init__()
        self.engine = self.fsdp_config

        # backward compatibility
        if self.ulysses_sequence_parallel_size > 1:
            self.fsdp_config.ulysses_sequence_parallel_size = self.ulysses_sequence_parallel_size

    def validate(self, n_gpus: int, train_batch_size: int, model_config: dict = None):
        """Validate FSDP actor configuration with runtime parameters."""
        super().validate(n_gpus, train_batch_size, model_config)

        if self.strategy in {"fsdp", "fsdp2"} and self.ulysses_sequence_parallel_size > 1:
            if model_config and not model_config.get("use_remove_padding", False):
                raise ValueError(
                    "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
                )


@dataclass
class VeOmniActorConfig(ActorConfig):
    """Configuration for VeOmni actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'veomni' for VeOmni parallelism.
        veomni (dict[str, Any]): Configuration for VeOmni settings.
        use_remove_padding (bool): Whether to remove padding tokens in inputs during training
    """

    strategy: str = "veomni"
    veomni: VeOmniEngineConfig = field(default_factory=VeOmniEngineConfig)
    use_remove_padding: bool = False
    use_rollout_log_probs: bool = False

    def __post_init__(self):
        """Validate VeOmni actor configuration parameters."""
        super().__post_init__()
        self.engine = self.veomni


@dataclass
class TorchTitanActorConfig(ActorConfig):
    """Configuration for TorchTitan actor models.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        strategy (str): Training strategy set to 'torchtitan' for TorchTitan parallelism.
        torchtitan (TorchtitanEngineConfig): Configuration for TorchTitan engine settings.
        use_remove_padding (bool): Whether to remove padding tokens in inputs during training
        use_rollout_log_probs (bool): Whether to use log probabilities from rollout engine
    """

    strategy: str = "torchtitan"
    torchtitan: TorchtitanEngineConfig = field(default_factory=TorchtitanEngineConfig)
    use_remove_padding: bool = False
    use_rollout_log_probs: bool = False

    def __post_init__(self):
        """Validate TorchTitan actor configuration parameters."""
        super().__post_init__()
        self.engine = self.torchtitan
