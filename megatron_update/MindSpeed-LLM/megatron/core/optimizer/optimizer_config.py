# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

from dataclasses import dataclass
from typing import Callable, Optional

import torch


@dataclass
class OptimizerConfig:
    """Configuration for optimizer."""

    ##############
    # General
    ##############
    optimizer: str = 'adam'
    """Optimizer to use (one of Adam, SGD, Lamb, SignSGD, Muon, NorMuon, or distrib_muon)."""

    lr: Optional[float] = None
    """Initial learning rate. Depending on decay style and initial warmup, the learning rate at each
       iteration would be different.
    """

    min_lr: Optional[float] = None
    """Minumum value for learning rate. The scheduler clip values below this threshold."""

    decoupled_lr: Optional[float] = None
    """Separate learning rate for the input and output layer."""

    decoupled_min_lr: Optional[float] = None
    """Minimum value for learning rate for the input and output layer. The scheduler clip values
       below this threshold.
    """

    weight_decay: float = 0.01
    """Weight decay coefficient for L2 regularization."""

    ##############
    # Precision
    ##############
    fp16: bool = False
    """If true, train with fp16 mixed precision training. Defaults to False."""

    bf16: bool = False
    """If true, train with bf16 mixed precision training. Defaults to False."""

    params_dtype: torch.dtype = torch.float32
    """dtype used when intializing the weights. Defaults to torch.float32."""

    use_precision_aware_optimizer: bool = False
    """If true, allows optimizer-related tensors (master_param, gradients and optimizer states)
    to be set to lower precision. Defaults to False.
    """

    main_grads_dtype: torch.dtype = torch.float32
    """dtype of main grads when enabling precision-aware-optimizer"""

    main_params_dtype: torch.dtype = torch.float32
    """dtype of main params when enabling precision-aware-optimizer"""

    exp_avg_dtype: torch.dtype = torch.float32
    """dtype of exp_avg when enabling precision-aware-optimizer"""

    exp_avg_sq_dtype: torch.dtype = torch.float32
    """dtype of exp_avg_sq when enabling precision-aware-optimizer"""

    ###############
    # Loss scaling
    ###############
    loss_scale: Optional[float] = None
    """Static loss scaling, positive power of 2 values can improve fp16 convergence. If None,
       dynamic loss scaling is used.
    """

    initial_loss_scale: float = 2**32
    """Initial loss-scale for dynamic loss scaling."""

    min_loss_scale: float = 1.0
    """Minimum loss scale for dynamic loss scaling."""

    loss_scale_window: float = 1000
    """Window over which to raise/lower dynamic scale."""

    hysteresis: int = 2
    """Hysteresis for dynamic loss scaling."""

    ##############
    # Optimizer
    ##############
    # Adam
    adam_beta1: float = 0.9
    """First coefficient for computing running averages of gradient and its square in Adam
    optimizer.
    """

    adam_beta2: float = 0.999
    """Second coefficient for computing running averages of gradient and its square in Adam
    optimizer.
    """

    adam_eps: float = 1e-08
    """Term added to the denominator to improve numerical stability in Adam optimizer."""

    # Lamb.
    lamb_clamp_value: float = 10.0
    """Clamp value for the parameter norm in Lamb."""

    lamb_adam: bool = False
    """If true, force Lamb trust ratio to 1.0, effectively turning it into Adam."""

    lamb_debias: bool = False
    """If true, apply Adam-style bias correction in Lamb."""

    # SGD.
    sgd_momentum: float = 0.9
    """Momentum factor for SGD optimizer."""

    # SignSGD.
    signsgd_momentum_type: str = "sign"
    """Momentum mode for SignSGD, one of "sign" or "signum"."""

    # Muon.
    muon_momentum: float = 0.95
    """Momentum factor for Muon optimizer."""

    muon_nesterov: bool = True
    """Whether to use Nesterov momentum in Muon optimizer."""

    muon_ns_steps: int = 5
    """Number of Newton-Schulz iterations for Muon."""

    muon_zeropower_mode: str = "ns"
    """Muon zeropower implementation, one of "ns" or "gram_ns"."""

    muon_ns_compute_dtype: str = "bf16"
    """Compute dtype for Muon standard Newton-Schulz, one of "bf16" or "fp16"."""

    muon_ns_fused_qkv: bool = True
    """If true, keep fused QKV as one matrix for Muon zeropower.
    This preserves historical MindSpeed behavior.
    If false, split fused QKV into Q/K/V blocks before applying the Muon zeropower path.
    """

    muon_tp_mode: str = "blockwise"
    """How Muon performs TP zeropower, one of "blockwise" or "duplicated"."""

    muon_owner_route: bool = False
    """Route each element-wise ZeRO Muon matrix to one DP compute owner.

    This muon_zero_v2 experimental mode keeps the existing parameter layout and is
    only valid with ``optimizer=muon`` plus ``use_distributed_optimizer``.
    """

    use_layer_wise_distributed_optimizer: bool = False
    """Use NVIDIA-style owner-aligned DDP buffers for muon_zero_v3 Muon ZeRO."""

    muon_use_global_tp_shape: bool = False
    """Legacy TP-shape override flag.

    Muon derives LR scaling from the actual computation path (for example
    duplicated TP uses global shape, blockwise uses local shape), so this flag
    only affects optimizers that still read it explicitly.
    """

    muon_dump_ns_input_dir: str = ""
    """If non-empty, save the matrices that enter Muon Newton-Schulz here."""

    muon_dump_ns_input_steps: str = ""
    """Comma/space-separated optimizer steps for saving NS input matrices."""

    muon_log_shape_stats: bool = False
    """If true, log Muon parameter shape and LR-scaling diagnostics at setup."""

    muon_apply_to_expert_parallel: bool = True
    """If true, apply Muon to expert-parallel params (`allreduce=False`).
    Enabled by default to preserve historical behavior.
    """

    # NorMuon.
    normuon_beta2: float = 0.95
    """Second-moment EMA coefficient for NorMuon neuron-wise normalization."""

    normuon_eps: float = 1e-10
    """Numerical epsilon for NorMuon neuron-wise normalization."""

    #######################
    # Distributed optimizer
    #######################
    use_distributed_optimizer: bool = False
    """Distribute optimizer state over data-parallel replicas."""

    overlap_param_gather_with_optimizer_step: bool = False
    """If true, overlap param all-gather of first bucket with optimizer step."""

    #######################
    # Optimizer Offload
    #######################

    optimizer_cpu_offload: bool = False
    """If True, offload optimizer states tensor and compute to CPU."""

    optimizer_offload_fraction: float = 0.0
    """Specifies the fraction of optimizer states to offload from GPU memory to CPU."""

    use_torch_optimizer_for_cpu_offload: bool = False
    """If True, use torch.optim.Optimizer for CPU offload."""

    overlap_cpu_optimizer_d2h_h2d: bool = False
    """
    When set to `True`, this flag enables overlapping of the CPU optimizer
    update process with the data transfer operations. This can help improve
    overall training efficiency by reducing idle time during data movement,
    allowing the optimizer to perform updates while gradients and parameters
    are being transferred between devices.
    """

    pin_cpu_grads: bool = True
    """If True, pin the optimizer gradients to CPU memory."""

    pin_cpu_params: bool = True
    """If True, pin the optimizer parameters to CPU memory."""

    ################
    # Miscellaneous
    ################
    clip_grad: float = 1.0
    """Gradient clipping based on global L2 norm."""

    log_num_zeros_in_grad: bool = False
    """If true, calculate and log the number of zeros in gradient."""

    barrier_with_L1_time: bool = False
    """If true, use barrier with level 1 time measurements."""

    timers: Callable = None
    """Function to get timers."""

    config_logger_dir: str = ""
    """When non-empty, dumps entry-point configs to config_logger_dir"""

    def __post_init__(self):
        """Check the validity of the config."""
        self.optimizer = str(self.optimizer).strip().lower().replace("-", "_")
        self.optimizer = {
            "nor_muon": "normuon",
            "norm_muon": "normuon",
            "normalized_muon": "normuon",
        }.get(self.optimizer, self.optimizer)
        if self.signsgd_momentum_type not in ("sign", "signum"):
            raise ValueError(
                f"signsgd_momentum_type must be 'sign' or 'signum', got {self.signsgd_momentum_type}"
            )
        self.muon_zeropower_mode = (
            str(self.muon_zeropower_mode).strip().lower().replace("-", "_")
        )
        self.muon_ns_compute_dtype = str(self.muon_ns_compute_dtype).strip().lower()
        self.muon_ns_compute_dtype = {
            "bfloat16": "bf16",
            "torch.bfloat16": "bf16",
            "float16": "fp16",
            "half": "fp16",
            "torch.float16": "fp16",
        }.get(self.muon_ns_compute_dtype, self.muon_ns_compute_dtype)
        self.muon_tp_mode = str(self.muon_tp_mode).strip().lower().replace("-", "_")
        if self.optimizer == 'normuon' and self.use_distributed_optimizer:
            raise ValueError(
                'normuon currently only supports non-distributed optimizer mode'
            )
        self.normuon_beta2 = float(self.normuon_beta2)
        self.normuon_eps = float(self.normuon_eps)
        if not 0.0 <= self.normuon_beta2 < 1.0:
            raise ValueError(
                f"normuon_beta2 must be in [0, 1), got {self.normuon_beta2}"
            )
        if self.normuon_eps <= 0.0:
            raise ValueError(f"normuon_eps must be > 0, got {self.normuon_eps}")
        if self.muon_zeropower_mode not in {"ns", "gram_ns"}:
            raise ValueError(
                "muon_zeropower_mode must be one of: ns, gram_ns"
            )
        if self.muon_ns_steps < 0:
            raise ValueError(f"muon_ns_steps must be >= 0, got {self.muon_ns_steps}")
        if self.muon_zeropower_mode == "gram_ns" and self.muon_ns_steps > 5:
            raise ValueError(
                "muon_zeropower_mode=gram_ns currently supports at most 5 steps"
            )
        if self.muon_ns_compute_dtype not in {"bf16", "fp16"}:
            raise ValueError(
                "muon_ns_compute_dtype must be one of: bf16, fp16"
            )
        if self.muon_tp_mode not in {"blockwise", "duplicated"}:
            raise ValueError(
                "muon_tp_mode must be one of: blockwise, duplicated"
            )
        if self.muon_owner_route and not self.use_distributed_optimizer:
            raise ValueError(
                "muon_owner_route requires use_distributed_optimizer=True"
            )
        if self.muon_owner_route and self.muon_ns_steps != 5:
            raise ValueError(
                "muon_owner_route requires muon_ns_steps=5 for muon_zero_v2 invocation accounting"
            )
        if self.muon_owner_route and self.muon_zeropower_mode != "ns":
            raise ValueError(
                "muon_owner_route muon_zero_v2 requires muon_zeropower_mode='ns'"
            )
        if self.use_layer_wise_distributed_optimizer and not self.use_distributed_optimizer:
            raise ValueError(
                "use_layer_wise_distributed_optimizer requires "
                "use_distributed_optimizer=True"
            )
        if self.use_layer_wise_distributed_optimizer and self.muon_owner_route:
            raise ValueError(
                "muon_zero_v2 muon_owner_route and muon_zero_v3 "
                "use_layer_wise_distributed_optimizer are mutually exclusive"
            )
        if self.use_layer_wise_distributed_optimizer and self.muon_ns_steps != 5:
            raise ValueError(
                "Muon layer-wise muon_zero_v3 requires muon_ns_steps=5"
            )
        if (
            self.use_layer_wise_distributed_optimizer
            and self.muon_zeropower_mode != "ns"
        ):
            raise ValueError(
                "Muon layer-wise muon_zero_v3 requires muon_zeropower_mode='ns'"
            )
        if self.optimizer == 'distrib_muon' and self.muon_zeropower_mode != 'ns':
            raise ValueError(
                'distrib_muon currently only supports muon_zeropower_mode=ns'
            )

        if self.use_precision_aware_optimizer:
            assert (
                self.optimizer == 'adam'
            ), '--use-precision-aware-optimizer only supported with adam'
            assert (
                self.use_distributed_optimizer
            ), '--use-precision-aware-optimizer only supported with distributed optimizer'

            # Only the FusedAdam in TE and HybridDeviceOptimizer supports
            # --use-precision-aware-optimizer.
            # TODO: Remove this check when apex's FusedAdam is no longer used.
            if self.optimizer_cpu_offload:
                return
            try:
                import inspect

                from transformer_engine.pytorch.optimizers import FusedAdam as Adam

                adam_args = inspect.signature(Adam).parameters
                arg_names = [
                    'master_weight_dtype',
                    'exp_avg_dtype',
                    'exp_avg_sq_dtype',
                    'use_decoupled_grad',
                ]
                for name in arg_names:
                    assert name in adam_args, (
                        "Current FusedAdam of TE doesn't support --use-precision-aware-optimizer, "
                        "please update TE version."
                    )
            except ImportError:
                raise RuntimeError(
                    '--use-precision-aware-optimizer requires FusedAdam from TransformerEngine, '
                    'but not found.'
                )
        else:
            assert (
                self.main_grads_dtype == torch.float32
            ), "main_grads_dtype can only be fp32 when not using precision-aware optimizer"
            assert (
                self.main_params_dtype == torch.float32
            ), "main_params_dtype can only be fp32 when not using precision-aware optimizer"
            assert (
                self.exp_avg_dtype == torch.float32
            ), "exp_avg_dtype can only be fp32 when not using precision-aware optimizer"
            assert (
                self.exp_avg_sq_dtype == torch.float32
            ), "exp_avg_sq_dtype can only be fp32 when not using precision-aware optimizer"
