import argparse
import datetime
import glob
import os
import sys
import time
import random
import signal
from functools import partial
import json

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data.distributed import DistributedSampler

import torchvision
import os
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import swanlab
from tqdm import tqdm

# NPU support

try:
    import torch_npu
    NPU_AVAILABLE = torch_npu.npu.is_available()
except (ImportError, AttributeError):
    NPU_AVAILABLE = False
    print("torch_npu not available, falling back to CPU/GPU")


from omegaconf import OmegaConf
from prefetch_generator import BackgroundGenerator

from ldm.data.base import Txt2ImgIterableBaseDataset
from ldm.util import instantiate_from_config
import swanlab

def get_parser(**parser_kwargs):
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")
    
    parser = argparse.ArgumentParser(**parser_kwargs)
    
    parser.add_argument(
        "-n", "--name", type=str, const=True, default="", nargs="?",
        help="postfix for logdir"
    )
    parser.add_argument(
        "-r", "--resume", type=str, const=True, default="", nargs="?",
        help="resume from logdir or checkpoint in logdir"
    )
    parser.add_argument(
        "-b", "--base", nargs="*", metavar="base_config.yaml",
        help="paths to base configs. Loaded from left-to-right. "
        "Parameters can be overwritten or added with command-line options of the form `--key value`.",
        default=list()
    )
    parser.add_argument(
        "-m", "--mode", type=str, default="train", choices=["train", "validate"],
        help="run mode, train or validation"
    )
    parser.add_argument(
        "-v", "--validation", type=str2bool, const=True, default=False, nargs="?",
        help="validation"
    )
    parser.add_argument(
        "-p", "--project", help="name of new or path to existing project"
    )
    parser.add_argument(
        "-c", "--ckpt", type=str, const=True, default="", nargs="?",
        help="load pretrained checkpoint from stable AI"
    )
    parser.add_argument(
        "-d", "--debug", type=str2bool, nargs="?", const=True, default=False,
        help="enable post-mortem debugging"
    )
    parser.add_argument(
        "-s", "--seed", type=int, default=42,
        help="seed for seed_everything"
    )
    parser.add_argument(
        "--fid_threshold", type=float, default=90,  # Changed to float
        help="halt training once this FID validation score or a smaller one is achieved."
             "if used with --clip_threshold, both metrics need to reach their targets."
    )
    parser.add_argument(
        "--clip_threshold", type=float, default=0.15,  # Changed to float
        help="halt training once this CLIP validation score or a higher one is achieved."
             "if used with --fid_threshold, both metrics need to reach their targets."
    )
    parser.add_argument(
        "-f", "--postfix", type=str, default="", help="post-postfix for default name"
    )
    parser.add_argument(
        "-l", "--logdir", type=str, default="/results", help="directory for logging dat shit"
    )
    parser.add_argument(
        "--scale_lr", type=str2bool, nargs="?", const=True, default=True,
        help="scale base-lr by ngpu * batch_size * n_accumulate"
    )
    parser.add_argument(
        "--train_log_interval", type=int, default=100, help="Training logging interval"
    )
    parser.add_argument(
        "--validation_log_interval", type=int, default=10, help="Validation logging interval"
    )
    parser.add_argument(
        "--validation_step_interval", type=int, default=1000, help="Validation logging interval"
    )
    parser.add_argument(
        "--val_num_batches", type=int, default=-1, 
        help="Number of batches to use for validation (-1 means use all available batches)"
    )
    # PyTorch specific arguments
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "npu"],
        help="Device to use for training"
    )
    parser.add_argument(
        "--num_gpus", type=int, default=-1, help="Number of GPUs to use (-1 for all available)"
    )
    parser.add_argument(
        "--max_epochs", type=int, default=100, help="Maximum number of epochs"
    )
    parser.add_argument(
        "--max_steps", type=int, default=-1, help="Maximum number of steps (-1 for no limit)"
    )
    parser.add_argument(
        "--accumulate_grad_batches", type=int, default=16, help="Number of gradient accumulation steps"
    )
    parser.add_argument(
        "--precision", type=str, default="32", choices=["16", "32", "bf16"],
        help="Training precision"
    )
    parser.add_argument(
        "--gradient_clip_val", type=float, default=0.0, help="Gradient clipping value"
    )
    parser.add_argument(
        "--val_check_interval", type=float, default=1.0, help="Validation check interval"
    )
    parser.add_argument(
        "--check_val_every_n_epoch", type=int, default=1, help="Run validation every N epochs"
    )
    parser.add_argument(
        "--distributed_backend", type=str, default="nccl", choices=["nccl", "gloo", "hccl"],
        help="Distributed backend"
    )
    
    return parser



def seed_everything(seed):
    """Set seed for reproducibility across random number generators"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if NPU_AVAILABLE:
        torch.npu.manual_seed(seed)  
        torch.npu.manual_seed_all(seed)  


def get_device(device_type="auto", local_rank=0):
    """Get the appropriate device"""
    if device_type == "auto":
        if NPU_AVAILABLE:
            return f"npu:{local_rank}"
        elif torch.cuda.is_available():
            return f"cuda:{local_rank}"
        else:
            return "cpu"
    elif device_type == "npu":
        if NPU_AVAILABLE:
            return f"npu:{local_rank}"
        else:
            raise ValueError("NPU requested but torch_npu not available")
    elif device_type == "cuda":
        if torch.cuda.is_available():
            return f"cuda:{local_rank}"
        else:
            raise ValueError("CUDA requested but not available")
    else:
        return "cpu"


def setup_distributed(backend="hccl"):
    os.environ['WDS_NODESPLITTER'] = 'single'
    os.environ['NODE_RANK'] = '0'

    os.environ.setdefault("NCCL_BLOCKING_WAIT", "1")
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    os.environ.setdefault("HCCL_EXEC_TIMEOUT", "28800")   
    os.environ.setdefault("HCCL_CONNECT_TIMEOUT", "7200") 

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        timeout = datetime.timedelta(hours=8)
        if NPU_AVAILABLE:
            torch.npu.set_device(local_rank)
            dist.init_process_group(backend='hccl', rank=rank, world_size=world_size, timeout=timeout)
        elif torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend=backend, rank=rank, world_size=world_size, timeout=timeout)
        else:
            dist.init_process_group(backend="gloo", rank=rank, world_size=world_size, timeout=timeout)
        return rank, world_size, local_rank
    else:
        return 0, 1, 0


class ListEarlyStopping:
    """Early stopping that accepts a list of metrics"""
    def __init__(self, monitor_metrics=["validation/fid", "validation/clip"],
                 mode_metrics={'validation/fid': 'min', 'validation/clip': 'max'},
                 stopping_thresholds={"validation/fid": None, "validation/clip": None},
                 check_finite=False):
        self.monitor_metrics = monitor_metrics
        self.mode_metrics = mode_metrics
        self.stopping_thresholds = stopping_thresholds
        self.check_finite = check_finite

    def check_metrics(self, current_metrics):
        should_stop = []
        for metric in self.monitor_metrics:
            if metric in current_metrics:
                current_value = current_metrics[metric]

                if self.check_finite and not torch.isfinite(torch.as_tensor(current_value)):
                    raise ValueError(f"The monitored metric {metric} has become non-finite.")

                if self.stopping_thresholds[metric] is None:
                    continue

                if self.mode_metrics[metric] == 'min':
                    should_stop.append(current_value <= self.stopping_thresholds[metric])

                if self.mode_metrics[metric] == 'max':
                    should_stop.append(current_value >= self.stopping_thresholds[metric])

        return False if not should_stop else all(should_stop)


class SetupCallback:
    """Setup callback for creating directories and saving configs"""
    def __init__(self, resume, now, logdir, ckptdir, cfgdir, config, training_config):
        self.resume = resume
        self.now = now
        self.logdir = logdir
        self.ckptdir = ckptdir
        self.cfgdir = cfgdir
        self.config = config
        self.training_config = training_config

    def on_fit_start(self, rank=0):
        if rank == 0:
            os.makedirs(self.logdir, exist_ok=True)
            os.makedirs(self.ckptdir, exist_ok=True)
            os.makedirs(self.cfgdir, exist_ok=True)

            print("Project config")
            print(OmegaConf.to_yaml(self.config))
            OmegaConf.save(self.config, os.path.join(self.cfgdir, f"{self.now}-project.yaml"))

            print("Training config")
            print(OmegaConf.to_yaml(self.training_config))
            OmegaConf.save(OmegaConf.create({"training": self.training_config}),
                          os.path.join(self.cfgdir, f"{self.now}-training.yaml"))


class CUDACallback:
    """CUDA/NPU memory and timing callback"""
    def __init__(self, device):
        self.device = device
        self.device_type = device.split(':')[0]
        
    def on_train_epoch_start(self, device_index=0):
        if self.device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device_index)
            torch.cuda.synchronize(device_index)
        elif self.device_type == "npu" and NPU_AVAILABLE:
            torch_npu.npu.reset_peak_memory_stats(device_index)
            torch_npu.npu.synchronize(device_index)
        self.start_time = time.time()

    def on_train_epoch_end(self, device_index=0, rank=0, world_size=1):
        max_memory = 0.0
        
        if self.device_type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device_index)
            max_memory = torch.cuda.max_memory_allocated(device_index) / 2**20
        elif self.device_type == "npu" and NPU_AVAILABLE:
            torch_npu.npu.synchronize(device_index)
            max_memory = torch_npu.npu.max_memory_allocated(device_index) / 2**20
        else:
            max_memory = 0

        epoch_time = time.time() - self.start_time

        if world_size > 1:
            # Reduce across processes
            max_memory_tensor = torch.tensor(max_memory, device=self.device)
            epoch_time_tensor = torch.tensor(epoch_time, device=self.device)
            # dist.all_reduce(max_memory_tensor, op=dist.ReduceOp.SUM)
            # dist.all_reduce(epoch_time_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(max_memory_tensor, op=dist.ReduceOp.MAX)
            dist.all_reduce(epoch_time_tensor, op=dist.ReduceOp.MAX)
            max_memory = max_memory_tensor.item() / world_size
            epoch_time = epoch_time_tensor.item() / world_size

        if rank == 0:
            print(f"Average Epoch time: {epoch_time:.2f} seconds")
            print(f"Average Peak memory {max_memory:.2f}MiB")




class PyTorchTrainer:
    """PyTorch trainer to replace Lightning Trainer"""
    def __init__(self, model, config, device, rank=0, world_size=1, local_rank=0,
                 max_epochs=100, max_steps=-1, accumulate_grad_batches=16,
                 precision="32", gradient_clip_val=0.0, val_check_interval=1.0,validation_step_interval = 1000,
                 check_val_every_n_epoch=1, logdir="/results", logger=None,
                 callbacks=None,train_log_interval=100,run_tag=None,val_num_batches=-1):
        
        self.model = model

        if hasattr(self.model, "log"):
            self.model.log = lambda *args, **kwargs: None
        if hasattr(self.model, "log_dict"):
            self.model.log_dict = lambda *args, **kwargs: None

        self.config = config
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.max_epochs = max_epochs
        self.max_steps = max_steps
        self.accumulate_grad_batches = accumulate_grad_batches
        self.precision = precision
        self.gradient_clip_val = gradient_clip_val
        self.val_check_interval = val_check_interval
        self.validation_step_interval = validation_step_interval
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.logdir = logdir
        self.logger = logger
        self.callbacks = callbacks or []
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.batch_processing_time = 0
        self.should_stop = False
        self.callback_metrics = {}
        # swanlab 
        self._swan_broken = False
        # Setup model for distributed training
        self.model = self.model.to(device)
        if world_size > 1:
            self.model = DDP(self.model, device_ids=[local_rank], find_unused_parameters=False)
        
        # Setup mixed precision
        self.scaler = None
        self.use_amp = False
        if precision == "16":
            print('use amp!')
            # Verify NPU AMP support
            if self.device.startswith("cuda"):
                self.scaler = torch.cuda.amp.GradScaler()
                self.use_amp = True
            elif self.device.startswith("npu"):
                try:
                    self.scaler = torch.npu.amp.GradScaler()
                    self.use_amp = True
                except:
                    print("NPU AMP not available, using FP32")
        self.train_log_interval = train_log_interval
        self.run_tag = run_tag or os.path.basename(logdir)  
        self.val_num_batches = val_num_batches
        self.train_log_path = os.path.join(self.logdir, f"train_loss_{self.run_tag}.log")
        self.val_log_path   = os.path.join(self.logdir, f"val_res_{self.run_tag}.log")
        if self.rank == 0:
            self._ensure_latest_symlink()
    
    def _ensure_latest_symlink(self):
        try:
            # train
            latest_train = os.path.join(self.logdir, "train_loss.latest.log")
            if os.path.islink(latest_train) or os.path.exists(latest_train):
                try: os.remove(latest_train)
                except: pass
            os.symlink(os.path.basename(self.train_log_path), latest_train)
            # val
            latest_val = os.path.join(self.logdir, "val_res.latest.log")
            if os.path.islink(latest_val) or os.path.exists(latest_val):
                try: os.remove(latest_val)
                except: pass
            os.symlink(os.path.basename(self.val_log_path), latest_val)
        except Exception as e:
            print(f"[FILELOG] symlink create failed: {e}")

    def _file_log(self, path: str, payload: dict):
        if self.rank != 0:
            return
        try:
            os.makedirs(self.logdir, exist_ok=True)
            # 防止 numpy 类型/张量等导致序列化失败，统一转 float/int/str
            def _to_py(v):
                try:
                    if hasattr(v, "item"):
                        return v.item()
                except Exception:
                    pass
                if isinstance(v, (np.floating, np.integer)):
                    return v.tolist()
                return v
            payload = {k: _to_py(v) for k, v in payload.items()}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as e:
            if self.rank == 0:
                print(f"[FILELOG] write failed: {e}")

    def _file_log_train(self, loss: float, lr: float):
        self._file_log(self.train_log_path, {
            "ts": time.time(),
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "loss": float(loss),
            "lr": (float(lr) if lr is not None else None),
            "batch_time": float(self.batch_processing_time),
        })

    def _file_log_val(self, metrics: dict):
        payload = {"ts": time.time(), "epoch": self.current_epoch, "global_step": self.global_step}
        payload.update({k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                        for k, v in metrics.items()})
        self._file_log(self.val_log_path, payload)

    def _safe_swan_log(self, payload: dict):
        if self.rank != 0 or self._swan_broken:
            return
        try:
            swanlab.log(payload)
        except Exception as e:
            self._swan_broken = True
            print(f"[SWANLAB] log failed and will be disabled: {e}")

    def save_checkpoint(self, filepath):
        """Save model checkpoint"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            # 'model_state_dict': self.model.module.state_dict() if self.world_size > 1 else self.model.state_dict(),
            'model_state_dict': self.model.module.state_dict() if hasattr(self.model, 'module') else self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if hasattr(self, 'optimizer') else None,
            'config': self.config,
            'callback_metrics': self.callback_metrics
        }
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(checkpoint, filepath)
        if self.rank == 0:
            print(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        if self.world_size > 1:
            self.model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
        if hasattr(self, 'optimizer') and checkpoint.get('optimizer_state_dict'):
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        if self.scaler and checkpoint.get('scaler_state_dict'):
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.callback_metrics = checkpoint.get('callback_metrics', {})
        
        if self.rank == 0:
            print(f"Checkpoint loaded from {filepath}")

    def setup_optimizer(self, model):
        if not hasattr(model, 'configure_optimizers'):
            raise ValueError("Model must have configure_optimizers method")
        
        optimizer_config = model.configure_optimizers()
        
        # 情况1: 直接返回优化器对象
        if hasattr(optimizer_config, 'param_groups'):
            self.optimizer = optimizer_config
            self.scheduler = None
            print(f"Setup: Direct optimizer - {type(self.optimizer)}")
        
        # 情况2: 返回 ([optimizer], [scheduler_config])  
        elif isinstance(optimizer_config, tuple) and len(optimizer_config) == 2:
            optimizers, schedulers = optimizer_config
            
            # 提取优化器
            if isinstance(optimizers, list):
                self.optimizer = optimizers[0]
            else:
                self.optimizer = optimizers
                
            # 提取调度器
            if isinstance(schedulers, list) and len(schedulers) > 0:
                scheduler_config = schedulers[0]
                if isinstance(scheduler_config, dict):
                    self.scheduler = scheduler_config['scheduler']
                else:
                    self.scheduler = scheduler_config
            else:
                self.scheduler = None
                
            print(f"Setup: Tuple format - optimizer: {type(self.optimizer)}, scheduler: {type(self.scheduler)}")
        
        # 情况3: 返回列表 [optimizer] 
        elif isinstance(optimizer_config, list):
            self.optimizer = optimizer_config[0]
            self.scheduler = None
            print(f"Setup: List format - {type(self.optimizer)}")
        
        # 情况4: 返回字典格式
        elif isinstance(optimizer_config, dict):
            self.optimizer = optimizer_config.get('optimizer')
            self.scheduler = optimizer_config.get('lr_scheduler') or optimizer_config.get('scheduler')
            print(f"Setup: Dict format - optimizer: {type(self.optimizer)}, scheduler: {type(self.scheduler)}")
        
        else:
            raise ValueError(f"Unsupported optimizer config format: {type(optimizer_config)}")
        
        # 验证优化器
        if not hasattr(self.optimizer, 'param_groups'):
            raise ValueError(f"Invalid optimizer type: {type(self.optimizer)}")
        
        # 设置模型引用（用于training_step中的lr获取）
        model._current_optimizer = self.optimizer
        
        print(f"Optimizer setup complete: {type(self.optimizer)}")
        if self.scheduler:
            print(f"Scheduler setup complete: {type(self.scheduler)}")

    def fit(self, model, datamodule):
        """Main training loop"""
        # self.model = model
        actual_model = self.model.module if hasattr(self.model, "module") else self.model
        # self._log_hparams()
        if self.world_size > 1:
            os.environ['RANK'] = str(self.rank)
            os.environ['WORLD_SIZE'] = str(self.world_size)
            os.environ['LOCAL_RANK'] = str(self.local_rank)
        
        # Setup datamodule
        datamodule.setup()
        
        # Setup optimizer
        self.setup_optimizer(actual_model)
        # Setup data loaders
        train_loader = datamodule.train_dataloader()
        val_loader = datamodule.val_dataloader() if hasattr(datamodule, 'val_dataloader') else None
        if val_loader is not None and self.world_size > 1:
            try:
                if not isinstance(getattr(val_loader, "sampler", None), DistributedSampler):
                    if self.rank == 0:
                        print("[VAL] Wrapping validation dataset with DistributedSampler(shuffle=False, drop_last=False)")
                    val_loader = DataLoader(
                        val_loader.dataset,
                        batch_size=val_loader.batch_size,
                        sampler=DistributedSampler(val_loader.dataset, num_replicas=self.world_size, rank=self.rank,
                                                shuffle=False, drop_last=False),
                        num_workers=getattr(val_loader, "num_workers", 0),
                        pin_memory=getattr(val_loader, "pin_memory", False),
                        collate_fn=getattr(val_loader, "collate_fn", None),
                        persistent_workers=False 
                    )
                elif hasattr(val_loader, "persistent_workers") and val_loader.persistent_workers:
                    if self.rank == 0:
                        print("[VAL] Rebuilding val DataLoader with persistent_workers=False")
                    val_loader = DataLoader(
                        val_loader.dataset,
                        batch_size=val_loader.batch_size,
                        sampler=val_loader.sampler,
                        num_workers=getattr(val_loader, "num_workers", 0),
                        pin_memory=getattr(val_loader, "pin_memory", False),
                        collate_fn=getattr(val_loader, "collate_fn", None),
                        persistent_workers=False
                    )
            except Exception as e:
                if self.rank == 0:
                    print(f"[VAL] Could not enforce DistributedSampler/persistent_workers=False: {e}")
        # 调试信息
        if self.rank == 0:
            print(f"Train loader type: {type(train_loader)}")
            print(f"World size: {self.world_size}, Rank: {self.rank}")
        
        # Call setup callbacks
        for callback in self.callbacks:
            if hasattr(callback, 'on_fit_start'):
                callback.on_fit_start(self.rank)
        
        # Training loop
        for epoch in range(self.current_epoch, self.max_epochs):
            if self.should_stop:
                break
                
            self.current_epoch = epoch
            
            # 设置WebDataset的epoch
            if hasattr(train_loader, 'dataset') and hasattr(train_loader.dataset, 'with_epoch'):
                train_loader.dataset = train_loader.dataset.with_epoch(epoch)
            
            # Call epoch start callbacks
            for callback in self.callbacks:
                if hasattr(callback, 'on_train_epoch_start'):
                    callback.on_train_epoch_start(self.local_rank)
            
            # Training epoch
            self.train_epoch(train_loader,val_loader)
            
            # Validation
            if val_loader and (epoch + 1) % self.check_val_every_n_epoch == 0:
                self.validate_epoch(val_loader)

                # Check early stopping
                for cb in self.callbacks:
                    if isinstance(cb, ListEarlyStopping):
                        if cb.check_metrics(self.callback_metrics):
                            if self.rank == 0:
                                print('Early stopping conditions have been met. Stopping training.')
                            self.should_stop = True
                            break

            
            # Call epoch end callbacks
            for callback in self.callbacks:
                if hasattr(callback, 'on_train_epoch_end'):
                    callback.on_train_epoch_end(self.local_rank, self.rank, self.world_size)
            
            # Save checkpoint
            if self.rank == 0:
                checkpoint_path = os.path.join(self.logdir, "checkpoints", "last.ckpt")
                self.save_checkpoint(checkpoint_path)
            
            if self.max_steps > 0 and self.global_step >= self.max_steps:
                break

    def validate_epoch(self, val_loader):
        """All ranks run validation forward; rank 0 aggregates & computes metrics."""
        if val_loader is None:
            return

        self.model.eval()
        actual_model = self.model.module if hasattr(self.model, 'module') else self.model
        #Clear previous cache to be safe
        if hasattr(actual_model, "validation_inecption_activations"):
            actual_model.validation_inecption_activations = []
        if hasattr(actual_model, "validation_clip_scores"):
            actual_model.validation_clip_scores = []

        total_batches = len(val_loader)
        if self.val_num_batches > 0:
            # 如果指定了限制，取较小值，避免越界
            total_batches = min(total_batches, self.val_num_batches)
            if self.rank == 0:
                print(f"[VAL] Limiting validation to {total_batches} batches.")

        iterator = enumerate(val_loader)
        
        if self.rank == 0:
            iterator = tqdm(iterator, total=total_batches, desc="Validation")
        
        last_beat = time.time()
        with torch.no_grad():
            for batch_idx, batch in iterator:
                if self.val_num_batches > 0 and batch_idx >= self.val_num_batches:
                    if self.rank == 0:
                        print(f"[VAL] Reached limit of {self.val_num_batches} batches. Stopping validation loop.")
                    break
                # ------------------------
                batch = self._move_to_device(batch)
                
                actual_model.validation_step(batch, batch_idx)
                if self.rank == 0 and time.time() - last_beat >= 60:
                    prog = float((batch_idx + 1) / total_batches) if total_batches > 0 else 0.0
                    self._safe_swan_log({
                        "validation/progress": prog,
                    })
                    sys.stdout.flush()
                    last_beat = time.time()
        # --- Metric Calculation (Delegated to Model) ---
        # This method in DDPM handles all_gather and metric math
        metrics = actual_model.on_validation_epoch_end()
        # --- Logging ---
        # Ensure all processes have the metrics (on_validation_epoch_end usually returns them)
        # If your DDPM only returns metrics on rank 0, we just check for emptiness.
        if self.rank == 0 and metrics:
            print(f"[VAL] Epoch {self.current_epoch} Metrics: {metrics}")
            
            # Update internal state
            self.callback_metrics.update(metrics)
            
            # Log to SwanLab and file
            val_log = dict(metrics)
            val_log['validation/epoch'] = self.current_epoch
            val_log['validation/global_step'] = self.global_step
            self._safe_swan_log(val_log)
            self._file_log_val(metrics)
            
        # Switch back to train mode
        self.model.train()



    def train_epoch(self, train_loader, val_loader):
        """Training epoch"""
        self.model.train()

        actual_model = self.model.module if hasattr(self.model, "module") else self.model
        actual_model._trainer = self 

        try:
            accumulated_loss = 0.0 
            
            for batch_idx, batch in enumerate(train_loader):
                start_time = time.time()
                if self.should_stop:
                    break
                    
                # Move batch to device
                batch = self._move_to_device(batch)
    
                if hasattr(actual_model, "on_train_batch_start"):
                    try:
                        actual_model.on_train_batch_start(batch, batch_idx)
                    except TypeError:
                        actual_model.on_train_batch_start(batch, batch_idx)
                # Forward pass
                if self.use_amp and self.scaler:
                    with torch.npu.amp.autocast():
                        loss = actual_model.training_step(batch, batch_idx)
                        original_loss = loss.item()
                        loss = loss / self.accumulate_grad_batches
                        
                    self.scaler.scale(loss).backward()
                    accumulated_loss += original_loss
                    
                    if (batch_idx + 1) % self.accumulate_grad_batches == 0:
                        if self.gradient_clip_val > 0:
                            self.scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)
                        
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad()
                        
                        if self.scheduler:
                            self.scheduler.step()
                        if hasattr(actual_model, "on_train_batch_end"):
                            actual_model.on_train_batch_end()
                        self.global_step += 1

                        if self.global_step % self.train_log_interval == 0 and self.rank == 0:
                            avg_loss = accumulated_loss / self.accumulate_grad_batches
                            self._log_metrics(avg_loss)
                        
                        if self.global_step % self.validation_step_interval == 0:
                            self.model.eval()  
                            with torch.no_grad():  
                                self.validate_epoch(val_loader)
                            self.model.train() 
                        
                        accumulated_loss = 0.0
                        
                else:
                    loss = actual_model.training_step(batch, batch_idx)
                    original_loss = loss.item()
                    loss = loss / self.accumulate_grad_batches
                    loss.backward()
                    accumulated_loss += original_loss
                    
                    if (batch_idx + 1) % self.accumulate_grad_batches == 0:
                        if self.gradient_clip_val > 0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_val)
                        
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        
                        if self.scheduler:
                            self.scheduler.step()
                        
                        self.global_step += 1
                        if hasattr(actual_model, "on_train_batch_end"):
                            actual_model.on_train_batch_end()
                        if self.global_step % self.train_log_interval == 0 and self.rank == 0:
                            avg_loss = accumulated_loss / self.accumulate_grad_batches
                            self._log_metrics(avg_loss)
                        
                        if self.global_step % self.validation_step_interval == 0:
                            self.model.eval()
                            with torch.no_grad():
                                self.validate_epoch(val_loader)
                            self.model.train()
                        
                        accumulated_loss = 0.0
                        
                end_time = time.time()
                if self.rank == 0:
                    self.batch_processing_time = end_time - start_time
                
                if self.max_steps > 0 and self.global_step >= self.max_steps:
                    break
                    
        except Exception as e:
            print(f"Error in train_epoch: {e}")
            raise

    def _log_metrics(self, loss):
        """Helper method for logging"""
        log_dict = {
            'train/loss': loss,  
            'train/epoch': self.current_epoch,
            'train/global_step': self.global_step,
            'train/batch_time': self.batch_processing_time
        }
        if self.scheduler:
            log_dict['train/learning_rate'] = self.scheduler.get_last_lr()[0]
        
        # swanlab.log(log_dict)
        self._safe_swan_log(log_dict)  
        print(f"Epoch {self.current_epoch}, Step {self.global_step}, Loss: {loss:.6f}")
        lr = self.scheduler.get_last_lr()[0] if self.scheduler else None
        self._file_log_train(loss, lr)

    def _move_to_device(self, batch):
        """Helper method to move batch to device"""
        if isinstance(batch, dict):
            return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        elif isinstance(batch, (list, tuple)):
            return [x.to(self.device) if isinstance(x, torch.Tensor) else x for x in batch]
        else:
            return batch.to(self.device) if isinstance(batch, torch.Tensor) else batch
    
    def validate(self, model, datamodule):
        """Validation only mode"""
        # self.model = model
        datamodule.setup()
        val_loader = datamodule.val_dataloader()
        self.validate_epoch(val_loader)



def main():
    now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    
    sys.path.append(os.getcwd())
    
    parser = get_parser()
    opt, unknown = parser.parse_known_args()
    
    if opt.name and opt.resume:
        raise ValueError("-n/--name and -r/--resume cannot be specified both.")
    
    # Setup distributed training
    rank, world_size, local_rank = setup_distributed(opt.distributed_backend)
    
    # Setup device
    device = get_device(opt.device, local_rank)
    
    # Handle resume logic
    ckpt = None
    if opt.resume:
        if rank == 0:
            run_tag = _sanitize(nowname)  
            print(f"Resuming from {opt.resume}")
        if not os.path.exists(opt.resume):
            raise ValueError(f"Cannot find {opt.resume}")
        if os.path.isfile(opt.resume):
            paths = opt.resume.split("/")
            logdir = "/".join(paths[:-2])
            ckpt = opt.resume
        else:
            assert os.path.isdir(opt.resume), opt.resume
            logdir = opt.resume.rstrip("/")
            ckpt = os.path.join(logdir, "checkpoints", "last.ckpt")
        
        base_configs = sorted(glob.glob(os.path.join(logdir, "configs/*.yaml")))
        opt.base = base_configs + opt.base
        _tmp = logdir.split("/")
        nowname = _tmp[-1]
    else:
        if opt.name:
            name = "_" + opt.name
        elif opt.base:
            if rank == 0:
                print(f"Using base config {opt.base}")
            cfg_fname = os.path.split(opt.base[0])[-1]
            cfg_name = os.path.splitext(cfg_fname)[0]
            name = "_" + cfg_name
        else:
            name = ""
        nowname = now + name + opt.postfix
        logdir = os.path.join(opt.logdir, nowname)
        
        if opt.ckpt:
            ckpt = opt.ckpt
    
    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    
    # 记录种子
    if rank == 0:
        swanlab.config.update({"seed": opt.seed})
    seed_everything(opt.seed)
    
    try:
        
        # Load and merge configs
        configs = [OmegaConf.load(cfg) for cfg in opt.base]
        cli = OmegaConf.from_dotlist(unknown)
        config = OmegaConf.merge(*configs, cli)
        training_config = config.pop("training", OmegaConf.create())
        
        # ✅ 从配置中提取优化器信息
        def extract_optimizer_from_config(model_config):
            """从模型配置中提取优化器信息"""
            optimizer_name = "AdamW"
            scheduler_name = "None"
            
            if "optimizer_config" in model_config.get("params", {}):
                opt_config = model_config.params.optimizer_config
                if "target" in opt_config:
                    # 提取类名，如 "torch.optim.AdamW" -> "AdamW"
                    optimizer_name = opt_config.target.split(".")[-1]
            
            if "scheduler_config" in model_config.get("params", {}):
                sched_config = model_config.params.scheduler_config
                if "target" in sched_config:
                    scheduler_name = sched_config.target.split(".")[-1]
            
            # 也可以检查其他可能的配置位置
            if "optimizer" in model_config.get("params", {}):
                opt_target = model_config.params.optimizer.get("target", "")
                if opt_target:
                    optimizer_name = opt_target.split(".")[-1]
            
            return optimizer_name, scheduler_name

        optimizer_name, scheduler_name = extract_optimizer_from_config(config.model)

        # SwanLab初始化
        if rank == 0:
            swanlab.init(
                project="910C-device-8-stable-diffusion-2-base-training",
                experiment_name=f"{optimizer_name}-experiment-{now}",
                description=f"Stable Diffusion training - {optimizer_name}/{scheduler_name}",
                config={
                    "optimizer": optimizer_name,
                    "scheduler": scheduler_name,
                    "precision": opt.precision,
                    "accumulate_grad_batches": opt.accumulate_grad_batches,
                    "max_epochs": opt.max_epochs,
                    "device": device,
                    "world_size": world_size,
                }
            )
        else:
            print(f"Process {rank}: Skipping SwanLab initialization")


        def _sanitize(s: str) -> str:
            return "".join(ch for ch in s if ch.isalnum() or ch in ("-", "_")).strip("_-").lower()

        run_tag = f"{now}-{optimizer_name}"
        run_tag = _sanitize(run_tag)
        # Model setup
        use_fp16 = opt.precision == "16"
        config.model["params"].update({"use_fp16": use_fp16})
        
        if ckpt is not None:
            config.model["params"].update({"ckpt": ckpt})
            if rank == 0:
                print(f"Using ckpt_path = {config.model['params']['ckpt']}")
        
        model = instantiate_from_config(config.model)
        if hasattr(model, "configure_sharded_model"):
            print('load checkpoint:',ckpt)
            model.configure_sharded_model()

        # Setup logger
        logger = None
        if rank == 0:
            logger = SummaryWriter(log_dir=os.path.join(logdir, "tensorboard"))
        
        # Setup callbacks
        setup_callback = SetupCallback(
            resume=opt.resume, now=now, logdir=logdir, ckptdir=ckptdir,
            cfgdir=cfgdir, config=config, training_config=training_config
        )
        
        cuda_callback = CUDACallback(device)
        
        early_stopping = ListEarlyStopping(
            stopping_thresholds={
                "validation/fid": opt.fid_threshold,
                "validation/clip": opt.clip_threshold
            },
            check_finite=True
        )
        
        callbacks = [setup_callback, cuda_callback, early_stopping]
        print(opt.precision)
        # if ckpt and os.path.exists(ckpt):
        #     print('load checkpoint:',ckpt)
        #     model.configure_sharded_model()
        # Create trainer
        trainer = PyTorchTrainer(
            model=model,
            config=config,
            device=device,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            max_epochs=opt.max_epochs,
            max_steps=opt.max_steps,
            accumulate_grad_batches=opt.accumulate_grad_batches,
            precision=opt.precision,
            gradient_clip_val=opt.gradient_clip_val,
            val_check_interval=opt.val_check_interval,
            validation_step_interval= opt.validation_step_interval,
            check_val_every_n_epoch=opt.check_val_every_n_epoch,
            logdir=logdir,
            logger=logger,
            callbacks=callbacks,
            train_log_interval=opt.train_log_interval, 
            run_tag=run_tag, 
            val_num_batches=opt.val_num_batches,
        )
        
        # Create data module
        print(config.data)
        data = instantiate_from_config(config.data)
        # print(config.data)

        # Setup learning rate
        local_batch_size = config.data.params.train.params.batch_size
        global_batch_size = local_batch_size * world_size
        # mllogger.event(mllog_constants.GLOBAL_BATCH_SIZE, value=global_batch_size)
        
        base_lr = config.model.base_learning_rate
        if opt.scale_lr:
            model.learning_rate = opt.accumulate_grad_batches * world_size * local_batch_size * base_lr
            if rank == 0:
                print(f"Setting learning rate to {model.learning_rate:.2e} = "
                      f"{opt.accumulate_grad_batches} (accumulate_grad_batches) * "
                      f"{world_size} (world_size) * {local_batch_size} (local_batch_size) * "
                      f"{base_lr:.2e} (base_lr)")
        else:
            model.learning_rate = base_lr
            if rank == 0:
                print("++++ NOT USING LR SCALING ++++")
                print(f"Setting learning rate to {model.learning_rate:.2e}")

        if rank == 0 :
            swanlab.config.update({
                "gradient_accumulation_steps": opt.accumulate_grad_batches,
                "global_batch_size": global_batch_size,
                "base_learning_rate": base_lr,
                "final_learning_rate": model.learning_rate,
                "max_epochs": opt.max_epochs,
                "precision": opt.precision,
                "device": device,
                "world_size": world_size
            })
        # Setup signal handlers
        def melk(*args, **kwargs):
            if rank == 0:
                print("Summoning checkpoint.")
                ckpt_path = os.path.join(ckptdir, "last.ckpt")
                trainer.save_checkpoint(ckpt_path)
        
        def divein(*args, **kwargs):
            if rank == 0:
                import pudb
                pudb.set_trace()
        
        signal.signal(signal.SIGUSR1, melk)
        signal.signal(signal.SIGUSR2, divein)
        
        # Load checkpoint if resuming
        # if ckpt and os.path.exists(ckpt):
        #     print('load checkpoint:',ckpt)
        #     trainer.load_checkpoint(ckpt)
        # mllogger.end(mllog_constants.INIT_STOP)
        
        # Run training or validation
        if opt.mode == "train":
            try:
                trainer.fit(model, data)
            except Exception:
                melk()
                raise
        elif opt.mode == "validate":
            trainer.validate(model, data)
        else:
            raise ValueError(f"Unknown mode {opt.mode}")
        
        # Check success criteria
        fid_success = True
        clip_success = True
        if opt.fid_threshold is not None:
            fid_success = ("validation/fid" in trainer.callback_metrics and 
                          opt.fid_threshold >= trainer.callback_metrics["validation/fid"])
        if opt.clip_threshold is not None:
            clip_success = ("validation/clip" in trainer.callback_metrics and 
                           opt.clip_threshold <= trainer.callback_metrics["validation/clip"])
        
        # status = mllog_constants.SUCCESS if fid_success and clip_success else mllog_constants.ABORTED
        training_success = fid_success and clip_success
        if rank == 0:
            trainer._safe_swan_log({
                "training_success": training_success,
                "fid_success": fid_success,
                "clip_success": clip_success,
                "final_metrics": trainer.callback_metrics
            })
    except Exception:
        if rank == 0:
            try:
                swanlab.log({"training_status": 0})
            except Exception as e:
                print(f"[SWANLAB] log failed in except: {e}")
        if opt.debug and rank == 0:
            
            try:
                import pudb as debugger
            except ImportError:
                import pdb as debugger
            debugger.post_mortem()
        raise
    finally:
        if opt.debug and not opt.resume and rank == 0:
            dst, name = os.path.split(logdir)
            dst = os.path.join(dst, "debug_runs", name)
            os.makedirs(os.path.split(dst)[0], exist_ok=True)
            os.rename(logdir, dst)
        
        # Cleanup distributed
        if world_size > 1:
            dist.destroy_process_group()
        
        # mllogger.event(mllog_constants.STATUS, value=status)
        if rank == 0:
            swanlab.finish()

if __name__ == "__main__":
    main()