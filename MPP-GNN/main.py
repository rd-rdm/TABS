import datetime
import os
import torch
import logging
import torch.distributed as dist

import GNNPlus  # noqa, register custom modules
from GNNPlus.optimizer.extra_optimizers import ExtendedSchedulerConfig

from torch_geometric.graphgym.cmd_args import parse_args
from torch_geometric.graphgym.config import (cfg, set_cfg, load_cfg)
from torch_geometric.graphgym.loader import create_loader
from torch_geometric.graphgym.logger import set_printing
from torch_geometric.graphgym.optim import create_optimizer, \
    create_scheduler, OptimizerConfig
from torch_geometric.graphgym.model_builder import create_model
from torch_geometric.graphgym.train import GraphGymDataModule, train
from torch_geometric.graphgym.utils.comp_budget import params_count
from torch_geometric.graphgym.register import train_dict
from torch_geometric import seed_everything

from GNNPlus.finetuning import load_pretrained_model_cfg, \
    init_model_from_pretrained
from GNNPlus.logger import create_logger

import torch_npu
from torch_npu.contrib import transfer_to_npu

torch.backends.cuda.matmul.allow_tf32 = True  # Default False in PyTorch 1.12+
torch.backends.cudnn.allow_tf32 = True  # Default True


def init_dist_and_device():
    """Initialize DDP (if torchrun env set) and select device.

    Uses HCCL backend for Ascend NPUs. Returns (rank, world_size, device).
    """
    rank, world_size = 0, 1
    using_dist = ("LOCAL_RANK" in os.environ) or ("RANK" in os.environ)
    if using_dist and dist.is_available():
        backend = "hccl"
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if hasattr(torch, "npu"):
            device = torch.device(f"npu:{local_rank}")
            torch.npu.set_device(device)
        else:
            device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(device)
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        return rank, world_size, device
    # Fallback single-process
    if hasattr(torch, "npu") and torch.npu.is_available():
        device = torch.device("npu:0")
        torch.npu.set_device(device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return rank, world_size, device


def new_optimizer_config(cfg):
    return OptimizerConfig(optimizer=cfg.optim.optimizer,
                           base_lr=cfg.optim.base_lr,
                           weight_decay=cfg.optim.weight_decay,
                           momentum=cfg.optim.momentum)


def new_scheduler_config(cfg):
    return ExtendedSchedulerConfig(
        scheduler=cfg.optim.scheduler,
        steps=cfg.optim.steps, lr_decay=cfg.optim.lr_decay,
        max_epoch=cfg.optim.max_epoch, reduce_factor=cfg.optim.reduce_factor,
        schedule_patience=cfg.optim.schedule_patience, min_lr=cfg.optim.min_lr,
        num_warmup_epochs=cfg.optim.num_warmup_epochs,
        train_mode=cfg.train.mode, eval_period=cfg.train.eval_period)


def run_loop_settings():
    """Create main loop execution settings based on the current cfg."""
    if len(cfg.run_multiple_splits) == 0:
        # 'multi-seed' run mode
        num_iterations = args.repeat
        seeds = [cfg.seed + x for x in range(num_iterations)]
        split_indices = [cfg.dataset.split_index] * num_iterations
        run_ids = seeds
    else:
        # 'multi-split' run mode
        if args.repeat != 1:
            raise NotImplementedError("Running multiple repeats of multiple "
                                      "splits in one run is not supported.")
        num_iterations = len(cfg.run_multiple_splits)
        seeds = [cfg.seed] * num_iterations
        split_indices = cfg.run_multiple_splits
        run_ids = split_indices
    return run_ids, seeds, split_indices


if __name__ == '__main__':
    # Load cmd line args
    args = parse_args()
    # Load config file
    set_cfg(cfg)
    load_cfg(cfg, args)
    print("gnn dropout: ", cfg.gnn.dropout)

    # Set Pytorch environment
    torch.set_num_threads(cfg.num_threads)

    # Initialize distributed and device
    rank, world_size, device = init_dist_and_device()
    cfg.accelerator = str(device)  # e.g., "npu:0"
    cfg.device = cfg.accelerator   # for GraphGym compatibility
    # Repeat for multiple experiment runs
    for run_id, seed, split_index in zip(*run_loop_settings()):
        # Set configurations for each run
        set_printing()
        cfg.dataset.split_index = split_index
        cfg.seed = seed
        cfg.run_id = run_id
        # Rank-shifted seeds for proper shuffling across ranks
        seed_everything(cfg.seed + rank)
        if cfg.pretrained.dir:
            cfg = load_pretrained_model_cfg(cfg)
        logging.info(f"[*] Run ID {run_id}: seed={cfg.seed}, "
                     f"split_index={cfg.dataset.split_index}")
        logging.info(f"    Starting now: {datetime.datetime.now()}")
        
        # Set machine learning pipeline
        loaders = create_loader()
        loggers = create_logger()
        model = create_model().to(device)
        if cfg.pretrained.dir:
            model = init_model_from_pretrained(
                model, cfg.pretrained.dir, cfg.pretrained.freeze_main,
                cfg.pretrained.reset_prediction_head, seed=cfg.seed
            )
            model = model.to(device)

        # Wrap with DDP if distributed
        if dist.is_available() and dist.is_initialized():
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[device.index] if device.type in ("npu", "cuda") else None,
                output_device=device.index if device.type in ("npu", "cuda") else None,
                find_unused_parameters=False,
            )

        # Replace training loader with DistributedSampler in distributed mode
        if dist.is_available() and dist.is_initialized():
            try:
                from torch.utils.data.distributed import DistributedSampler
                from torch_geometric.loader.dataloader import DataLoader as PyGDataLoader
                train_dl = loaders[0]
                loaders[0] = PyGDataLoader(
                    train_dl.dataset,
                    batch_size=train_dl.batch_size,
                    shuffle=False,
                    num_workers=train_dl.num_workers,
                    pin_memory=False,
                    sampler=DistributedSampler(
                        train_dl.dataset,
                        num_replicas=world_size,
                        rank=rank,
                        shuffle=True,
                        drop_last=True,
                    ),
                )
            except Exception as e:
                logging.warning(f"Failed to apply DistributedSampler: {e}")
        optimizer = create_optimizer(model.parameters(),
                                     new_optimizer_config(cfg))
        scheduler = create_scheduler(optimizer, new_scheduler_config(cfg))
        # Print model info
        logging.info(model)
        logging.info(cfg)
        cfg.params = params_count(model)
        logging.info('Num parameters: %s', cfg.params)
        # Start training
        if cfg.train.mode == 'standard':
            if cfg.wandb.use:
                logging.warning("[W] WandB logging is not supported with the "
                                "default train.mode, set it to `custom`")
            datamodule = GraphGymDataModule()
            train(model, datamodule, logger=True)
        else:
            train_dict[cfg.train.mode](loggers, loaders, model, optimizer,
                                       scheduler)
    logging.info(f"[*] All done: {datetime.datetime.now()}")
