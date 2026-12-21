import utils
import config
import logging
import numpy as np
import os

import torch
from torch.utils.data import DataLoader

from train import train, test, translate
from data_loader import MTDataset
from utils import english_tokenizer_load
from model import make_model, LabelSmoothing

def setup_seed(seed):
    import random
    import torch_npu
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch_npu.npu.manual_seed(seed)
    torch_npu.npu.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def run():
    utils.set_logger(config.log_path)
    setup_seed(config.seed)  # 设置随机种子
    
    train_dataset = MTDataset(config.train_data_path)
    dev_dataset = MTDataset(config.dev_data_path)
    test_dataset = MTDataset(config.test_data_path)

    logging.info("-------- Dataset Build! --------")
    train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=config.batch_size,
                                  collate_fn=train_dataset.collate_fn)
    dev_dataloader = DataLoader(dev_dataset, shuffle=False, batch_size=config.batch_size,
                                collate_fn=dev_dataset.collate_fn)
    test_dataloader = DataLoader(test_dataset, shuffle=False, batch_size=config.batch_size,
                                 collate_fn=test_dataset.collate_fn)

    logging.info("-------- Get Dataloader! --------")
    # 初始化模型
    model = make_model(config.src_vocab_size, config.tgt_vocab_size, config.n_layers,
                       config.d_model, config.d_ff, config.n_heads, config.dropout)
    
    # 使用NPU
    model = model.to(config.device)
    logging.info(f"Model moved to device: {config.device}")
    
        
    # 训练
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0, reduction='sum').to(config.device)

    # 使用 NAdamW 优化器
    optimizer = torch.optim.NAdam(model.parameters(), lr=config.lr, betas =(0.9,0.999), weight_decay=0.01, decoupled_weight_decay=True) # 启用解耦权重衰减
    
    train(train_dataloader, dev_dataloader, model, model, criterion, optimizer)
    test(test_dataloader, model, criterion)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')
    run()
    # translate_example()