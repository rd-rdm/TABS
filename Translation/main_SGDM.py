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


from torch.optim import Optimizer

class AdamAsSGDMomentum(Optimizer):
    """
    自定义Adam优化器，修改参数更新公式
    """
    
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0, amsgrad=False, maximize=False):
        
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, maximize=maximize)
        super().__init__(params, defaults)
        

        
        # 自定义更新函数
        self.custom_update_fn = self._default_custom_update
    
    def _default_custom_update(self, param, exp_avg, exp_avg_sq, step_size, denom, unused=None):
        """默认自定义更新：原始Adam更新"""
        param.addcdiv_(exp_avg, denom, value=-step_size)
    
    @torch.no_grad()
    def step(self, closure=None):
        """重写step方法，修改参数更新公式"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        
        for group in self.param_groups:
            params_with_grad = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            max_exp_avg_sqs = []
            state_steps = []
            beta1, beta2 = group['betas']
            
            # 初始化参数组
            for p in group['params']:
                if p.grad is not None:
                    params_with_grad.append(p)
                    grads.append(p.grad)
                    
                    state = self.state[p]
                    if len(state) == 0:
                        state['step'] = torch.zeros((1,), dtype=torch.float, device=p.device)
                        state['exp_avg'] = torch.zeros_like(p)
                        state['exp_avg_sq'] = torch.zeros_like(p)
                        if group['amsgrad']:
                            state['max_exp_avg_sq'] = torch.zeros_like(p)
                    
                    exp_avgs.append(state['exp_avg'])
                    exp_avg_sqs.append(state['exp_avg_sq'])
                    
                    if group['amsgrad']:
                        max_exp_avg_sqs.append(state['max_exp_avg_sq'])
                    
                    state_steps.append(state['step'])
            
            # 执行自定义更新
            self._custom_adam_update(
                params_with_grad,
                grads,
                exp_avgs,
                exp_avg_sqs,
                max_exp_avg_sqs,
                state_steps,
                group
            )
        
        return loss
    
    def _custom_adam_update(self, params, grads, exp_avgs, exp_avg_sqs, 
                           max_exp_avg_sqs, state_steps, group):
        """自定义Adam更新逻辑"""
        amsgrad = group['amsgrad']
        beta1, beta2 = group['betas']
        lr = group['lr']
        weight_decay = group['weight_decay']
        eps = group['eps']
        maximize = group['maximize']
        
        for i, param in enumerate(params):
            grad = grads[i] if not maximize else -grads[i]
            exp_avg = exp_avgs[i]
            exp_avg_sq = exp_avg_sqs[i]
            step_t = state_steps[i]
            
            # 更新步数
            step_t += 1
            step = step_t.item()
            
            # 权重衰减
            if weight_decay != 0:
                grad = grad.add(param, alpha=weight_decay)
            
            # 更新一阶和二阶矩
            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            
            # 偏差校正
            bias_correction1 = 1 - beta1 ** step
            bias_correction2 = 1 - beta2 ** step
            
            
            bias_correction2_sqrt = 1
            
            if amsgrad:
                torch.maximum(max_exp_avg_sqs[i], exp_avg_sq, out=max_exp_avg_sqs[i])
                denom = (max_exp_avg_sqs[i].sqrt() / bias_correction2_sqrt).add_(eps)
            else:
                denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)



            # 使用自定义更新函数
            
            step_size =  lr
            self.custom_update_fn(param, exp_avg, exp_avg_sq, step_size, denom, step)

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
    
    # 使用 SGD 优化器
    # optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, momentum=0.98)
    # 使用Adam退化到SGDM的优化器
    optimizer = AdamAsSGDMomentum(
        model.parameters(), 
        lr=config.lr, 
        betas=(0.9, 0.999),  # 动量参数
        weight_decay=0  # 权重衰减
    )


    train(train_dataloader, dev_dataloader, model, model, criterion, optimizer)
    test(test_dataloader, model, criterion)



if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')
    run()
    # translate_example()