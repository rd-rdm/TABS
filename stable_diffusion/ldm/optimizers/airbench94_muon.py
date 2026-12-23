"""
airbench94_muon.py
Runs in 2.59 seconds on a 400W NVIDIA A100 using torch==2.4.1
Attains 94.01 mean accuracy (n=200 trials)
Descends from https://github.com/tysam-code/hlb-CIFAR10/blob/main/main.py
"""

#############################################
#                  Setup                    #
#############################################
from math import ceil
import math
import torch
from torch import nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

# torch.backends.cudnn.benchmark = True

#############################################
#               Muon optimizer              #
#############################################

# @torch.compile
def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' \sim Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert len(G.shape) == 2
    a, b, c = (3.4445, -4.7750,  2.0315)
    X = G.bfloat16()
    X /= (X.norm() + eps) # ensure top singular value <= 1
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X

class BaseAirMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0, nesterov=False, weight_decay=0, 
                 beta1=0.9, beta2=0.999, eps=1e-8):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if nesterov and momentum <= 0:
            raise ValueError("Nesterov momentum requires a momentum")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"Invalid beta2 parameter: {beta2}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
            
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay,
                       beta1=beta1, beta2=beta2, eps=eps)
        super().__init__(params, defaults)
    
    def _apply_weight_decay(self, p, group):
        """应用权重衰减"""
        if group['weight_decay'] != 0:
            p.data.add_(p.data, alpha=-group['weight_decay'] * group['lr'])
    
    def _update_low_dim_param(self, p, g, group, state):
        """子类需要实现这个方法来处理低维参数"""
        raise NotImplementedError("Subclasses must implement _update_low_dim_param")
    
    def adjust_lr_for_muon(self, lr, param_shape):
        A, B = param_shape[:2]
        # We adjust the learning rate and weight decay based on the size of the parameter matrix
        # as describted in the paper
        adjusted_ratio = 0.2 * math.sqrt(max(A, B))
        adjusted_lr = lr * adjusted_ratio
        return adjusted_lr

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                
                state = self.state[p]
                
                # 应用权重衰减
                self._apply_weight_decay(p, group)
                
                # 判断参数维度
                if len(p.shape) < 2:
                    # 低维参数使用特定的更新方法
                    self._update_low_dim_param(p, g, group, state)
                else:
                    # 高维参数使用原始的air_Muon逻辑
                    if "momentum_buffer" not in state.keys():
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    g = g.add(buf, alpha=momentum) if group["nesterov"] else buf
                    
                    # 归一化权重 有可能出现NaN
                    # p.data.mul_(len(p.data)**0.5 / p.data.norm())
                    # 白化更新 
                    adjusted_lr = self.adjust_lr_for_muon(lr, g.reshape(len(g), -1).shape)
                    update = zeropower_via_newtonschulz5(g.reshape(len(g), -1)).view(g.shape)
                    p.data.add_(update, alpha=-adjusted_lr)


# 变种1: 低维参数使用SGDM
class air_Muon_SGDM(BaseAirMuon):
    def _update_low_dim_param(self, p, g, group, state):
        """使用SGDM更新低维参数"""
        momentum = group["momentum"]
        lr = group["lr"]
        
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(g)
        
        buf = state["momentum_buffer"]
        buf.mul_(momentum).add_(g)
        
        if group["nesterov"]:
            update = g.add(buf, alpha=momentum)
        else:
            update = buf
            
        p.data.add_(update, alpha=-lr)


# 变种2: 低维参数使用Adam
class air_Muon_Adam(BaseAirMuon):
    def _update_low_dim_param(self, p, g, group, state):
        """使用Adam更新低维参数"""
        beta1, beta2 = group["beta1"], group["beta2"]
        eps = group["eps"]
        lr = group["lr"]
        
        if "step" not in state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(g)
            state["exp_avg_sq"] = torch.zeros_like(g)
        
        exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
        state["step"] += 1
        
        # 指数移动平均
        exp_avg.mul_(beta1).add_(g, alpha=1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)
        
        # 偏差修正
        bias_correction1 = 1 - beta1 ** state["step"]
        bias_correction2 = 1 - beta2 ** state["step"]
        
        step_size = lr / bias_correction1
        bias_correction2_sqrt = (bias_correction2 ** 0.5)
        
        denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)
        p.data.addcdiv_(exp_avg, denom, value=-step_size)


# 变种3: 低维参数使用SignSGD
class air_Muon_SignSGD(BaseAirMuon):
    def _update_low_dim_param(self, p, g, group, state):
        """使用SignSGD更新低维参数"""
        lr = group["lr"]
        momentum = group["momentum"]
        
        if momentum > 0:
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g)
            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(g)
            g = buf
        
        # 使用梯度的符号
        update = torch.sign(g)
        p.data.add_(update, alpha=-lr)


# 变种4: 低维参数使用Signum
class air_Muon_Signum(BaseAirMuon):
    def _update_low_dim_param(self, p, g, group, state):
        """使用Signum更新低维参数"""
        lr = group["lr"]
        momentum = group["momentum"]
        
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(g)
        
        buf = state["momentum_buffer"]
        buf.mul_(momentum).add_(g)
        
        # Signum: 使用动量缓冲区的符号
        update = torch.sign(buf)
        p.data.add_(update, alpha=-lr)

# 使用示例
if __name__ == "__main__":
    # 创建一个简单的模型
    model = torch.nn.Sequential(
        torch.nn.Linear(10, 5),  # 2维参数：weight(5,10), bias(5,) - bias是1维
        torch.nn.ReLU(),
        torch.nn.Linear(5, 1)    # 2维参数：weight(1,5), bias(1,) - bias是1维
    )
    
    # 测试不同的优化器变种
    optimizers = [
        air_Muon_SGDM(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4),
        air_Muon_Adam(model.parameters(), lr=0.001, beta1=0.9, beta2=0.999, weight_decay=1e-4),
        air_Muon_SignSGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4),
        air_Muon_Signum(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    ]
    
    print("所有优化器变种创建成功！")
    print("- air_Muon_SGDM: 低维参数使用SGDM")
    print("- air_Muon_Adam: 低维参数使用Adam") 
    print("- air_Muon_SignSGD: 低维参数使用SignSGD")
    print("- air_Muon_Signum: 低维参数使用Signum")
    print("所有变种都支持权重衰减和原始的高维参数处理逻辑")
