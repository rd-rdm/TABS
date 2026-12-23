# 文件: ldm/optimizers/signsgd.py
import torch
from torch.optim.optimizer import Optimizer

class SignSGD(Optimizer):
    """Sign SGD optimizer.
    
    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining parameter groups
        lr (float, optional): learning rate (default: 1e-3)
        momentum (float, optional): momentum factor (default: 0)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
    """
    
    def __init__(self, params, lr=1e-3, momentum=0, weight_decay=0):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= momentum:
            raise ValueError("Invalid momentum value: {}".format(momentum))
        if not 0.0 <= weight_decay:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
            
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super(SignSGD, self).__init__(params, defaults)
    
    def step(self, closure=None):
        """Performs a single optimization step.
        
        Arguments:
            closure (callable, optional): A closure that reevaluates the model and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()
            
        for group in self.param_groups:
            weight_decay = group['weight_decay']
            momentum = group['momentum']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                    
                grad = p.grad.data
                if weight_decay != 0:
                    grad = grad.add(p.data, alpha=weight_decay)
                
                param_state = self.state[p]
                
                # State initialization
                if len(param_state) == 0:
                    param_state['momentum_buffer'] = torch.zeros_like(p.data)
                
                buf = param_state['momentum_buffer']
                
                # Apply momentum to the sign of gradients
                sign_grad = torch.sign(grad)
                buf.mul_(momentum).add_(sign_grad)
                
                # Update parameters using the sign
                if momentum > 0:
                    p.data.add_(buf, alpha=-group['lr'])
                else:
                    p.data.add_(sign_grad, alpha=-group['lr'])
        
        return loss
