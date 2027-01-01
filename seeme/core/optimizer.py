import math
import torch.optim.lr_scheduler as lr_scheduler
from torch.optim import SGD, Adam, AdamW

class Optimizer:

    def __init__(self, config, model, total_steps=None):
        if config.NAME == 'Adam':
            self.optimizer = Adam(model.parameters(), lr=config.LR)
        elif config.NAME == 'AdamW':
            self.optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=getattr(config, 'WEIGHT_DECAY', 0.0001))
        elif config.NAME == 'SGD':
            self.optimizer = SGD(model.parameters(), lr=config.LR)
        else:
            raise ValueError(f'Unknown Optimizer config: {config}')
        self.step_scheduler = config.LR_SCHEDULER == 'step_cosine'
        if self.step_scheduler:
            warmup = int(getattr(config, 'WARMUP_STEPS', 1000))
            minimum = float(getattr(config, 'MIN_LR', 1e-06)) / config.LR
            if total_steps is None or total_steps <= warmup or warmup < 0 or (not 0 <= minimum <= 1):
                raise ValueError('step_cosine requires total_steps > warmup >= 0 and 0 <= MIN_LR <= LR')

            def factor(step):
                if step < warmup:
                    return (step + 1) / max(1, warmup)
                progress = min(1.0, (step - warmup) / (total_steps - warmup))
                return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2
            self.scheduler = lr_scheduler.LambdaLR(self.optimizer, factor)
        elif config.LR_SCHEDULER == 'multi_step':
            self.scheduler = lr_scheduler.MultiStepLR(self.optimizer, milestones=config.milestones, gamma=config.decay_gamma)
        elif config.LR_SCHEDULER == 'cosine':
            self.scheduler = lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.end_epoch, eta_min=1e-08)
        elif config.LR_SCHEDULER == 'cosine_w':
            self.scheduler = lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=10, T_mult=2, eta_min=1e-08)
        else:
            raise ValueError(f'Unknown Optimizer config: {config}')

    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']

    def step(self):
        self.optimizer.step()

    def zero_grad(self):
        self.optimizer.zero_grad()

    def lr_schedule(self):
        if not self.step_scheduler:
            self.scheduler.step()

    def batch_schedule(self):
        if self.step_scheduler:
            self.scheduler.step()

    @property
    def param_groups(self):
        return self.optimizer.param_groups
