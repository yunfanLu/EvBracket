import math
from absl.logging import info
from torch import nn
from torch.nn.modules.loss import _Loss
from seeme.datasets.basic_batch import EVENT_GUIDED_MULTI_EXPOSURE_BATCH as ELB
from seeme.losses.image_loss import GradientLoss, L1CharbonnierLoss

def get_single_loss(config):
    if config.NAME in ('l1_charbonnier_loss', 'evtone_global_loss', 'evtone_grid_loss', 'evtone_raw_loss'):
        return L1CharbonnierLoss()
    elif config.NAME == 'gradient_loss':
        return GradientLoss()
    else:
        raise ValueError(f'Unknown loss: {config.NAME}')

class EventGuideSimulateMultiExposureBatchLoss(_Loss):

    def __init__(self, configs):
        super(EventGuideSimulateMultiExposureBatchLoss, self).__init__()
        self.loss_or_regularization = configs.NAME.lower().split('_')[-1]
        self.pred_key = {'evtone_global_loss': ELB.TONE_GLOBAL, 'evtone_grid_loss': ELB.TONE_GRID, 'evtone_raw_loss': ELB.TONE_RAW}.get(configs.NAME, ELB.PRD)
        self.loss = get_single_loss(configs)
        self.use_confidence = getattr(configs, 'USE_CONFIDENCE', False)
        if self.use_confidence and configs.NAME != 'l1_charbonnier_loss':
            raise ValueError('USE_CONFIDENCE requires a supported pixel reconstruction loss')

    def forward(self, batch):
        if self.use_confidence:
            return self.loss(batch[ELB.HQI], batch[self.pred_key], batch[ELB.CONFIDENCE])
        if self.loss_or_regularization == 'loss':
            return self.loss(batch[ELB.HQI], batch[self.pred_key])
        raise ValueError(f'Unsupported loss mode: {self.loss_or_regularization}')

class MixedLoss(_Loss):

    def __init__(self, configs):
        super(MixedLoss, self).__init__()
        self.loss = []
        self.weight = []
        self.base_weight = []
        self.end_weight = []
        self.criterion = nn.ModuleList()
        for item in configs:
            self.loss.append(item.NAME)
            w = float(item.WEIGHT)
            w_end = getattr(item, 'WEIGHT_END', None)
            self.weight.append(w)
            self.base_weight.append(w)
            self.end_weight.append(None if w_end is None else float(w_end))
            self.criterion.append(EventGuideSimulateMultiExposureBatchLoss(item))
        info(f'Init Mixed Loss: {configs}')

    def set_progress(self, progress):
        p = min(max(float(progress), 0.0), 1.0)
        decay = 0.5 * (1.0 + math.cos(math.pi * p))
        for i, (w0, w1) in enumerate(zip(self.base_weight, self.end_weight)):
            if w1 is not None:
                self.weight[i] = w1 + (w0 - w1) * decay

    def forward(self, batch):
        name_to_loss = []
        total = 0
        for n, w, fun in zip(self.loss, self.weight, self.criterion):
            tmp = fun(batch)
            name_to_loss.append((n, tmp))
            total = total + tmp * w
        return (total, name_to_loss)
