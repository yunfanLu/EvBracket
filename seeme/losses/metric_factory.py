import torch
from absl.logging import info
from torch import nn
from torch.nn.modules.loss import _Loss
from seeme.datasets.basic_batch import EVENT_GUIDED_MULTI_EXPOSURE_BATCH as ELB
from seeme.losses.psnr import PSNR, NormalizedPSNR
from seeme.losses.ssim import SSIM

class BrightnessMAE(nn.Module):

    def forward(self, prediction, target):
        mean = prediction.float().mean((1, 2, 3), keepdim=True)
        return (mean - target).abs().mean()

def get_single_metric(config):
    if config.NAME in ('Brightness-MAE', 'Raw-Brightness-MAE'):
        return BrightnessMAE()
    if config.NAME == 'PSNR':
        return PSNR()
    elif config.NAME == 'PSNR-Linear_N':
        return NormalizedPSNR('linear')
    elif config.NAME == 'PSNR-Gamma_N':
        return NormalizedPSNR('gamma')
    elif config.NAME == 'SSIM':
        return SSIM()
    else:
        raise ValueError(f'Unknown metric: {config.NAME}')

class EventGuideSimulateMultiExposureBatchMetric(_Loss):

    def __init__(self, configs):
        super(EventGuideSimulateMultiExposureBatchMetric, self).__init__()
        self.metric = get_single_metric(configs)
        self.pred_key = ELB.TONE_RAW if configs.NAME == 'Raw-Brightness-MAE' else ELB.PRD
        self.target_key = ELB.TONE_BRIGHTNESS_TARGET if isinstance(self.metric, BrightnessMAE) else ELB.HQI

    def forward(self, batch):
        return self.metric(batch[self.pred_key], batch[self.target_key])

class MixedMetric(nn.Module):

    def __init__(self, configs):
        super(MixedMetric, self).__init__()
        self.metric = []
        self.measures = nn.ModuleList()
        for config in configs:
            self.metric.append(config.NAME)
            self.measures.append(EventGuideSimulateMultiExposureBatchMetric(config))
        info(f'Init Mixed Metric: {configs}')

    def forward(self, batch):
        r = []
        for m, e in zip(self.metric, self.measures):
            r.append((m, e(batch)))
        return r
