import torch
from torch.nn.modules.loss import _Loss

class L1CharbonnierLoss(_Loss):

    def __init__(self):
        super(L1CharbonnierLoss, self).__init__()
        self.eps = 1e-06

    def forward(self, x, y, confidence=None):
        diff = torch.add(x, -y)
        diff_sq = diff * diff
        error = torch.sqrt(diff_sq + self.eps)
        return reduce_pixel_error(error, confidence)

def reduce_pixel_error(error, confidence):
    if confidence is None:
        return error.mean()
    weights = confidence.float()
    total = weights.sum()
    return (error.mean(dim=1, keepdim=True) * weights).sum() / total.masked_fill(total == 0, 1)

class GradientLoss(_Loss):

    def __init__(self):
        super(GradientLoss, self).__init__()

    def forward(self, i, j):
        b, c, h, w = i.shape
        idx = torch.abs(i[:, :, :, 1:] - i[:, :, :, :w - 1])
        idy = torch.abs(i[:, :, 1:, :] - i[:, :, :h - 1, :])
        jdx = torch.abs(j[:, :, :, 1:] - j[:, :, :, :w - 1])
        jdy = torch.abs(j[:, :, 1:, :] - j[:, :, :h - 1, :])
        loss = torch.mean(torch.abs(idx - jdx)) + torch.mean(torch.abs(idy - jdy))
        return loss
