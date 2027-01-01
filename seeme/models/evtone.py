import math
import torch
from torch import nn
from torch.nn import functional as F
from seeme.datasets.basic_batch import EVENT_GUIDED_MULTI_EXPOSURE_BATCH as B
from seeme.datasets.evtone_history import HISTORY_DIMS

def zero_output(module):
    nn.init.zeros_(module.weight)
    nn.init.zeros_(module.bias)
    return module

def luminance(rgb):
    return (rgb * rgb.new_tensor([0.2126, 0.7152, 0.0722]).view(3, 1, 1)).sum(-3, keepdim=True)

def signed_log1p(x):
    return x.sign() * x.abs().log1p()

def srgb_to_linear(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp_min(0.04045) + 0.055) / 1.055).pow(2.4))

def linear_to_srgb(x):
    x = x.clamp_min(0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(0.0031308).pow(1 / 2.4) - 0.055)

def apply_learnable_gamma(image, gamma):
    eps = 0.0001
    x = image.clamp(0, 1)
    num = (x + eps).pow(gamma) - eps ** gamma
    den = (1.0 + eps) ** gamma - eps ** gamma
    return num / den

def drop_residual(x, prob, training):
    if prob <= 0 or not training:
        return x
    keep = 1.0 - prob
    mask = x.new_empty((x.shape[0], 1, 1, 1)).bernoulli_(keep) / keep
    return x * mask

def correct_brightness(raw, target, max_adjustment=0.9, eps=1e-06):
    x = raw.float().relu()
    peak = x.amax(1, keepdim=True)
    x = x / peak.clamp_min(1)
    headroom = 1 - peak.clamp_max(1)
    mean = x.mean((1, 2, 3), keepdim=True)
    capacity = (x * headroom).mean((1, 2, 3), keepdim=True)
    gain = ((target - mean) / capacity.clamp_min(eps)).clamp(-max_adjustment, max_adjustment)
    adjusted = (mean + gain * capacity).clamp(0, 1)
    lift = ((target - adjusted) / (1 - adjusted).clamp_min(eps)).clamp(0, 1)
    darken = ((adjusted - target) / adjusted.clamp_min(eps)).clamp(0, 1)
    scale = 1 - lift - darken
    scale = torch.where((target == 0) | (target == 1), 0.0, scale)
    lift = torch.where(target == 1, 1.0, lift)
    return (x * (1 + gain * headroom) * scale + lift).clamp(0, 1).to(raw.dtype)

def sample_statistics(x, size):
    if size is None:
        return x
    for axis, limit in zip((-2, -1), size):
        length = x.shape[axis]
        if length > limit:
            indices = (2 * torch.arange(limit, device=x.device) + 1) * length // (2 * limit)
            x = x.index_select(axis, indices)
    return x

def interpolate_curve(x, values, knots, uniform=False):
    if uniform:
        idx = (x.float() * (len(knots) - 1)).long().clamp(0, len(knots) - 2)
        idx = idx + (x >= knots[idx + 1]).long() - (x < knots[idx]).long()
        idx = idx.clamp(0, len(knots) - 2)
    else:
        idx = torch.searchsorted(knots, x.contiguous(), right=True).sub(1).clamp(0, len(knots) - 2)
    left = knots[idx]
    offset = (x - left) / (knots[idx + 1] - left)
    flat = idx.flatten(2)
    lo = values.gather(2, flat).reshape_as(x)
    hi = values.gather(2, flat + 1).reshape_as(x)
    return torch.lerp(lo, hi, offset)

class SceneTone(nn.Module):

    def __init__(self, mode, memory, tone_endpoints='fixed', linear_pedestal=False, tone_event_stats=False, history_dim=73, input_gamma_mode='default', spatial_tone_tokens=False, memory_agg='gru', fast_curve=False, stats_size=None, heads=True, tone_depth=2, memory_queries=4):
        super().__init__()
        if mode not in ('param_curve', 'curve'):
            raise ValueError(f'Unknown tone head {mode}')
        if tone_endpoints not in ('fixed', 'free'):
            raise ValueError(f'Unknown tone_endpoints {tone_endpoints}')
        if input_gamma_mode not in ('default', 'learnable'):
            raise ValueError(f'Unknown input_gamma_mode {input_gamma_mode}')
        if memory_agg not in ('gru', 'xattn'):
            raise ValueError(f'Unknown memory_agg {memory_agg}')
        self.mode = mode
        self.tone_endpoints = tone_endpoints
        self.linear_pedestal = linear_pedestal
        self.tone_event_stats = tone_event_stats
        self.input_gamma_mode = input_gamma_mode
        self.spatial_tone_tokens = spatial_tone_tokens
        self.memory_agg = memory_agg
        self.fast_curve = fast_curve and mode == 'param_curve'
        self.stats_size = stats_size
        knots = torch.linspace(0, 1, 32)
        if mode == 'curve':
            knots = torch.expm1(knots * math.log(256)) / 255
        self.register_buffer('knots', knots)
        self.bin_embedding = nn.Parameter(torch.randn(66, 64) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, 64))
        self.hist_proj = nn.Linear(8, 64)
        self.quant_proj = nn.Linear(16, 64)
        self.register_buffer('quantiles', torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))
        if spatial_tone_tokens:
            layers = []
            for cin, cout in zip((3, 16, 32), (16, 32, 64)):
                layers.extend([nn.Conv2d(cin, cout, 3, 2, 1), nn.GELU()])
            self.thumbnail = nn.Sequential(*layers)
            self.thumb_pos = nn.Parameter(torch.randn(1, 20, 64) * 0.02)
        else:
            layers = []
            for cin, cout in zip((3, 16, 32, 48), (16, 32, 48, 64)):
                layers.extend([nn.Conv2d(cin, cout, 3, 2, 1), nn.GELU()])
            self.thumbnail = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        if tone_event_stats:
            self.register_buffer('event_quantiles', torch.tensor([0.25, 0.5, 0.75, 0.9, 0.99]))
            self.event_stats_proj = nn.Linear(24, 64)
            if spatial_tone_tokens:
                ev_layers = []
                for cin, cout in zip((4, 16, 32), (16, 32, 64)):
                    ev_layers.extend([nn.Conv2d(cin, cout, 3, 2, 1), nn.GELU()])
                self.event_thumbnail = nn.Sequential(*ev_layers, nn.AdaptiveAvgPool2d((2, 2)))
                self.ev_thumb_pos = nn.Parameter(torch.randn(1, 4, 64) * 0.02)
            else:
                ev_layers = []
                for cin, cout in zip((4, 16, 32, 48), (16, 32, 48, 64)):
                    ev_layers.extend([nn.Conv2d(cin, cout, 3, 2, 1), nn.GELU()])
                self.event_thumbnail = nn.Sequential(*ev_layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.transformer = nn.Sequential(*[nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True, norm_first=True) for _ in range(tone_depth)])
        if heads:
            self.curve_logits = zero_output(nn.Linear(64, 3 * 31))
            if tone_endpoints == 'free':
                self.endpoint_logits = zero_output(nn.Linear(64, 3 * 3))
                self.register_buffer('endpoint_prior', torch.tensor([0.02, 0.96, 0.02]).log())
            if mode == 'param_curve':
                self.exposure = zero_output(nn.Linear(64, 7 if linear_pedestal else 4))
                if input_gamma_mode == 'learnable':
                    self.input_gamma_logit = nn.Parameter(torch.zeros(()))
        self.memory = memory
        if memory:
            if memory_agg == 'xattn':
                self.history_proj = nn.Sequential(nn.LayerNorm(history_dim), nn.Linear(history_dim, 64), nn.GELU(), nn.Linear(64, 64))
                self.history_gate = nn.Linear(128, 64)
                self.mem_queries = nn.Parameter(torch.randn(1, memory_queries, 64) * 0.02)
                self.mem_q_cond = nn.Linear(64, 64)
                self.empty_memory = nn.Parameter(torch.zeros(1, 1, 64))
                self.mem_norm_q = nn.LayerNorm(64)
                self.mem_norm_kv = nn.LayerNorm(64)
                self.mem_xattn = nn.MultiheadAttention(64, 4, batch_first=True)
                self.mem_out_norm = nn.LayerNorm(64)
            else:
                self.history_proj = nn.Linear(history_dim, 64)
                self.history_gate = nn.Linear(128, 64)

    def estimate(self, frames, history=None, events=None, prompt_embedding=None, polarity=None):
        token = self.encode(frames, history, events, prompt_embedding, polarity)
        b = token.shape[0]
        increments = (self.curve_logits(token).reshape(b, 3, 31) + self.knots.diff().log()).softmax(-1)
        curve = F.pad(increments.cumsum(-1), (1, 0))
        ends = (self.endpoint_logits(token).reshape(b, 3, 3) + self.endpoint_prior).softmax(-1)
        curve = ends[:, :, 0:1] + ends[:, :, 1:2] * curve
        exposure = self.exposure(token)
        return (token, curve, exposure)

    def encode(self, frames, history=None, events=None, prompt_embedding=None, polarity=None, extra_tokens=None):
        center = frames[:, frames.shape[1] // 2]
        frames = sample_statistics(frames, self.stats_size)
        b, n, _, h, w = frames.shape
        y = luminance(frames)
        rgb_y = torch.cat((frames, y), 2).transpose(1, 2).reshape(b, 4, -1)
        bins = (64 * torch.log1p(255 * rgb_y) / math.log(256)).long().clamp(0, 63) + 1
        bins = torch.where(rgb_y == 0, 0, torch.where(rgb_y >= 1, 65, bins))
        hist = frames.new_zeros(b, 4, 66).scatter_add_(2, bins, torch.ones_like(rgb_y)) / (n * h * w)
        hist_token = self.hist_proj(torch.cat((hist, hist.cumsum(2)), 1).transpose(1, 2)) + self.bin_embedding
        peak = frames.amax(2, keepdim=True)
        stats = torch.cat((torch.quantile(y.float().reshape(b, -1), self.quantiles.float(), dim=1).T, torch.quantile(peak.float().reshape(b, -1), self.quantiles.float(), dim=1).T, (peak <= 12 / 255).float().reshape(b, -1).mean(1, keepdim=True), (peak >= 0.82).float().reshape(b, -1).mean(1, keepdim=True)), 1).to(frames.dtype)
        quant_token = self.quant_proj(stats)
        thumb = F.interpolate(center, size=(32, 40), mode='area')
        thumb_in = torch.log1p(255 * thumb) / math.log(256)
        thumb_tokens = self.thumbnail(thumb_in).flatten(2).transpose(1, 2) + self.thumb_pos
        cls = self.cls.expand(b, -1, -1)
        if prompt_embedding is not None:
            cls = cls + prompt_embedding[:, None]
        tokens = [cls, hist_token, quant_token[:, None], thumb_tokens]
        if events is None:
            raise ValueError('tone_event_stats requires interval-voxel events')
        if polarity is None:
            polarity = events.unflatten(2, (-1, 2)).sum(2)
        polarity = sample_statistics(polarity, self.stats_size)
        total = polarity.sum(2).float().log1p()
        sdiff = signed_log1p((polarity[:, :, 0] - polarity[:, :, 1]).float())
        total_flat = total.flatten(2)
        ev_q = torch.quantile(total_flat, self.event_quantiles.float(), dim=-1).permute(1, 2, 0).flatten(1)
        pos_ratio = polarity[:, :, 0].float().sum((-2, -1)) / (polarity.float().sum((-3, -2, -1)) + 1e-06)
        ev_stats = torch.cat((total.mean((-2, -1)), total_flat.std(-1, unbiased=False), ev_q, (total > 0).float().mean((-2, -1)), (total > 0.5).float().mean((-2, -1)), sdiff.mean((-2, -1)), sdiff.abs().mean((-2, -1)), pos_ratio), 1).to(frames.dtype)
        ev_thumb = F.interpolate(torch.cat((total, sdiff), 1), size=(32, 40), mode='area').to(frames.dtype)
        tokens.append(self.event_stats_proj(ev_stats)[:, None])
        ev_tokens = self.event_thumbnail(ev_thumb).flatten(2).transpose(1, 2) + self.ev_thumb_pos
        tokens.append(ev_tokens)
        valid = history[:, :, 0] > 0.5
        proj = self.history_proj(history[:, :, 1:].to(frames.dtype))
        state = proj.new_zeros(b, 64)
        slots = []
        for idx_t in range(proj.shape[1]):
            prop = proj[:, idx_t]
            vmask = history[:, idx_t, :1].to(state.dtype)
            gate = self.history_gate(torch.cat((state, prop), 1)).sigmoid().to(state.dtype)
            state = torch.lerp(state, prop, gate * vmask)
            slots.append(prop + 0.5 * state)
        kv = torch.cat((torch.stack(slots, 1), self.empty_memory.expand(b, -1, -1).to(state.dtype)), 1)
        pad_mask = torch.cat((~valid, torch.zeros((b, 1), device=valid.device, dtype=torch.bool)), 1)
        q_in = self.mem_queries.expand(b, -1, -1).to(quant_token.dtype) + self.mem_q_cond(quant_token)[:, None]
        q_norm = self.mem_norm_q(q_in)
        kv_norm = self.mem_norm_kv(kv)
        with torch.autocast(device_type=frames.device.type, enabled=False):
            mem_out, mem_weights = self.mem_xattn(q_norm.float(), kv_norm.float(), kv_norm.float(), key_padding_mask=pad_mask, need_weights=False)
        mem_token = self.mem_out_norm(q_in + mem_out.to(q_in.dtype))
        tokens.append(mem_token)
        if extra_tokens is not None:
            tokens.extend(extra_tokens)
        seq = torch.cat(tokens, 1)
        return self.transformer(seq)[:, 0]

    def prepare_exposure(self, exposure):
        if exposure is None:
            return None
        gain = torch.exp2(6 * exposure[:, :3, None, None].tanh())
        white = 1 + F.softplus(exposure[:, 3:4, None, None])
        pedestal = F.softplus(exposure[:, 4:7, None, None] - 5.0)
        gamma = None
        with torch.autocast(device_type=exposure.device.type, enabled=False):
            gamma = torch.exp(0.8 * self.input_gamma_logit.float().tanh())
        return (gain, white, pedestal, gamma)

    def apply_tone(self, image, curve, exposure, prepared=None):
        if exposure is not None:
            gain, white, pedestal, gamma = self.prepare_exposure(exposure) if prepared is None else prepared
            with torch.autocast(device_type=image.device.type, enabled=False):
                lin = apply_learnable_gamma(image.float(), gamma).to(image.dtype)
            x = lin * gain
            if pedestal is not None:
                x = x + pedestal
            lum = luminance(x)
            x = x * (1 + lum / white.square()) / (1 + lum)
            x = x / x.amax(1, keepdim=True).clamp_min(1)
            image = linear_to_srgb(x)
        out = interpolate_curve(image.clamp(0, 1), curve, self.knots, True)
        return out

def clipped_event_statistics(center, polarity):
    peak = center.amax(1)
    activity = polarity.sum((1, 2)).float().log1p()
    contrast = signed_log1p((polarity[:, :, 0].sum(1) - polarity[:, :, 1].sum(1)).float()).abs()
    dark, saturated = (peak <= 12 / 255, peak >= 0.82)
    features = [activity.mean((1, 2))]
    for mask in (dark, ~(dark | saturated), saturated):
        mask = mask.float()
        count = mask.sum((1, 2)).clamp_min(1)
        features += [mask.mean((1, 2)), (activity * mask).sum((1, 2)) / count, (contrast * mask).sum((1, 2)) / count]
    return torch.stack(features, 1)

class AdaptiveBasisLUT3D(nn.Module):

    def __init__(self):
        super().__init__()
        self.bases = nn.Parameter(torch.zeros(4, 3, 17, 17, 17))
        self.weight_head = nn.Linear(64, 4)

    def make_lut(self, token):
        weights = self.weight_head(token).softmax(-1)
        with torch.autocast(device_type=token.device.type, enabled=False):
            lut = torch.einsum('bk,kcdhw->bcdhw', weights.float(), self.bases.float())
        return lut

    def forward(self, rgb, token, lut=None):
        if lut is None:
            lut = self.make_lut(token)
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            coords = (2.0 * rgb.float().clamp(0, 1) - 1.0).permute(0, 2, 3, 1)[:, None]
            delta = F.grid_sample(lut, coords, align_corners=True, padding_mode='border')[:, :, 0]
        return rgb + delta.to(rgb.dtype)

class EventNeighborAlign(nn.Module):

    def __init__(self, width, event_bins, head='original', shift_sum=False, temperature=1.0):
        super().__init__()
        self.head = head
        self.shift_sum = shift_sum
        self.temperature = temperature
        half = max(16, width // 2)
        self.nbr_enc = nn.Sequential(nn.Conv2d(3, half, 3, 2, 1), nn.GELU(), nn.Conv2d(half, width, 3, padding=1), nn.GELU())
        self.ev_enc = nn.Sequential(nn.Conv2d(2 * event_bins, half, 3, 2, 1), nn.GELU(), nn.Conv2d(half, half, 3, padding=1), nn.GELU())
        k_out = zero_output(nn.Conv2d(width, 9, 1))
        with torch.no_grad():
            k_out.bias[4] = 2.0
        if head == 'lightweight':
            self.kernel_head = nn.Sequential(nn.Conv2d(width * 2 + half, half, 1), nn.GELU(), nn.Conv2d(half, width, 3, padding=1), nn.GELU(), k_out)
        else:
            self.kernel_head = nn.Sequential(nn.Conv2d(width * 3 + half, width, 3, padding=1), nn.GELU(), k_out)
        self.gate_head = nn.Sequential(nn.Conv2d(width * 3 + half + 2, width, 1), nn.GELU(), nn.Conv2d(width, width, 1))
        self.fuse = zero_output(nn.Conv2d(width * 2, width, 1))

    def _align_one(self, center_feat, f_nbr, e_side, r_h2, side=None):
        b, c, h, w = center_feat.shape
        logits = self.kernel_head(torch.cat((center_feat, f_nbr, e_side), 1))
        weights = logits.softmax(1).to(f_nbr.dtype)
        padded = F.pad(f_nbr, (1, 1, 1, 1), mode='replicate')
        aligned = padded[:, :, :h, :w] * weights[:, :1]
        for k in range(1, 9):
            row, col = divmod(k, 3)
            patch = padded[:, :, row:row + h, col:col + w]
            aligned = torch.addcmul(aligned, patch, weights[:, k:k + 1])
        gate = self.gate_head(torch.cat((center_feat, aligned, (aligned - center_feat).abs(), e_side, r_h2), 1)).sigmoid()
        return gate * aligned

    def forward(self, center_feat, nbr_left, nbr_right, events, reliability, r_h2=None):
        h, w = center_feat.shape[-2:]
        f_left = self.nbr_enc(nbr_left)
        f_right = self.nbr_enc(nbr_right)
        e_left = self.ev_enc(events[:, 0])
        e_right = self.ev_enc(events[:, 1])
        if f_left.shape[-2:] != (h, w):
            f_left = F.interpolate(f_left, size=(h, w), mode='bilinear', align_corners=False)
            f_right = F.interpolate(f_right, size=(h, w), mode='bilinear', align_corners=False)
        if e_left.shape[-2:] != (h, w):
            e_left = F.interpolate(e_left, size=(h, w), mode='bilinear', align_corners=False)
            e_right = F.interpolate(e_right, size=(h, w), mode='bilinear', align_corners=False)
        if r_h2 is None:
            r_h2 = F.interpolate(reliability, size=(h, w), mode='area')
        aligned_l = self._align_one(center_feat, f_left, e_left, r_h2, side='left')
        aligned_r = self._align_one(center_feat, f_right, e_right, r_h2, side='right')
        return center_feat + self.fuse(torch.cat((aligned_l, aligned_r), 1))

class BilateralGrid(nn.Module):

    def __init__(self):
        super().__init__()
        self.event_summary = bool(True)
        self.encoder = nn.Sequential(nn.Conv2d(10, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 48, 3, 2, 1), nn.GELU(), nn.Conv2d(48, 48, 3, padding=1), nn.GELU())
        self.film = nn.Linear(64, 2 * 48)
        self.grid = zero_output(nn.Conv2d(48, 12 * 12, 3, padding=1))
        conv = nn.Conv2d(4, 1, 1)
        self.event_guide = zero_output(conv)
        self.register_buffer('knots', torch.linspace(0, 1, 16))
        self.guide_curves = nn.Parameter(torch.linspace(-1.0, 1.0, 16).expand(3, -1).clone())
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, center, global_rgb, events, token, reliability=None, polarity=None):
        b, _, h, w = center.shape
        if polarity is None:
            polarity = events.unflatten(2, (-1, 2)).sum(2)
        diff = polarity[:, :, 0] - polarity[:, :, 1]
        diff = signed_log1p(diff)
        summary = torch.stack((polarity.sum(2).log1p(), diff), 2).flatten(1, 2)
        enc_summary = summary
        inputs = (global_rgb, center, enc_summary)
        thumb = torch.cat([F.interpolate(t, size=(64, 80), mode='area') for t in inputs], 1)
        features = self.encoder(thumb)
        scale, shift = self.film(token)[:, :, None, None].chunk(2, 1)
        grid = self.grid(features * (1 + scale) + shift).reshape(b, 12, 12, 16, 20)
        guide_rgb = interpolate_curve(global_rgb.clamp(0, 1), self.guide_curves.expand(b, -1, -1), self.knots, True).sum(1, keepdim=True) + self.bias
        delta = self.event_guide(summary)
        if reliability is not None:
            delta = (0.1 + 0.9 * reliability.amax(1, keepdim=True)) * delta
        guide = (guide_rgb + delta).sigmoid()
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=center.device, dtype=grid.dtype), torch.linspace(-1, 1, w, device=center.device, dtype=grid.dtype), indexing='ij')

        def slice_grid(rows):
            rgb = global_rgb[:, :, rows]
            coords = torch.stack((xx[rows].expand(b, -1, -1), yy[rows].expand(b, -1, -1), (2 * guide[:, 0, rows] - 1).to(grid.dtype)), -1)
            affine = F.grid_sample(grid, coords[:, None], align_corners=True, padding_mode='border').reshape(b, 3, 4, rgb.shape[2], w)
            return rgb + (affine[:, :, :3] * rgb[:, None]).sum(2) + affine[:, :, 3]
        if 0 < 512 < h:
            return (torch.cat([slice_grid(slice(i, i + 512)) for i in range(0, h, 512)], 2), guide)
        return (slice_grid(slice(None)), guide)

class NAFBlock(nn.Module):

    def __init__(self, width, frequency=False, drop_path=0.0, freq_mode='static'):
        super().__init__()
        if freq_mode not in ('static', 'mlp'):
            raise ValueError(f'Unknown freq_mode {freq_mode}')
        self.drop_path = drop_path
        self.freq_mode = freq_mode
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.spatial = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.Conv2d(2 * width, 2 * width, 3, padding=1, groups=2 * width))
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width, 1))
        self.project = nn.Conv2d(width, width, 1)
        self.expand = nn.Conv2d(width, 2 * width, 1)
        self.reduce = nn.Conv2d(width, width, 1)
        self.beta = nn.Parameter(torch.zeros(width, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(width, 1, 1))
        self.spectrum = nn.Parameter(torch.ones(1, width, 8, 5)) if frequency and freq_mode == 'static' else None
        if frequency and freq_mode == 'mlp':
            hidden = max(16, width // 2)
            self.freq_mlp = nn.Sequential(nn.Conv2d(width, hidden, 1), nn.GELU(), zero_output(nn.Conv2d(hidden, width, 1)))
        else:
            self.freq_mlp = None

    def forward(self, x):
        z = self.norm1(x.movedim(1, -1)).movedim(-1, 1)
        a, b = self.spatial(z).chunk(2, 1)
        z = a * b
        x = x + drop_residual(self.beta * self.project(z * self.attention(z)), 0.1, self.training)
        z = self.norm2(x.movedim(1, -1)).movedim(-1, 1)
        a, b = self.expand(z).chunk(2, 1)
        z = a * b
        if self.freq_mlp is not None:
            with torch.autocast(device_type=z.device.type, enabled=False):
                freq = torch.fft.rfft2(z.float())
                amp = torch.sqrt(freq.real.square() + freq.imag.square() + 1e-06).log1p()
                scale = 1.0 + 0.5 * self.freq_mlp(amp).tanh()
                z = torch.fft.irfft2(freq * scale, s=z.shape[-2:]).to(z.dtype)
        return x + drop_residual(self.gamma * self.reduce(z), 0.1, self.training)

class LocalRestoration(nn.Module):

    def __init__(self):
        super().__init__()
        widths = [32, 64, 128, 192]
        stem_in = 8 + 0
        self.stem = nn.Conv2d(stem_in, 32, 3, padding=1)
        self.enc = nn.ModuleList((nn.Sequential(*[NAFBlock(c, drop_path=0.1) for _ in range(depth)]) for c, depth in zip(widths, (1, 1, 2))))
        self.down = nn.ModuleList((nn.Conv2d(a, b, 3, 2, 1) for a, b in zip(widths, widths[1:])))
        self.up = nn.ModuleList((nn.Conv2d(b, a, 1) for a, b in zip(widths, widths[1:])))
        self.dec = nn.ModuleList((nn.Sequential(*[NAFBlock(c, drop_path=0.1) for _ in range(2)]) for c in widths[:-1]))
        self.middle = nn.Sequential(*[NAFBlock(192, frequency=i % 2 == 1, drop_path=0.1, freq_mode='mlp') for i in range(4)])
        self.luma_head = zero_output(nn.Conv2d(32, 1, 3, padding=1))
        self.chroma_head = nn.Sequential(nn.Conv2d(32, 32, 5, padding=5 // 2, groups=32), nn.GELU(), zero_output(nn.Conv2d(32, 2, 1)))
        self.event_enc = nn.ModuleList((nn.Conv2d(a, b, 3, 1 if i == 0 else 2, 1) for i, (a, b) in enumerate(zip([4 * 8] + widths, widths[:-1]))))
        self.sft = nn.ModuleList((zero_output(nn.Conv2d(c, 2 * c, 1)) for c in widths[:-1]))
        self.gate = nn.ModuleList((nn.Conv2d(2 * c + 2, c, 1) for c in widths[:-1]))
        self.nbr_align = EventNeighborAlign(widths[1], 8, 'lightweight', True, 1.0)
        self.mid_film = zero_output(nn.Linear(64, 2 * widths[3]))
        self.dec_film = nn.ModuleList((zero_output(nn.Linear(64, 2 * c)) for c in widths[:-1]))

    def forward(self, inputs, reliability, events, token=None, neighbor_frames=None):
        x = self.stem(inputs)
        if events is not None:
            e = events.flatten(1, 2)
        skips = []
        for i, stage in enumerate(self.enc):
            if events is not None:
                e = F.gelu(self.event_enc[i](e))
                scale, bias = self.sft[i](e).chunk(2, 1)
                r = reliability if i == 0 else F.interpolate(reliability, size=x.shape[-2:], mode='area')
                gate = self.gate[i](torch.cat((x, e, r), 1)).sigmoid()
                injection = gate * (x * scale + bias)
                x = x + injection
            if i == 1:
                if neighbor_frames is None or events is None:
                    raise ValueError('align_neighbors requires neighbor_frames and events')
                x = self.nbr_align(x, neighbor_frames[0], neighbor_frames[1], events, reliability, r)
            x = stage(x)
            skips.append(x)
            x = self.down[i](x)
        if token is not None:
            scale, shift = self.mid_film(token)[:, :, None, None].chunk(2, 1)
            x = x * (1 + scale) + shift
        for i in (2, 1, 0):
            x = F.interpolate(self.up[i](x), size=skips[i].shape[-2:], mode='bilinear', align_corners=False)
            x = self.dec[i](x + skips[i])
            if token is not None:
                scale, shift = self.dec_film[i](token)[:, :, None, None].chunk(2, 1)
                x = x * (1 + scale) + shift
        dy = self.luma_head(x)
        dcb, dcr = self.chroma_head(x).chunk(2, 1)
        dr = dy + 1.5748 * dcr
        dg = dy - 0.1873 * dcb - 0.4681 * dcr
        db = dy + 1.8556 * dcb
        out = torch.cat((dr, dg, db), 1)
        return out

class EvTone(nn.Module):

    def __init__(self):
        super().__init__()
        self.tone = SceneTone('param_curve', True, tone_endpoints='free', linear_pedestal=True, tone_event_stats=True, history_dim=HISTORY_DIMS['rgb_event_v3'], input_gamma_mode='learnable', spatial_tone_tokens=True, memory_agg='xattn', fast_curve=True, stats_size=[256, 320], tone_depth=2, memory_queries=4)
        self.lut3d = AdaptiveBasisLUT3D()
        self.grid = BilateralGrid()
        self.local = LocalRestoration()
        self.prompt_proj = zero_output(nn.Linear(1, 64))

    def _prompt(self, batch, frames):
        n = frames.shape[0]
        value = None
        if not self.training:
            override = batch.get(B.BRIGHTNESS_PROMPT)
            if torch.is_tensor(override):
                value = override
        if value is None:
            value = batch.get(B.HQI_PROMPT)
        if not torch.is_tensor(value):
            return None
        if value.shape not in ((n,), (n, 1), (n, 1, 1, 1)):
            raise ValueError('brightness prompt requires one scalar per image: [N], [N,1] or [N,1,1,1]')
        return value.to(device=frames.device, dtype=torch.float32).reshape(n, 1, 1, 1).clamp(0, 1)

    def _apply_global_tone(self, image, curve, exposure, token, prepared=None, lut=None):
        out = self.tone.apply_tone(image, curve, exposure, prepared)
        out = self.lut3d(out, token, lut)
        return out

    def forward(self, batch):
        frames = batch[B.LQI]
        if frames.ndim != 5 or frames.shape[1:3] != (3, 3):
            raise ValueError('EvTone expects three RGB frames (B,3,3,H,W)')
        center = frames[:, 1]
        events = None
        events = batch[B.E]
        if events.shape != (len(center), 2, 2 * 8, *center.shape[-2:]):
            raise ValueError('EvTone expects two polarity-separated voxel intervals')
        history = batch[B.TONE_HISTORY]
        polarity = None
        polarity = events.unflatten(2, (-1, 2)).sum(2)
        prompt = self._prompt(batch, frames)
        embedding = None
        if prompt is not None:
            embedding = self.prompt_proj(2 * prompt.flatten(1) - 1)
        token, curve, exposure = self.tone.estimate(frames, history, events, embedding, polarity)
        prepared = self.tone.prepare_exposure(exposure)
        lut = self.lut3d.make_lut(token)
        global_rgb = self._apply_global_tone(center, curve, exposure, token, prepared, lut)
        peak = center.amax(1, keepdim=True)
        reliability = torch.cat((((12 / 255 - peak) / 0.02).sigmoid(), ((peak - 0.82) / 0.02).sigmoid()), 1)
        base = global_rgb
        base, batch[B.TONE_GUIDE] = self.grid(center, global_rgb, events, token, reliability, polarity)
        pred = base
        inputs = [base, center, reliability]
        neighbor_frames = None
        mapped = (self._apply_global_tone(frames[:, 0], curve, exposure, token, prepared, lut), self._apply_global_tone(frames[:, 2], curve, exposure, token, prepared, lut))
        neighbor_frames = mapped
        pred = base + self.local(torch.cat(inputs, 1), reliability, events, token=token, neighbor_frames=neighbor_frames)
        batch[B.TONE_RAW] = pred
        if prompt is not None:
            batch[B.TONE_BRIGHTNESS_TARGET] = prompt
            pred = correct_brightness(pred, prompt, 0.9, 1e-06)
        elif torch.is_tensor(batch.get(B.TONE_BRIGHTNESS_TARGET)):
            batch.pop(B.TONE_BRIGHTNESS_TARGET)
        batch.update({B.PRD: pred, B.TONE_GLOBAL: global_rgb, B.TONE_GRID: base, B.TONE_CURVE: curve, B.TONE_RELIABILITY: reliability})
        return batch
EvBracket = EvTone
