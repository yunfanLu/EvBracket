from functools import partial
import numpy as np

class VoxelGridConfig:

    def __init__(self, channel, H, W, to_bin, scale):
        self.type = 'voxel_grid'
        self.channel = channel
        self.H = H
        self.W = W
        self.to_bin = to_bin
        self.scale = scale

class TemporalPyramidConfig:

    def __init__(self, H, W, pyramid_level, pyramid_moments, reduction_factor):
        self.type = 'temporal_pyramid_centered'
        self.H = H
        self.W = W
        self.pyramid_level = pyramid_level
        self.pyramid_moments = pyramid_moments
        self.reduction_factor = reduction_factor

class SelfEHDRIConfig:

    def __init__(self, H, W, bins=13):
        self.type = 'self_ehdri'
        self.H = H
        self.W = W
        self.bins = bins

class EventRepresentationBuilder:

    def __init__(self, event_representation_config):
        self._cfg = event_representation_config
        if self._cfg.type == 'voxel_grid':
            self._builder = partial(self._voxel_grid, channel=self._cfg.channel, H=self._cfg.H, W=self._cfg.W, to_bin=self._cfg.to_bin, scale=self._cfg.scale)
        elif self._cfg.type == 'interval_voxel':
            if not isinstance(self._cfg.bins, (int, np.integer)) or self._cfg.bins < 1:
                raise ValueError('interval_voxel bins must be a positive integer')
            norm_mode = getattr(self._cfg, 'norm_mode', 'max')
            log_scale = getattr(self._cfg, 'log_scale', 8.0)
            if norm_mode not in ('max', 'log1p') or not np.isfinite(log_scale) or log_scale <= 0:
                raise ValueError('Expected max/log1p normalization and positive finite log_scale')
            self._builder = partial(self._interval_voxel, H=self._cfg.H, W=self._cfg.W, bins=self._cfg.bins, norm_mode=norm_mode, log_scale=log_scale, temporal_mode=getattr(self._cfg, 'temporal_mode', 'ordered'))
        elif self._cfg.type == 'self_ehdri':
            if not isinstance(self._cfg.bins, (int, np.integer)) or self._cfg.bins < 1:
                raise ValueError('Self-EHDRI bins must be a positive integer')
            self._builder = partial(self._self_ehdri, H=self._cfg.H, W=self._cfg.W, bins=self._cfg.bins)
        elif self._cfg.type == 'temporal_pyramid_centered':
            self._builder = partial(self._temporal_pyramid, H=self._cfg.H, W=self._cfg.W, pyramid_level=self._cfg.pyramid_level, pyramid_moments=self._cfg.pyramid_moments, reduction_factor=self._cfg.reduction_factor)
        elif self._cfg.type == 'zeros':
            self._builder = partial(self._zeros, channel=self._cfg.channel, H=self._cfg.H, W=self._cfg.W)
        elif self._cfg.type == 'empty':
            self._builder = lambda es: None
        else:
            raise NotImplementedError

    def __call__(self, es, *args, **kwargs):
        es = es[es[:, 0].argsort()]
        return self._builder(es, *args, **kwargs)

    def _interval_voxel(self, es, H, W, bins, *, start, end, norm_mode='max', log_scale=8.0, temporal_mode='ordered'):
        if start >= end or es.ndim != 2 or es.shape[1] != 4 or (not np.isfinite(es).all()):
            raise ValueError('Expected finite Nx4 events and start < end')
        if len(es) and ((es[:, 0] < start).any() or (es[:, 0] >= end).any()):
            raise ValueError('Events outside [start,end)')
        x, y, polarity = (es[:, 1], es[:, 2], es[:, 3])
        if ((x < 0) | (x >= W) | (y < 0) | (y >= H) | (x != np.floor(x)) | (y != np.floor(y))).any() or not np.isin(polarity, (0, 1)).all():
            raise ValueError('Invalid event coordinates/polarity')
        elapsed = (es[:, 0] - start).astype(np.float64)
        indices = np.minimum((elapsed * bins / (end - start)).astype(np.intp), bins - 1)
        counts = np.zeros((2 * bins, H, W), np.float32)
        np.add.at(counts, (2 * indices + (1 - polarity).astype(np.intp), y.astype(np.intp), x.astype(np.intp)), 1)
        if temporal_mode == 'collapse':
            pairs = counts.reshape(bins, 2, H, W)
            pairs[:] = pairs.mean(axis=0)
        elif temporal_mode == 'shuffle':
            rng = np.random.default_rng([int(start), int(end), 9527])
            counts = counts.reshape(bins, 2, H, W)[rng.permutation(bins)].reshape(counts.shape)
        elif temporal_mode != 'ordered':
            raise ValueError(f'Unknown interval temporal mode: {temporal_mode}')
        if norm_mode == 'log1p':
            return np.clip(np.log1p(counts) / np.log1p(log_scale), 0, 2).astype(np.float32)
        return counts / max(1.0, float(counts.max()))

    def _self_ehdri(self, es, H, W, bins, *, start, query, end):
        if not np.isfinite([start, query, end]).all() or not start <= query <= end or start >= end:
            raise ValueError('Self-EHDRI requires finite start <= query <= end and start < end')
        if es.ndim != 2 or es.shape[1] != 4 or (not np.isfinite(es).all()):
            raise ValueError('Self-EHDRI expects finite Nx4 events (t,x,y,p)')
        es = es[(es[:, 0] >= start) & (es[:, 0] < end)]
        t, x, y, p = es.T
        if ((x < 0) | (x >= W) | (y < 0) | (y >= H) | (x != np.floor(x)) | (y != np.floor(y))).any() or not np.isin(p, [0, 1]).all():
            raise ValueError('Self-EHDRI expects integer pixel coordinates within H,W and polarity 0/1')
        x, y, p = (x.astype(np.intp), y.astype(np.intp), p.astype(np.intp))
        relative = (t - start).astype(np.float64)
        query_offset = query - start
        bin_width = (end - start) / bins
        left = t < query
        groups = ((left, query_offset - relative, p), (~left, relative - query_offset, 1 - p), (np.ones(len(t), dtype=bool), relative, 1 - p))
        counts = np.zeros((3, 2 * bins, H, W), dtype=np.float32)
        for group, (mask, elapsed, polarity) in enumerate(groups):
            indices = np.floor(elapsed[mask] / bin_width).astype(np.intp)
            indices = np.minimum(indices, bins - 1)
            channels = 2 * indices + polarity[mask]
            np.add.at(counts[group], (channels, y[mask], x[mask]), 1)
        return counts

    def _temporal_pyramid_centered(self, es, H, W, pyramid_level, pyramid_moments, reduction_factor):
        temporal_pyramid = np.zeros(shape=[pyramid_level, pyramid_moments, H, W], dtype=np.float32)
        if es.shape[0] == 0:
            return temporal_pyramid
        es = es[es[:, 0].argsort()]
        t_s = es[:, 0].min()
        t_e = es[:, 0].max()
        during_time = t_e - t_s
        time_start_end_list = [[0, 1]]
        for i in range(pyramid_level):
            l, r = time_start_end_list[-1]
            during = r - l
            deta = (during - during / reduction_factor) / 2
            l = l + deta
            r = r - deta
            time_start_end_list.append([l, r])
        for i in range(pyramid_level):
            l, r = time_start_end_list[i]
            l = l * during_time + t_s
            r = r * during_time + t_s
            moment_during_time = r - l
            for j in range(pyramid_moments):
                m_t_l = l + moment_during_time * j / pyramid_moments
                m_t_r = l + moment_during_time * (j + 1) / pyramid_moments
                left_index = np.searchsorted(es[:, 0], m_t_l, side='left')
                right_index = np.searchsorted(es[:, 0], m_t_r, side='right')
                li, ri = (left_index, right_index)
                x, y, p = (es[li:ri, 1], es[li:ri, 2], es[li:ri, 3])
                x = x.astype(np.int32)
                y = y.astype(np.int32)
                temporal_pyramid[i, j] = self._render(x=x, y=y, p=p, shape=(H, W))
        return temporal_pyramid

    def _zeros(self, es, channel, H, W):
        voxel_grid = np.zeros((channel, H, W), dtype=np.float32)
        return voxel_grid

    def _voxel_grid(self, es, channel, H, W, to_bin, scale):
        voxel_grid = np.zeros((channel, H, W), dtype=np.float32)
        if es.shape[0] == 0:
            return voxel_grid
        es = es[es[:, 0].argsort()]
        t, x, y, p = (es[:, 0], es[:, 1], es[:, 2], es[:, 3])
        t_s = t.min()
        t_e = t.max()
        t_step = (t_e - t_s) / channel
        p = p * 2 - 1
        for i in range(channel):
            t_l = t_s + i * t_step
            t_r = t_s + (i + 1) * t_step
            t_l_i = np.searchsorted(t, t_l)
            t_r_i = np.searchsorted(t, t_r)
            x_i, y_i, p_i = (x[t_l_i:t_r_i], y[t_l_i:t_r_i], p[t_l_i:t_r_i])
            x_i = x_i.astype(np.int32)
            y_i = y_i.astype(np.int32)
            voxel_grid[i] = self._render(x=x_i, y=y_i, p=p_i, shape=(H, W), to_bin=to_bin, scale=scale)
        return voxel_grid

    def _render(self, x, y, p, shape, to_bin, scale):
        moments = np.zeros(shape=shape, dtype=np.float32)
        np.add.at(moments, (y, x), p)
        if scale > 1:
            moments = moments / scale
        if to_bin:
            moments[moments > 0] = 1
            moments[moments < 0] = -1
        return moments
