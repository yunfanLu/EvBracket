import random
from functools import lru_cache
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset
from seeme.datasets.basic_batch import EVENT_GUIDED_MULTI_EXPOSURE_BATCH as B
HISTORY_DIMS = {'luma': 73, 'rgb_event': 89, 'rgb_event_v3': 143}

@lru_cache(maxsize=8192)
def frame_statistics(path):
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        raise ValueError(f'Unreadable history RGB frame: {path}')
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    y = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    idx = np.minimum((64 * np.log1p(255 * y) / np.log(256)).astype(int), 63) + 1
    idx[y == 0], idx[y >= 1] = (0, 65)
    hist = np.bincount(idx.ravel(), minlength=66) / y.size
    return np.concatenate((hist, np.quantile(y, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))).astype(np.float32)

@lru_cache(maxsize=16384)
def frame_rgb_statistics(path):
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        raise ValueError(f'Unreadable history RGB frame: {path}')
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    y = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    channels = (rgb[..., 0], rgb[..., 1], rgb[..., 2], y)
    hists, quants = ([], [])
    q_levels = [0.05, 0.25, 0.5, 0.75, 0.95]
    for ch in channels:
        idx = np.minimum((14 * np.log1p(255 * ch) / np.log(256)).astype(int), 13) + 1
        idx[ch == 0], idx[ch >= 1] = (0, 15)
        hists.append(np.bincount(idx.ravel(), minlength=16) / ch.size)
        quants.append(np.quantile(ch, q_levels))
    peak = rgb.max(axis=-1)
    clip = np.array([(peak <= 12 / 255).mean(), (peak >= 0.82).mean()], dtype=np.float32)
    return np.concatenate((*hists, *quants, clip)).astype(np.float32)

def _reduced_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_COLOR_4)
    if image is None:
        raise ValueError(f'Unreadable history RGB frame: {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255

def reexpose(rgb, gain):
    if torch.is_tensor(rgb):
        return torch.round((rgb * gain).clamp(0, 1) * 255) / 255
    return (np.round(np.clip(rgb * gain, 0, 1) * 255) / 255).astype(np.float32)

@lru_cache(maxsize=16384)
def frame_rgb_v3_statistics(path):
    return rgb_v3_statistics(_reduced_rgb(path))

def rgb_v3_statistics(rgb):
    y = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    channels = (rgb[..., 0], rgb[..., 1], rgb[..., 2], y)
    hists, quants = ([], [])
    q_levels = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    for ch in channels:
        idx = np.minimum((22 * np.log1p(255 * ch) / np.log(256)).astype(int), 21) + 1
        idx[ch == 0], idx[ch >= 1] = (0, 23)
        hists.append(np.bincount(idx.ravel(), minlength=24) / ch.size)
        quants.append(np.quantile(ch, q_levels))
    peak = rgb.max(axis=-1)
    clip = np.array([(peak <= 12 / 255).mean(), (peak >= 0.82).mean()], dtype=np.float32)
    log_rgb = np.log1p(255 * rgb) / np.log(256)
    spatial_2x2 = cv2.resize(log_rgb, (2, 2), interpolation=cv2.INTER_AREA).ravel().astype(np.float32)
    return np.concatenate((*hists, *quants, clip, spatial_2x2)).astype(np.float32)

def _frame_timestamp_us(path):
    try:
        return int(path.stem.split('_')[0])
    except ValueError:
        return None

@lru_cache(maxsize=16384)
def event_file_statistics(path, hw):
    if not path.is_file():
        return np.array([0.0, 0.0, 0.5], dtype=np.float32)
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as packet:
            arr = packet['events']
    else:
        arr = np.load(path, mmap_mode='r', allow_pickle=False)
    n = int(arr.shape[0]) if arr.ndim == 2 and arr.shape[1] == 4 else 0
    if n == 0:
        return np.array([1.0, 0.0, 0.5], dtype=np.float32)
    step = max(1, n // 512)
    pos_ratio = float((arr[::step, 3] > 0).mean())
    density = float(np.log1p(n / max(1, hw)))
    return np.array([1.0, density, pos_ratio], dtype=np.float32)

def _interval_event_path(stream, prev_frame, cur_frame):
    try:
        t0 = int(prev_frame.stem.split('_')[0])
        t1 = int(cur_frame.stem.split('_')[0])
    except ValueError:
        return None
    if hasattr(stream, 'events') and isinstance(stream.events, dict):
        return stream.events.get((t0, t1))
    return cur_frame.parent / f'{t0}_{t1}.npy'

class RecordingHistory(Dataset):

    def __init__(self, stream, mode='luma', steps=8, exposure_aug=None):
        if mode not in HISTORY_DIMS:
            raise ValueError(f'Unknown history mode: {mode}')
        if steps < 1:
            raise ValueError(f'history steps must be positive: {steps}')
        if exposure_aug and mode != 'rgb_event_v3':
            raise ValueError('exposure_aug supports the rgb_event_v3 history only')
        self.stream = stream
        self.mode = mode
        self.steps = steps
        self.feat_dim = HISTORY_DIMS[mode]
        self.exposure_aug = exposure_aug if exposure_aug and getattr(stream, 'is_training', False) else None

    def __len__(self):
        return len(self.stream)

    def __getitem__(self, index):
        batch = self.stream[index]
        gain = None
        aug = getattr(self, 'exposure_aug', None)
        if aug and random.random() < float(aug['prob']):
            gain = 2.0 ** random.uniform(float(aug['log2_min']), float(aug['log2_max']))
            batch[B.LQI] = reexpose(batch[B.LQI], gain)
        center = self.stream.items[index]['center']
        stop = max(0, center - self.stream.in_frames_count // 2)
        history = np.zeros((self.steps, 1 + self.feat_dim), np.float32)
        if stop:
            indices = np.linspace(0, stop - 1, min(self.steps, stop), dtype=int)
            hw = getattr(self.stream, 'H', 260) * getattr(self.stream, 'W', 346)
            t_center = _frame_timestamp_us(self.stream.frames[center]) if self.mode == 'rgb_event_v3' else None
            for row, frame in enumerate(indices):
                history[row, 0] = 1
                if self.mode == 'luma':
                    history[row, 1:] = frame_statistics(self.stream.frames[frame])
                elif self.mode == 'rgb_event':
                    rgb_stats = frame_rgb_statistics(self.stream.frames[frame])
                    ev_path = _interval_event_path(self.stream, self.stream.frames[frame - 1], self.stream.frames[frame]) if frame > 0 else None
                    ev_stats = event_file_statistics(ev_path, hw) if ev_path is not None else np.array([0.0, 0.0, 0.5], dtype=np.float32)
                    history[row, 1:] = np.concatenate((rgb_stats, ev_stats))
                else:
                    path = self.stream.frames[frame]
                    rgb_stats = frame_rgb_v3_statistics(path) if gain is None else rgb_v3_statistics(reexpose(_reduced_rgb(path), gain))
                    ev_path = _interval_event_path(self.stream, self.stream.frames[frame - 1], self.stream.frames[frame]) if frame > 0 else None
                    ev_stats = event_file_statistics(ev_path, hw) if ev_path is not None else np.array([0.0, 0.0, 0.5], dtype=np.float32)
                    t_frame = _frame_timestamp_us(self.stream.frames[frame])
                    if t_center is not None and t_frame is not None:
                        dt_sec = max(0.0, (t_center - t_frame) * 1e-06)
                    else:
                        dt_sec = (center - frame) * 0.04
                    time_stats = np.array([np.log1p(dt_sec), frame / max(1, stop)], dtype=np.float32)
                    history[row, 1:] = np.concatenate((rgb_stats, ev_stats, time_stats))
        batch[B.TONE_HISTORY] = torch.from_numpy(history)
        return batch

def with_history(dataset, mode='luma', steps=8, exposure_aug=None):
    return ConcatDataset([RecordingHistory(stream, mode=mode, steps=steps, exposure_aug=exposure_aug) for stream in dataset.datasets]) if len(dataset) else dataset
