import json
import random
from types import SimpleNamespace
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data import ConcatDataset
from seeme.datasets.basic_batch import EVENT_GUIDED_MULTI_EXPOSURE_BATCH as B
from seeme.utils.event_representation_builder import EventRepresentationBuilder, VoxelGridConfig
EV_HEIGHT, EV_WIDTH = (612, 816)

def _flow_candidate(src, affine, packet, affine_image, affine_valid):
    h, w = src.shape[:2]
    if bool(packet['flow_off']):
        return (affine_image, affine_valid)
    inverse = packet['inverse']
    sw, sh = packet['estimate_size']
    scale = packet['scale']
    valid = packet['valid']
    if inverse.shape != (sh, sw, 2) or valid.shape != (sh, sw) or (not np.allclose(scale, [w / sw, h / sh])):
        raise ValueError('invalid residual shape or scale')
    offset = cv2.resize(inverse, (w, h)) * scale
    x = offset[..., 0] + np.arange(w, dtype=np.float32)
    y = offset[..., 1] + np.arange(h, dtype=np.float32)[:, None]
    b = cv2.invertAffineTransform(affine)
    mx = (b[0, 0] * x + b[0, 1] * y + b[0, 2]).astype(np.float32)
    my = (b[1, 0] * x + b[1, 1] * y + b[1, 2]).astype(np.float32)
    inside = (mx >= 0) & (my >= 0) & (mx <= w - 1) & (my <= h - 1)
    inside &= cv2.resize(valid, (w, h), interpolation=cv2.INTER_NEAREST) == 255
    return (cv2.remap(src, mx, my, cv2.INTER_LINEAR), inside)

def _structure(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    y = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype('float32')
    mu = cv2.GaussianBlur(y, (0, 0), 4)
    sd = np.sqrt(np.maximum(cv2.GaussianBlur(y * y, (0, 0), 4) - mu * mu, 0) + 16)
    return (y - mu) / sd

def _smooth(a):
    return cv2.blur(a, (25, 25))

def _normal_on_low_grid(normal, low, matrix, packet):
    height, width = low.shape[:2]
    size = (width, height)
    affine = cv2.warpAffine(normal, matrix, size)
    if bool(packet['flow_off']):
        return affine
    coverage = np.full(normal.shape[:2], 255, np.uint8)
    valid = cv2.warpAffine(coverage, matrix, size) == 255
    flow, flow_valid = _flow_candidate(normal, matrix, packet, affine, valid)
    reference = _structure(low)
    affine_error = _smooth(abs(reference - _structure(affine)))
    flow_error = _smooth(abs(reference - _structure(flow)))
    common = cv2.resize((valid & flow_valid).astype(np.float32), reference.shape[::-1], interpolation=cv2.INTER_AREA)
    reliable = (_smooth(common) > 0.999) & (_smooth(abs(reference)) > 0.22)
    prefer_flow = reliable & (flow_error + 0.035 < 0.85 * affine_error)
    use_flow = cv2.resize(prefer_flow.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool) & flow_valid
    affine[use_flow] = flow[use_flow]
    return affine

def _image(path, gray=False):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.shape != ((2448, 3264) if gray else (2448, 3264, 3)):
        raise ValueError(f'Invalid HVS APS image: {path}')
    return image

def _rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255

def _events(path):
    with np.load(path, allow_pickle=False) as packet:
        events = packet['events']
    if events.ndim != 2 or events.shape[1] != 4 or events.dtype.kind not in 'iu':
        raise ValueError(f'Expected integer (t,x,y,p): {path}')
    t, x, y, p = events.T
    begin, end = map(int, path.name.split('_')[:2])
    if ((t < begin) | (t >= end) | (x < 0) | (x >= EV_WIDTH) | (y < 0) | (y >= EV_HEIGHT) | ~np.isin(p, (-1, 1))).any():
        raise ValueError(f'Invalid event coordinates, time or polarity: {path}')
    events[:, 3] = p > 0
    return events

class SeeMEHVSDataset(Dataset):

    def __init__(self, group_folder, input_video, in_frames=1, crop_h=None, crop_w=None, is_training=False, sample_step=1, event_window_frames=None, anchor_start=None, event_representation_config=None, load_confidence=True):
        if input_video not in ('low', 'normal'):
            raise ValueError('input_video must be low or normal')
        if in_frames < 1 or in_frames % 2 == 0 or sample_step < 1:
            raise ValueError('Expected positive odd in_frames and positive sample_step')
        self.group = Path(group_folder)
        self.reg = self.group / 'registrate'
        self.exposure = input_video
        self.direction = 'normal_to_low' if input_video == 'low' else 'low_to_normal'
        self.load_confidence = load_confidence
        self.training = is_training
        self.crop_h = 2448 if crop_h is None else crop_h
        self.crop_w = 3264 if crop_w is None else crop_w
        if not (0 < self.crop_h <= 2448 and 0 < self.crop_w <= 3264):
            raise ValueError('Crop must fit the APS grid')
        self.in_frames_count = self.count = in_frames
        self.H, self.W = (EV_HEIGHT, EV_WIDTH)
        self.intervals = max(1, in_frames - 1) if event_window_frames is None else event_window_frames
        if self.intervals < 0:
            raise ValueError('Expected nonnegative event_window_frames')
        folder = self.group / input_video
        self.frames = sorted(folder.glob('*.png'), key=lambda p: int(p.name.split('_')[0]))
        self.timestamps = [int(p.name.split('_')[0]) for p in self.frames]
        self.events = {}
        for path in folder.glob('*_event.npz'):
            key = tuple(map(int, path.name.split('_')[:2]))
            if key in self.events:
                raise ValueError(f'Ambiguous event interval: {path}')
            self.events[key] = path
        positions = {p.name: i for i, p in enumerate(self.frames)}
        pairs = json.loads((self.reg / 'alignment.json').read_text(encoding='utf-8-sig'))['pairs']
        self.items = []
        for pair in pairs:
            center = positions[pair[input_video + '_file']]
            first = center - self.intervals // 2
            if center >= max(in_frames // 2, anchor_start or 0) and center + in_frames // 2 < len(self.frames) and (first >= 0) and (first + self.intervals < len(self.frames)):
                self.items.append(dict(center=center, pair=pair))
        self.items = self.items[::sample_step]
        cfg = SimpleNamespace(**event_representation_config, H=EV_HEIGHT, W=EV_WIDTH) if event_representation_config else VoxelGridConfig(5, EV_HEIGHT, EV_WIDTH, False, 1)
        self.event_type = cfg.type
        self.encoder = EventRepresentationBuilder(cfg)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        center, pair = (item['center'], item['pair'])
        sid = f"{pair['pair_index']:06d}"
        stem = f"{sid}-{self.direction}-low{pair['low_index']}-normal{pair['normal_index']}"
        top = random.randint(0, 2448 - self.crop_h) if self.training else 0
        left = random.randint(0, 3264 - self.crop_w) if self.training else 0
        crop = np.s_[top:top + self.crop_h, left:left + self.crop_w]
        fusion = self.reg / 'fusion'
        target = _rgb(_image(fusion / (stem + '.png'))[crop])
        start = center - self.count // 2
        frames = np.stack([_rgb(_image(p)[crop]) for p in self.frames[start:start + self.count]])
        first = center - self.intervals // 2
        times = self.timestamps[first:first + self.intervals + 1]
        paths = [] if self.event_type == 'zeros' else [self.events[key] for key in zip(times, times[1:])]
        streams = [_events(path) for path in paths]
        if self.event_type == 'interval_voxel':
            native = np.stack([self.encoder(stream, start=t0, end=t1) for stream, t0, t1 in zip(streams, times, times[1:])])
        else:
            stream = np.concatenate(streams) if streams else np.empty((0, 4), np.int64)
            timing = dict(start=times[0], query=self.timestamps[center], end=times[-1]) if self.event_type == 'self_ehdri' else {}
            native = self.encoder(stream, **timing)
        ys = np.arange(top, top + self.crop_h) // 4
        xs = np.arange(left, left + self.crop_w) // 4
        events = native[..., ys[:, None], xs]
        tensors = {k: torch.from_numpy(v) for k, v in ((B.LQI, frames), (B.E, events), (B.HQI, target))}
        if self.load_confidence:
            normal = _image(self.group / 'normal' / pair['normal_file'])
            if self.exposure == 'low':
                low = _image(self.frames[center])
                forward = np.asarray(pair['affine_low_to_normal_original'], float)
                matrix = cv2.invertAffineTransform(forward)
                with np.load(self.reg / 'flow_refine' / (stem + '-flow.npz')) as packet:
                    if tuple(packet['native_size']) != (3264, 2448) or not np.allclose(packet['affine'], forward) or self.direction + ':' not in str(packet['convention']):
                        raise ValueError(f'Flow metadata mismatch: {stem}')
                    normal = _normal_on_low_grid(normal, low, matrix, packet)
            mix = np.clip((normal[crop].max(axis=2).astype(np.float32) - 195) / 50, 0, 1)
            need = 1 - mix if self.exposure == 'low' else mix
            weight = _image(fusion / (stem + '-mask.png'), gray=True)[crop].astype(np.float32) / 255
            confidence = np.clip(1 - need + weight, 0, 1)[None]
            tensors[B.CONFIDENCE] = torch.from_numpy(confidence)
        if self.training:
            axes = [axis for axis in (-2, -1) if random.random() < 0.5]
            if axes:
                tensors = {k: v.flip(axes) for k, v in tensors.items()}
        tensors[B.HQI_PROMPT] = tensors[B.HQI].mean(dim=(0, 1, 2), keepdim=True)
        if self.event_type == 'interval_voxel':
            tensors[B.FRAME_TIMES] = torch.tensor([(t - self.timestamps[center]) * 1e-06 for t in times], dtype=torch.float32)
        info = dict(reference_video=self.exposure, low_file=pair['low_file'], normal_file=pair['normal_file'], fusion=stem, event_files=[p.name for p in paths], crop_top=top, crop_left=left)
        return {**tensors, B.FRAME_NUMBER: self.count, B.LQET: self.exposure, B.VIDEO_NAME: f'{self.group.name}/{self.exposure}', B.FRAME_NAME: self.frames[center].stem, B.FUSION_ID: sid, B.FUSION_DIRECTION: self.direction, B.SUPERVISION_INFO: json.dumps(info)}

def get_seeme_hvs_aplex_dataset(config, *, visualize=False):
    if set(config.train_groups) & set(config.val_groups):
        raise ValueError('HVS train_groups and val_groups must be disjoint')
    val_h = getattr(config, 'val_crop_h', config.crop_h)
    val_w = getattr(config, 'val_crop_w', config.crop_w)
    if visualize:
        val_h = getattr(config, 'vis_crop_h', val_h)
        val_w = getattr(config, 'vis_crop_w', val_w)

    def build(groups, training):
        dataset = ConcatDataset([SeeMEHVSDataset(Path(config.root) / group, exposure, in_frames=getattr(config, 'in_frames', 1), crop_h=config.crop_h if training else val_h, crop_w=config.crop_w if training else val_w, is_training=training, load_confidence=getattr(config, 'load_confidence', True), event_representation_config=getattr(config, 'event_representation_config', None), sample_step=config.sample_step, event_window_frames=getattr(config, 'event_window_frames', None)) for group in groups for exposure in config.exposures])
        if getattr(config, 'scene_memory', False):
            from seeme.datasets.evtone_history import with_history
            return with_history(dataset, mode=config.history_mode, steps=config.history_steps)
        return dataset
    return (build(config.train_groups, True), build(config.val_groups, False))
