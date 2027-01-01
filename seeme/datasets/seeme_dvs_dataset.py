from collections import Counter
from copy import copy
import json
import logging
from pathlib import Path
import random
import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset
from seeme.datasets.basic_batch import EVENT_GUIDED_MULTI_EXPOSURE_BATCH as B
from seeme.utils.event_representation_builder import EventRepresentationBuilder, VoxelGridConfig

def _png(path, gray=False):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f'Missing or unreadable PNG: {path}')
    if image.dtype != np.uint8 or (image.ndim != 2 if gray else image.ndim != 3 or image.shape[2] != 3):
        raise ValueError(f'Unexpected PNG shape/dtype at {path}: {image.shape} {image.dtype}')
    if gray:
        return image[None].astype(np.float32) / 255
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255

def _timestamp(path):
    return int(path.stem.split('_')[0])

def _fusion_mapping(scene, require_eligible=False, reference_only=False):
    mapping = {}
    with (scene / 'fusion/index.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get('status') != 'success':
                continue
            if require_eligible and (not record.get('quality', {}).get('multi_exposure_supervision_eligible', False)):
                continue
            sid = str(record['sample_id']).zfill(6)
            for source in record['sources']:
                if reference_only and source['video_name'] != record.get('reference_video'):
                    continue
                source_path = Path(source['path']).as_posix()
                score = (abs(source.get('relative_time_delta_us', 0)), int(record['frame_index']))
                if source_path not in mapping or score < mapping[source_path][0]:
                    info = dict(fusion_id=sid, reference_video=record.get('reference_video', ''), input_video=source['video_name'], alignment=source.get('alignment'), relative_time_delta_us=source.get('relative_time_delta_us'), source_path=source_path, input_grid='native_recording', supervision_grid='reference_video')
                    mapping[source_path] = (score, info)
    return {path: value[1] for path, value in mapping.items()}

class SeeMEDVSDataset(Dataset):

    def __init__(self, group_folder, input_video, in_frames=1, crop_h=None, crop_w=None, ev_rep_cfg=None, is_training=False, sample_step=1, event_window_frames=None, anchor_start=None, fusion_mapping=None, require_eligible=False, reference_only=False, common_window_frames=None, baseline_centers=False):
        self.group_folder = Path(group_folder)
        self.input_video = input_video
        if in_frames < 1 or in_frames % 2 != 1 or sample_step < 1:
            raise ValueError('in_frames must be a positive odd number; sample_step must be positive')
        if event_window_frames is not None and event_window_frames < 0:
            raise ValueError('event_window_frames must be nonnegative')
        if in_frames == 1 and event_window_frames is None:
            event_window_frames = 1
        folder = self.group_folder / input_video / 'frame_event'
        self.frames = sorted((p for p in folder.glob('*.png') if not p.stem.endswith('_vis')), key=_timestamp)
        if not self.frames:
            raise ValueError(f'No input frames: {folder}')
        probe = _png(self.frames[0])
        self.H, self.W = probe.shape[-2:]
        self.crop_h = self.H if crop_h is None else crop_h
        self.crop_w = self.W if crop_w is None else crop_w
        if not 0 < self.crop_h <= self.H or not 0 < self.crop_w <= self.W:
            raise ValueError(f'crop must fit input {self.H}x{self.W}')
        self.in_frames_count = in_frames
        if baseline_centers and (in_frames != 3 or ev_rep_cfg is None or ev_rep_cfg.type not in ('interval_voxel', 'voxel_grid') or (common_window_frames is not None)):
            raise ValueError('baseline_centers requires three interval-voxel or voxel-grid frames without a common window')
        common_window_requested = common_window_frames is not None
        common_window_frames = in_frames if common_window_frames is None else common_window_frames
        if common_window_frames < in_frames or common_window_frames % 2 != 1:
            raise ValueError('common_window_frames must be odd and >= in_frames')
        self.is_training = is_training
        self.erpcfg = copy(ev_rep_cfg) if ev_rep_cfg is not None else VoxelGridConfig(5, self.H, self.W, False, 1)
        self.erpcfg.H, self.erpcfg.W = (self.H, self.W)
        if self.erpcfg.type == 'interval_voxel' and (in_frames < 3 or event_window_frames not in (None, in_frames - 1)):
            raise ValueError('interval_voxel requires N>=3 and N-1 event intervals')
        if self.erpcfg.type == 'self_ehdri' and (in_frames != 1 or event_window_frames != 2 or self.erpcfg.bins != 13):
            raise ValueError('Self-EHDRI requires in_frames=1, event_window_frames=2 and bins=13')
        if self.erpcfg.type == 'self_ehdri' and (self.crop_h % 4 or self.crop_w % 4):
            raise ValueError('Self-EHDRI crop H and W must be multiples of 4')
        self.erbuilder = EventRepresentationBuilder(self.erpcfg)
        metadata = self.group_folder / 'exposure_state.json'
        exposures = json.loads(metadata.read_text()) if metadata.is_file() else {}
        self.exposure = exposures.get(input_video, {}).get('exposure_state', 'unknown')
        prefix = {'low-light': 'low', 'normal-light': 'normal', 'high-light': 'high'}.get(self.exposure, 'unknown')
        mapping = _fusion_mapping(self.group_folder, require_eligible, reference_only) if fusion_mapping is None else fusion_mapping
        self.mapping_policy = dict(require_eligible=require_eligible, reference_only=reference_only)
        self.items = []
        bias = in_frames // 2
        common_bias = 0 if baseline_centers else common_window_frames // 2
        start = common_bias if anchor_start is None else max(common_bias, anchor_start)
        for center in range(start, len(self.frames) - common_bias, sample_step):
            path = self.frames[center].relative_to(self.group_folder).as_posix()
            if path not in mapping:
                continue
            first, last = (max(0, center - bias), center + bias)
            if event_window_frames is None or baseline_centers:
                event_start, event_end = (first, last)
            else:
                event_start = center - event_window_frames // 2
                event_end = event_start + event_window_frames
            if last >= len(self.frames) or event_start < 0 or event_end >= len(self.frames):
                continue
            if not baseline_centers and (self.erpcfg.type == 'interval_voxel' or common_window_requested):
                common_events = [folder / f'{_timestamp(self.frames[j])}_{_timestamp(self.frames[j + 1])}.npy' for j in range(center - common_bias, center + common_bias)]
                if not all((p.is_file() for p in common_events)):
                    continue
            events = [folder / f'{_timestamp(self.frames[j])}_{_timestamp(self.frames[j + 1])}.npy' for j in range(event_start, event_end)]
            if baseline_centers and (not all((p.is_file() for p in events))):
                continue
            selection = dict(mapping[path], mapping_type=f'{prefix}-fusion')
            event_times = {}
            frame_window = self.frames[first:last + 1]
            if baseline_centers and center == 0:
                frame_window.insert(0, self.frames[0])
            if self.erpcfg.type == 'interval_voxel':
                times = [_timestamp(p) for p in frame_window]
                interval_valid = [a < b for a, b in zip(times, times[1:])]
                selection.update(event_representation='interval_voxel', frame_timestamps=times, event_interval_timestamps=[list(pair) for pair in zip(times, times[1:])], event_side_validity=list(map(list, zip([False] + interval_valid, interval_valid + [False]))), common_window_frames=common_window_frames, mapping_policy=self.mapping_policy)
            if self.erpcfg.type == 'self_ehdri':
                event_times = dict(start=_timestamp(self.frames[event_start]), query=_timestamp(self.frames[center]), end=_timestamp(self.frames[event_end]))
                selection.update(event_representation='self_ehdri', event_window=event_times)
            self.items.append(dict(center=center, frames=frame_window, events=events, fusion_id=selection['fusion_id'], supervision_info=selection, event_times=event_times))
        self.dataset_video_name = f'{self.group_folder.name}/{input_video}'

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        event_stream = []
        if self.erpcfg.type not in ('empty', 'zeros'):
            for path in item['events']:
                try:
                    array = np.load(path, allow_pickle=False)
                    if array.ndim != 2 or array.shape[1] != 4 or (not np.isfinite(array).all()):
                        raise ValueError('expected finite Nx4 events')
                    if len(array):
                        t, x, y, p = array.T
                        begin, end = map(int, path.stem.split('_'))
                        if ((x < 0) | (x >= self.W) | (y < 0) | (y >= self.H)).any():
                            raise ValueError('event coordinates outside input grid')
                        if not np.isin(p, [0, 1]).all() or (t < begin).any() or (t >= end).any():
                            raise ValueError('invalid event polarity or timestamp interval')
                    event_stream.append(array)
                except Exception as exc:
                    raise ValueError(f'Cannot read events {path}: {exc}') from exc
        stream = np.concatenate(event_stream) if event_stream else np.empty((0, 4), np.int64)
        if self.erpcfg.type == 'interval_voxel':
            intervals = [self.erbuilder(array, start=int(path.stem.split('_')[0]), end=int(path.stem.split('_')[1])) for path, array in zip(item['events'], event_stream)]
            if item['frames'][0] == item['frames'][1]:
                intervals.insert(0, np.zeros_like(intervals[0]))
            events = np.stack(intervals)
        elif self.erpcfg.type == 'empty':
            events = np.zeros((getattr(self.erpcfg, 'channel', 1), self.H, self.W), np.float32)
        else:
            events = self.erbuilder(stream, **item['event_times']).astype(np.float32)
        frames = np.stack([_png(path) for path in item['frames']])
        sid = item['fusion_id']
        fusion = self.group_folder / 'fusion'
        target = _png(fusion / f'{sid}-fuse.png')
        confidence = _png(fusion / f'{sid}-confidence.png', gray=True)
        for name, array in [('inputs', frames), ('fusion', target), ('confidence', confidence)]:
            if array.shape[-2:] != (self.H, self.W):
                raise ValueError(f'{name} grid mismatch for {self.dataset_video_name}/{sid}: {array.shape}')
        values = [torch.from_numpy(a) for a in (frames, events, target, confidence)]
        top = random.randint(0, self.H - self.crop_h) if self.is_training else 0
        left = random.randint(0, self.W - self.crop_w) if self.is_training else 0
        values = [v[..., top:top + self.crop_h, left:left + self.crop_w] for v in values]
        if self.is_training and random.random() < 0.5:
            values = [v.flip(-1) for v in values]
        if self.is_training and random.random() < 0.5:
            values = [v.flip(-2) for v in values]
        frames, events, target, confidence = values
        result = {B.LQI: frames, B.E: events, B.HQI: target, B.CONFIDENCE: confidence, B.FRAME_NUMBER: self.in_frames_count, B.LQET: self.exposure, B.VIDEO_NAME: self.dataset_video_name, B.FRAME_NAME: self.frames[item['center']].stem, B.FUSION_ID: sid, B.FUSION_DIRECTION: 'scene_fusion', B.SUPERVISION_INFO: json.dumps(item['supervision_info'], sort_keys=True)}
        result[B.HQI_PROMPT] = target.mean(dim=(0, 1, 2), keepdim=True)
        if self.erpcfg.type == 'interval_voxel':
            origin = _timestamp(self.frames[item['center']])
            result[B.FRAME_TIMES] = torch.tensor([(_timestamp(p) - origin) * 1e-06 for p in item['frames']], dtype=torch.float32)
        return result

def get_see600k_for_event_guided_simulate_multi_exposure_dataset_for_each_folder(group_folder, in_frames, crop_h, crop_w, ev_rep_cfg, is_training, sample_step, testing_anchor_start=None, event_window_frames=None, infer_exposure_state_from_brightness=False, require_eligible=False, reference_only=False, common_window_frames=None, baseline_centers=False):
    scene = Path(group_folder)
    mapping = _fusion_mapping(scene, require_eligible, reference_only)
    datasets = []
    for recording in sorted((p for p in scene.iterdir() if p.is_dir() and (p / 'frame_event').is_dir())):
        dataset = SeeMEDVSDataset(scene, recording.name, in_frames, crop_h, crop_w, ev_rep_cfg, is_training, sample_step, event_window_frames, None if is_training else testing_anchor_start, mapping, require_eligible, reference_only, common_window_frames, baseline_centers)
        if len(dataset):
            datasets.append(dataset)
    return datasets

def get_seeme_dvs_see600k_dataset(root, in_frames, crop_h, crop_w, ev_rep_cfg, sample_step, testing_anchor_start=None, event_window_frames=None, all_groups_as_testing=False, infer_exposure_state_from_brightness=False, test_sample_step=None, require_eligible=False, reference_only=False, common_window_frames=None, testing_only=False, baseline_centers=False):
    train, test = ([], [])
    for scene in sorted(Path(root).iterdir()):
        if not scene.is_dir() or not (scene / 'fusion/index.jsonl').is_file():
            continue
        is_test = all_groups_as_testing or scene.name in TESTING_GROUPS
        if testing_only and (not is_test):
            continue
        datasets = get_see600k_for_event_guided_simulate_multi_exposure_dataset_for_each_folder(scene, in_frames, crop_h, crop_w, ev_rep_cfg, not is_test, test_sample_step if is_test and test_sample_step is not None else sample_step, testing_anchor_start, event_window_frames, infer_exposure_state_from_brightness, require_eligible, reference_only, common_window_frames, baseline_centers)
        (test if is_test else train).extend(datasets)
    if baseline_centers:
        for split, streams in (('train', train), ('validation', test)):
            exposures = Counter()
            for stream in streams:
                exposures[stream.exposure] += len(stream)
            logging.info('SEE-600K %s: %d centre/fuse pairs, exposures=%s', split, sum(exposures.values()), dict(exposures))
    return (ConcatDataset(train) if train else [], ConcatDataset(test) if test else [])
TESTING_GROUPS = ['000-indoor_ceiling_table_light', '001-indoor_wall_displayboard_wood_luggage', '002-indoor_trophy_shelf_wall', '006-indoor_shot', '012-indoor', '018-indoor', '030-indoor', '042-indoor', '048-indoor', '054-indoor', '060-indoor', '065-indoor', '070-indoor', '074-indoor-ResolutionBoard', '075-indoor-ICLR', '100-outdoor', '106-outdoor', '112-outdoor', '118-outdoor', '124-outdoor', '130-outdoor', '136-outdoor', '142-outdoor', '148-outdoor', '154-outdoor', '160-outdoor', '166-outdoor', '173-outdoor', '184-outdoor', '189-outdoor', '194-outdoor', '200-outdoor', '206-outdoor', '212-outdoor', '217-outdoor', '222-outdoor', '225-outdoor']
