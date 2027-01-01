import json
from pathlib import Path
import re
import cv2
import numpy as np
import torch
from absl import flags
from seeme.datasets.basic_batch import EVENT_GUIDED_MULTI_EXPOSURE_BATCH as B

def _safe(value):
    return re.sub('[^\\w.-]+', '_', str(value)) or 'unknown'

def _array(value):
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    if not np.isfinite(array).all():
        raise ValueError('non-finite visualization tensor')
    return array

def _rgb(value):
    return cv2.cvtColor(np.rint(np.clip(_array(value).transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

def _save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not write {path}')

class EventSimulateMultiExposureVisualizer:

    def __init__(self, visdir, tag='sample', vis_intermediate=False, prediction_only=True):
        path = Path(visdir)
        log_dir = flags.FLAGS['log_dir'].value if 'log_dir' in flags.FLAGS else ''
        self.folder = path if path.is_absolute() else Path(log_dir or '.') / path
        self.tag = _safe(tag)
        self.vis_intermediate = vis_intermediate
        self.prediction_only = prediction_only

    def __call__(self, batch):
        if batch[B.HQI].ndim != 4:
            raise ValueError('expected DataLoader HQI batch (B,3,H,W)')
        if B.PRD in batch and batch[B.PRD].shape != batch[B.HQI].shape:
            raise ValueError('expected prediction and HQI to have the same (B,3,H,W) shape')
        if self.prediction_only and B.PRD not in batch:
            raise ValueError('PREDICTION_ONLY requires B.PRD in the batch')
        outputs = []
        for i in range(batch[B.HQI].shape[0]):
            video, center = (batch[B.VIDEO_NAME][i], batch[B.FRAME_NAME][i])
            fusion_id = batch[B.FUSION_ID][i] if B.FUSION_ID in batch else 'unknown'
            direction = batch[B.FUSION_DIRECTION][i] if B.FUSION_DIRECTION in batch else 'fusion'
            parts = str(video).replace(chr(92), '/').split('/')
            recording = Path(*[_safe(p) for p in parts if p not in ('', '.', '..')])
            folder = self.folder / recording / f'{_safe(center)}__{_safe(direction)}__{_safe(fusion_id)}__{self.tag}'
            folder.mkdir(parents=True, exist_ok=True)
            if self.prediction_only:
                _save(folder / 'prediction.png', _rgb(batch[B.PRD][i]))
                outputs.append(folder)
                continue
            frames = _array(batch[B.LQI][i])
            if frames.ndim == 3 and frames.shape[0] % 3 == 0:
                frames = frames.reshape(-1, 3, *frames.shape[-2:])
            if frames.ndim != 4 or frames.shape[1] != 3:
                raise ValueError('expected LQI (N,3,H,W) or (3N,H,W)')
            inputs = []
            for j, frame in enumerate(frames):
                image = _rgb(frame)
                _save(folder / f'input-{j:02d}.png', image)
                inputs.append(image)
            event = _array(batch[B.E][i])
            if event.ndim < 3:
                raise ValueError('event representation must end in H,W')
            if torch.is_tensor(batch.get(B.FRAME_TIMES)) and event.ndim == 4:
                counts = event.reshape(event.shape[0], -1, 2, *event.shape[-2:])
                activities = (counts[:, :, 0] - counts[:, :, 1]).sum(axis=1)
                event_names = [f'events-interval-{j:02d}' for j in range(len(activities))]
            elif event.ndim == 4 and event.shape[:2] == (3, 26):
                counts = event.reshape(3, 13, 2, *event.shape[-2:])
                activities = (counts[:, :, 0] - counts[:, :, 1]).sum(axis=1)
                event_names = ['events-left', 'events-right', 'events-full']
            else:
                activities = [event.reshape(-1, *event.shape[-2:]).sum(axis=0)]
                event_names = ['events']
            event_tiles = []
            for name, activity in zip(event_names, activities):
                event_image = np.full((*activity.shape, 3), 255, np.uint8)
                event_image[activity > 0] = [255, 0, 0]
                event_image[activity < 0] = [0, 0, 255]
                _save(folder / f'{name}.jpg', event_image)
                event_tiles.append((f'{name} (+blue/-red)', event_image))
            target = _rgb(batch[B.HQI][i])
            _save(folder / 'supervision.jpg', target)
            prediction = None
            if B.PRD in batch:
                prediction = _rgb(batch[B.PRD][i])
                _save(folder / 'prediction.png', prediction)
            if torch.is_tensor(batch.get(B.TONE_RAW)):
                _save(folder / 'tone-raw.png', _rgb(batch[B.TONE_RAW][i]))
            if torch.is_tensor(batch.get(B.TONE_GLOBAL)):
                for key, name in ((B.TONE_GLOBAL, 'global'), (B.TONE_GRID, 'bilateral')):
                    _save(folder / f'tone-{name}.png', _rgb(batch[key][i]))
                np.save(folder / 'tone-curve.npy', _array(batch[B.TONE_CURVE][i]))
                for j, name in enumerate(('underexposed', 'saturated')):
                    _save(folder / f'{name}.png', np.uint8(255 * _array(batch[B.TONE_RELIABILITY][i, j])))
                if torch.is_tensor(batch.get(B.TONE_GUIDE)):
                    _save(folder / 'grid-guide.png', np.uint8(255 * _array(batch[B.TONE_GUIDE][i, 0])))
            if B.CONFIDENCE in batch:
                confidence = _array(batch[B.CONFIDENCE][i])
                if confidence.shape != (1, *target.shape[:2]) or (confidence < 0).any() or (confidence > 1).any():
                    raise ValueError('confidence must be (1,H,W), finite and within [0,1]')
                confidence_png = np.rint(confidence[0] * 255).astype(np.uint8)
                _save(folder / 'confidence.jpg', confidence_png)
            metadata = dict(recording=video, center_frame=center, fusion_id=fusion_id, fusion_direction=direction, input_frames=len(frames), exposure=batch[B.LQET][i] if B.LQET in batch else 'unknown')
            if torch.is_tensor(batch.get(B.TONE_BRIGHTNESS_TARGET)):
                metadata['brightness_target'] = float(batch[B.TONE_BRIGHTNESS_TARGET][i].item())
                metadata['brightness_prediction'] = float(batch[B.PRD][i].float().mean().item())
                if torch.is_tensor(batch.get(B.TONE_RAW)):
                    metadata['brightness_raw'] = float(batch[B.TONE_RAW][i].float().mean().item())
            if B.SUPERVISION_INFO in batch:
                metadata['supervision_info'] = json.loads(batch[B.SUPERVISION_INFO][i])
            (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
            tiles = [(f'input {j}', image) for j, image in enumerate(inputs)]
            if prediction is not None:
                tiles += [('prediction', prediction), ('center supervision', target)] + event_tiles
            else:
                tiles += event_tiles + [('center supervision', target)]
            if B.CONFIDENCE in batch:
                tiles.append(('confidence', cv2.cvtColor(confidence_png, cv2.COLOR_GRAY2BGR)))
            w, h = (min(346, target.shape[1]), min(260, target.shape[0]))
            panels = []
            for title, image in tiles:
                tile = np.zeros((h + 26, w, 3), np.uint8)
                tile[:h] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
                cv2.putText(tile, title, (4, h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                panels.append(tile)
            while len(panels) % 3:
                panels.append(np.zeros_like(panels[0]))
            grid = np.vstack([np.hstack(panels[j:j + 3]) for j in range(0, len(panels), 3)])
            header = np.zeros((84, grid.shape[1], 3), np.uint8)
            reference = metadata.get('supervision_info', {}).get('reference_video', 'unspecified')
            for j, line in enumerate([str(video), str(center), f'{direction} / {fusion_id}', f'Supervision reference: {reference}']):
                cv2.putText(header, line, (4, 17 + 20 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
            _save(folder / 'overview.jpg', np.vstack([header, grid]))
            outputs.append(folder)
        return outputs
EventLowLightBatchVisualizer = EventSimulateMultiExposureVisualizer
