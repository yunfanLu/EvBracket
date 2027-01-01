# EvBracket: Virtual Exposure Bracketing for Video via Events

**Official PyTorch implementation of "Virtual Exposure Bracketing for Video via Events".**

EvBracket is an event-guided video reconstruction model that performs controllable **virtual exposure bracketing**: from an ordinary input video and the co-recorded event stream, it renders the same scene under a requested exposure level, including low-light enhancement and high-light suppression, without recapturing the scene.

The model has **2.743M parameters** and costs **27.53 GFLOPs** for a `256 x 320` FP32 input crop. It combines three stages:

1. **Scene-adaptive global tone mapping** - a lightweight tone-curve head estimates exposure-aware global curves and tokens from the RGB frames, event voxels, and causal history.
2. **Event-guided bilateral-grid local correction** - an edge-aware bilateral grid applies spatially varying local adjustments anchored to event boundaries.
3. **Event-guided local detail restoration U-Net** - a compact restoration U-Net recovers fine texture, followed by a **parameter-free analytic brightness correction** that enforces the requested output brightness.

A scalar `BRIGHTNESS_PROMPT` in `[0, 1]` selects the virtual exposure; without it, evaluation falls back to the fused high-quality reference prompt.

## 1. Repository Structure

```text
EvBracket/
  options/
    evb_dvs.yaml
    evb_dvs.sh
    evb_hvs.yaml
    evb_hvs.sh
  seeme/
    main.py
    core/
    datasets/
    functions/
    losses/
    models/
    utils/
    visualize/
  .gitignore
  requirements.txt
  test_sample_inference.py
  README.md
PretrainedModels/                 # distributed as GitHub Release assets, not in git
  EvB-DVS/model_best.pth.tar
  EvB-HVS/model_best.pth.tar
  SampleData/
    EvB-DVS/                      # 14 bundled DVS samples
    EvB-HVS/                      # 4 bundled HVS samples
Dataset/                          # optional, user-provided full datasets
  EvB-DVS/
  EvB-HVS/
```

`PretrainedModels/` can be placed in either of two locations:

- inside the repository at `EvBracket/PretrainedModels/` (the layout after extracting a Release archive into the repo), or
- as a sibling directory at `../PretrainedModels/`.

The sample unit test checks the `PRETRAINED_ROOT` environment variable first, then `./PretrainedModels/`, then `../PretrainedModels/`.

## 2. Installation

Clone the repository and enter it (replace `<repository-url>` with the public repository address):

```bash
git clone <repository-url>
cd EvBracket
```

Use Python 3.10 or newer in a Linux or WSL bash environment. Install a PyTorch build that matches your CUDA driver, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency set covers PyYAML, PyTorch, absl-py, EasyDict, OpenCV, NumPy, and TensorBoard. TensorBoard is used for training logs; evaluation and visualization do not require an open TensorBoard server.

## 3. Pretrained Models and Bundled Sample Data

The two pretrained checkpoints and the bundled sample data are distributed as **GitHub Release assets** attached to this repository's **Releases** page; they are intentionally not tracked in git. The repository `.gitignore` already excludes `PretrainedModels/`, `Dataset/`, `logs/`, `vis/`, and `sample_outputs/`.

Download the `PretrainedModels` Release archive from the **Releases** page and extract it so that one of the following exists:

```text
./PretrainedModels/        # inside EvBracket/
../PretrainedModels/       # sibling of EvBracket/
```

The expected contents are:

| Path | Size  | SHA-256 |
| --- | ---: | --- |
| `PretrainedModels/EvB-DVS/model_best.pth.tar` | 44,571,183 bytes | `FB1ADB66426D004BF24039152DCE8710210C947E15EFB9E42F6F3FB99797E747` |
| `PretrainedModels/EvB-HVS/model_best.pth.tar` | 44,571,183 bytes | `27FF9448D91169E58C7EDA4D2579058C93D0D1DC6385200D1CB5AB1EDEC62F52` |

| Path | Size  |
| --- | ---: |
| `PretrainedModels/SampleData/EvB-DVS/` | 14 distinct scenes (7 low-light + 7 high-light; 7 indoor + 7 outdoor), 126 files, about 59.3 MiB |
| `PretrainedModels/SampleData/EvB-HVS/` | 4 scenes (`20/normal`, `24/normal`, `29/low`, `33/low`), 32 files, about 219.1 MiB |

Verify the checkpoints after extraction:

```bash
sha256sum PretrainedModels/EvB-DVS/model_best.pth.tar
sha256sum PretrainedModels/EvB-HVS/model_best.pth.tar
# or, for the sibling layout:
sha256sum ../PretrainedModels/EvB-DVS/model_best.pth.tar
sha256sum ../PretrainedModels/EvB-HVS/model_best.pth.tar
```

The checkpoint files contain ordinary PyTorch serialization records, model tensor keys, storage type tags, and generic device tags, together with the standard training-resume fields (`state_dict`, `ema`, `online_state_dict`, optimizer and scheduler state, selected validation score, and RNG state).

## 4. Quick Start: Sample Inference and Unit Test

After installing the requirements and extracting `PretrainedModels/`, run the self-contained unit test from this `EvBracket/` directory:

```bash
python -m unittest test_sample_inference.py -v
```

`python test_sample_inference.py -v` works as well. The script resolves `PRETRAINED_ROOT` from the environment, then checks `./PretrainedModels/` and `../PretrainedModels/`, and automatically uses CUDA when available or falls back to CPU. It loads all **18** bundled samples (**14 EvB-DVS + 4 EvB-HVS**), runs inference with the matching checkpoint, and asserts output shapes, finite values, the `[0, 1]` range, and metric thresholds.

To point at a non-default model directory explicitly:

```bash
PRETRAINED_ROOT=/path/to/PretrainedModels python -m unittest test_sample_inference.py -v
```

### Optional visual export of all 18 predictions

```bash
SAVE_SAMPLE_VIS_DIR=./sample_outputs python -m unittest test_sample_inference.py -v
```

For each sample the script writes `input.png`, `prediction.png`, and `gt.png` under `./sample_outputs/<benchmark>/<sample>_<fid>/`. The directory is created automatically; if `SAVE_SAMPLE_VIS_DIR` is unset, no images are written.

### Verified sample-test outputs

The values below come from PyTorch with CUDA on the standalone 3-frame triplets bundled with the release. DVS outputs are `256 x 320`; HVS uses the `1024 x 1024` top-left validation crop. Because each sample stores only the 3-frame triplet (`[t-1, t, t+1]`) and its two event intervals, causal history attends solely to the learned default slot, so these numbers are not interchangeable with the full-dataset results in Section 8. Across the 14 DVS samples, PSNR spans `18.25`-`44.46 dB` (mean `24.94 dB`) and SSIM spans `0.6195`-`0.9941` (mean `0.8224`).

EvB-DVS (14 samples, sorted by scene ID):

| Sample | Condition | FID | PSNR (dB) | SSIM |
| --- | --- | --- | ---: | ---: |
| `002-indoor_trophy_shelf_wall` | low-light, indoor | `000041` | 18.25 | 0.7594 |
| `012-indoor` | high-light, indoor | `000095` | 23.27 | 0.8996 |
| `042-indoor` | low-light, indoor | `000496` | 26.54 | 0.8643 |
| `048-indoor` | low-light, indoor | `000195` | 24.93 | 0.8736 |
| `060-indoor` | low-light, indoor | `000999` | 44.46 | 0.9941 |
| `065-indoor` | high-light, indoor | `001197` | 23.15 | 0.6195 |
| `070-indoor` | high-light, indoor | `000050` | 21.51 | 0.8793 |
| `142-outdoor` | high-light, outdoor | `000335` | 19.91 | 0.8194 |
| `154-outdoor` | high-light, outdoor | `000248` | 19.61 | 0.8088 |
| `160-outdoor` | high-light, outdoor | `000390` | 25.79 | 0.8375 |
| `200-outdoor` | low-light, outdoor | `000542` | 26.44 | 0.8841 |
| `206-outdoor` | low-light, outdoor | `000169` | 25.39 | 0.7931 |
| `212-outdoor` | high-light, outdoor | `000238` | 22.90 | 0.6247 |
| `217-outdoor` | low-light, outdoor | `000811` | 26.97 | 0.8560 |

The DVS test also overrides `BRIGHTNESS_PROMPT` with `0.35` and checks that the mean brightness of the prediction is `0.350000`, with error below `1e-4`.

EvB-HVS:

| Sample | Condition | FID | PSNR (dB) | SSIM |
| --- | --- | --- | ---: | ---: |
| `20/normal` | low_to_normal | `000240` | 28.16 | 0.9318 |
| `24/normal` | low_to_normal | `000070` | 65.68 | 1.0000 |
| `29/low` | normal_to_low | `000090` | 34.41 | 0.9590 |
| `33/low` | normal_to_low | `000290` | 38.19 | 0.9758 |

### Minimal programmatic sample inference

The following snippet mirrors `test_sample_inference.py` for one EvB-DVS sample batch and is directly runnable from this directory after installation. It resolves the model directory with the same search order as the unit test:

```python
import os
from pathlib import Path

import torch
import yaml
from easydict import EasyDict
from torch.utils.data import DataLoader

from seeme.datasets import get_dataset
from seeme.datasets.basic_batch import EVENT_GUIDED_MULTI_EXPOSURE_BATCH as B
from seeme.models import get_model

root = Path.cwd()
env_root = os.environ.get("PRETRAINED_ROOT")
if env_root:
    pretrained_root = Path(env_root)
elif (root / "PretrainedModels").is_dir():
    pretrained_root = root / "PretrainedModels"
else:
    pretrained_root = root.parent / "PretrainedModels"

with (root / "options" / "evb_dvs.yaml").open(encoding="utf-8") as stream:
    cfg = EasyDict(yaml.safe_load(stream))

cfg.DATASET.root = str(pretrained_root / "SampleData" / "EvB-DVS")
cfg.DATASET.sample_step = 1
cfg.DATASET.test_sample_step = 1
cfg.DATASET.testing_only = True

_, val_ds = get_dataset(cfg.DATASET)
batch = next(iter(DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch = {key: value.to(device) if torch.is_tensor(value) else value
         for key, value in batch.items()}

model = get_model(cfg.MODEL)
checkpoint = torch.load(pretrained_root / "EvB-DVS" / "model_best.pth.tar",
                        map_location="cpu", weights_only=False)
state_dict = checkpoint["state_dict"]
torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state_dict, "module.")
model.load_state_dict(state_dict, strict=True)
model.to(device).eval()

# Optional: request a custom virtual exposure brightness in [0, 1].
batch[B.BRIGHTNESS_PROMPT] = torch.full((1, 1, 1, 1), 0.35, device=device)

with torch.inference_mode():
    out = model(batch)

prediction = out[B.PRD]      # reconstructed image, shape (1, 3, 256, 320)
ground_truth = out[B.HQI]    # fused reference image
```

The same pattern applies to `SampleData/EvB-HVS`, but the 4 samples are constructed explicitly with `SeeMEHVSDataset` and wrapped by `with_history` before the `DataLoader`, exactly as implemented in `test_sample_inference.py`:

```python
from torch.utils.data import ConcatDataset
from seeme.datasets.evtone_history import with_history
from seeme.datasets.seeme_hvs_dataset import SeeMEHVSDataset

# For each group directory (20, 24, 29, 33) and each present exposure
# ("low" or "normal"), build one SeeMEHVSDataset with sample_step=1 using
# cfg.DATASET crop/event settings, then wrap the ConcatDataset with
# with_history(..., mode=cfg.DATASET.history_mode, steps=cfg.DATASET.history_steps).
```

`BRIGHTNESS_PROMPT` accepts tensor shapes `(N,)`, `(N, 1)`, or `(N, 1, 1, 1)` for a batch of `N` images; values outside `[0, 1]` are clamped. To render several virtual exposures from the same input, run the model repeatedly with different scalar values, such as `0.25`, `0.50`, and `0.75`. A custom batch must preserve the same tensor shapes and key names as defined in `seeme/datasets/basic_batch.py`.

## 5. Datasets

EvBracket is evaluated on two event-guided exposure benchmarks. Both are public; download and place them under `Dataset/` (or point `DATASET.root` in the corresponding YAML at your download location).

### 5.1 EvB-HVS (Hybrid Vision Sensor)

EvB-HVS provides synchronized high-resolution APS frames and events from a hybrid vision sensor at `3264 x 2448`, organized as **32 paired groups** with low-light and normal-light recordings, alignment metadata, and fused supervision.

- Download (Hugging Face): `https://huggingface.co/datasets/yunfanlu/EvB-HVS`

Expected layout:

```text
Dataset/EvB-HVS/
  <NN>/
    low/
      <timestamp>_<index:010d>.png
      <timestamp>_<timestamp>_event.npz
    normal/
      <timestamp>_<index:010d>.png
      <timestamp>_<timestamp>_event.npz
    registrate/
      alignment.json
      fusion/
        <pair-id>-normal_to_low-low<i>-normal<j>.png
        <pair-id>-normal_to_low-low<i>-normal<j>-mask.png
        <pair-id>-low_to_normal-low<i>-normal<j>.png
        <pair-id>-low_to_normal-low<i>-normal<j>-mask.png
      flow_refine/
        <pair-id>-<direction>-low<i>-normal<j>-flow.npz
```

Released split:

```yaml
train_groups: ["00", "01", "02", "04", "05", "06", "08", "09", "10", "12", "13", "14", "17", "18", "19", "21", "22", "23", "25", "27", "28", "30", "31", "32"]
val_groups: ["03", "07", "11", "16", "20", "24", "29", "33"]
```

- Event files contain the `events` array with integer columns `(t, x, y, p)`. Raw HVS polarity is `-1` or `1`; the loader converts positive polarity to `1` and negative polarity to `0` for the shared voxel encoder.
- The native event grid is `816 x 612`. Each event cell covers a `4 x 4` APS-pixel block.
- `registrate/alignment.json` contains a `pairs` list. Each pair includes `low_file`, `normal_file`, `pair_index`, `low_index`, `normal_index`, and `affine_low_to_normal_original`.
- Fused targets and masks are read from `registrate/fusion/`. The optional `flow_refine/` packet is used by the confidence-aware geometry path.
- Training and validation use `1024 x 1024` crops; visualization uses the native `3264 x 2448` resolution.

### 5.2 EvB-DVS (Dynamic Vision Sensor)

EvB-DVS is captured with a dynamic vision sensor at `346 x 260` and is built from the public **SEE-600K** large-scale event-video dataset. SEE-600K supplies the synchronized RGB frames and events; the synthesized multi-exposure EvB-DVS release adds the exposure states, fused multi-exposure supervision, and index metadata used by this repository.

- Original SEE-600K dataset (Hugging Face): `https://huggingface.co/datasets/yunfanlu/SEE-600K`
- Synthesized multi-exposure EvB-DVS data (ModelScope): `https://www.modelscope.cn/datasets/yunfanlu913/SEE-600K-MultiExposure`

Expected layout:

```text
Dataset/EvB-DVS/
  <scene>/
    exposure_state.json
    fusion/
      index.jsonl
      <sample-id>-fuse.png
      <sample-id>-confidence.png
    <recording>/
      frame_event/
        <timestamp>.png
        <timestamp>_<timestamp>.npy
```

- `<sample-id>` is a zero-padded six-digit identifier, such as `000149`.
- Input frames are RGB PNG files. Files whose stem ends with `_vis` are ignored.
- Event files are NumPy arrays of shape `(N, 4)`. Each row is `(t, x, y, p)`; `t` lies in the interval named by the two timestamp bounds, and polarity values are `0` or `1`.
- `fusion/index.jsonl` is the authoritative mapping from a center input frame to its fused supervision and source metadata.
- `exposure_state.json` supplies the low-light, normal-light, or high-light exposure label when available.

The fixed held-out scene list in the dataset adapter is:

```text
000-indoor_ceiling_table_light
001-indoor_wall_displayboard_wood_luggage
002-indoor_trophy_shelf_wall
006-indoor_shot
012-indoor
018-indoor
030-indoor
042-indoor
048-indoor
054-indoor
060-indoor
065-indoor
070-indoor
074-indoor-ResolutionBoard
075-indoor-ICLR
100-outdoor
106-outdoor
112-outdoor
118-outdoor
124-outdoor
130-outdoor
136-outdoor
142-outdoor
148-outdoor
154-outdoor
160-outdoor
166-outdoor
173-outdoor
184-outdoor
189-outdoor
194-outdoor
200-outdoor
206-outdoor
212-outdoor
217-outdoor
222-outdoor
225-outdoor
```

All other eligible scenes are used by the training split. The DVS configuration uses three RGB frames, the two event intervals between them, eight voxel bins per polarity, and `256 x 320` training/evaluation crops.

## 6. Training, Evaluation, and Visualization

All commands must be run from this `EvBracket/` directory.

```bash
# DVS: metrics on the held-out split
CUDA_VISIBLE_DEVICES=0 PYTHON_BIN=python bash options/evb_dvs.sh test

# DVS: save visual predictions
CUDA_VISIBLE_DEVICES=0 PYTHON_BIN=python bash options/evb_dvs.sh vis

# HVS: metrics and visual predictions
CUDA_VISIBLE_DEVICES=0 PYTHON_BIN=python bash options/evb_hvs.sh test
CUDA_VISIBLE_DEVICES=0 PYTHON_BIN=python bash options/evb_hvs.sh vis

# Training
CUDA_VISIBLE_DEVICES=0 PYTHON_BIN=python bash options/evb_dvs.sh train
CUDA_VISIBLE_DEVICES=0 PYTHON_BIN=python bash options/evb_hvs.sh train
```

For `test` and `vis`, both scripts automatically resolve the default checkpoint when `RESUME_PATH` is unset: each checks `PretrainedModels/<benchmark>/model_best.pth.tar` first and falls back to `../PretrainedModels/<benchmark>/model_best.pth.tar`.

The first positional argument is one of `test`, `vis`, or `train`; additional arguments are forwarded to `seeme.main`, for example:

```bash
CUDA_VISIBLE_DEVICES=0 bash options/evb_dvs.sh vis --PREDICTION_ONLY=False
```

For `vis`, the default visualization behavior saves only `prediction.png`. Pass `--PREDICTION_ONLY=False` to save the input frames, event activity maps, fused supervision, prediction, available confidence map, tone-analysis maps, and metadata for each sample.

### Environment Variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `PYTHON_BIN` | `python` | Python executable used to launch `seeme.main`. |
| `CUDA_VISIBLE_DEVICES` | none | GPU index or visible device list. Set this before launching. |
| `RESUME_PATH` | For `test`/`vis`: the matching released checkpoint (script defaults described above); unset by the training branch | Checkpoint to load. Setting `RESUME_PATH` overrides the script default for `test` and `vis`. |
| `PRETRAINED_ROOT` | unset | Used only by `test_sample_inference.py`; overrides checkpoint and sample-data root resolution. |
| `LOG_ROOT` | `logs` | Root directory for metrics, logs, checkpoints, and visualization output. |
| `SAVE_SAMPLE_VIS_DIR` | unset | Used only by `test_sample_inference.py`; when set, writes `input.png`, `prediction.png`, and `gt.png` for every sample. |

## 7. Main Benchmark Results

### EvB-DVS

Overall held-out results for the released model:

| Metric | Value |
| --- | ---: |
| PSNR | 26.26 dB |
| SSIM | 0.8148 |
| Parameters | 2.743M |
| Computational cost | 27.53 GFLOPs at `256 x 320` FP32 |

Per-scene-group PSNR values:

| Condition | Indoor (dB) | Outdoor (dB) |
| --- | ---: | ---: |
| Low light | 24.41 | 20.83 |
| Normal light | 32.85 | 29.98 |
| High light | 22.76 | 22.32 |

### EvB-HVS

These HVS results are pixelwise regional metrics on the 493 common full-resolution (`3264 x 2448`) frames across the 8 validation scenes, not whole-image mean-intensity filters. `Low Under32` covers 249 low-light frames with regional mask `max_c I_low <= 32`; `Normal Over195` covers 217 of 244 normal-light frames with regional mask `max_c I_normal > 195`.

| Subset | Frames | PSNR (dB) | SSIM | LPIPS |
| --- | ---: | ---: | ---: | ---: |
| `Low Under32`, regional mask `max_c I_low <= 32` | 249 | 31.87 | 0.9127 | 0.1472 |
| `Normal Over195`, regional mask `max_c I_normal > 195` | 217 of 244 | 32.04 | 0.9461 | 0.1005 |

LPIPS is lower better. These full-resolution HVS numbers describe the final evaluation protocol; training-crop validation scores stored in the checkpoint are not interchangeable with them.

## 8. Citation

If you find this work useful, please cite the paper. Author list, venue, year, and the final bibliographic identifier will be updated here upon publication.

```bibtex
@article{evbracket2026,
  title   = {Virtual Exposure Bracketing for Video via Events},
  author  = {Authors to be updated upon publication},
  journal = {To be updated upon publication},
  year    = {2026}
}
```

## 9. Acknowledgements

This implementation builds on the public SEE-600K event-video dataset and the event-vision tooling community. The EvB-HVS and synthesized EvB-DVS datasets are distributed by their respective public maintainers at the links listed in [Section 5](#5-datasets).
