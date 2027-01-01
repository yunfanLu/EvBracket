import os
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from easydict import EasyDict
from torch.utils.data import ConcatDataset, DataLoader

from seeme.datasets import get_dataset
from seeme.datasets.basic_batch import EVENT_GUIDED_MULTI_EXPOSURE_BATCH as B
from seeme.datasets.evtone_history import with_history
from seeme.datasets.seeme_hvs_dataset import SeeMEHVSDataset
from seeme.losses import get_metric
from seeme.models import get_model

ROOT = Path(__file__).resolve().parent
_env_pretrained_root = os.environ.get("PRETRAINED_ROOT")
if _env_pretrained_root:
    PRETRAINED_ROOT = Path(_env_pretrained_root)
elif (ROOT / "PretrainedModels").is_dir():
    PRETRAINED_ROOT = ROOT / "PretrainedModels"
else:
    PRETRAINED_ROOT = ROOT.parent / "PretrainedModels"
SAMPLE_ROOT = PRETRAINED_ROOT / "SampleData"


def load_config(name):
    with (ROOT / "options" / f"evb_{name}.yaml").open(encoding="utf-8") as stream:
        return EasyDict(yaml.safe_load(stream))


def move_batch(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()}


def metric_values(metrics, outputs):
    return {name: float(value) for name, value in metrics(outputs)}


def save_visuals(outputs, dataset_name, video_name, fusion_id):
    output_dir = os.environ.get("SAVE_SAMPLE_VIS_DIR")
    if not output_dir:
        return
    target_dir = Path(output_dir) / dataset_name / f"{video_name}_{fusion_id}"
    target_dir.mkdir(parents=True, exist_ok=True)
    images = {
        "input.png": outputs[B.LQI][0, 1].detach().cpu(),
        "prediction.png": outputs[B.PRD][0].detach().cpu(),
        "gt.png": outputs[B.HQI][0].detach().cpu(),
    }
    for filename, image in images.items():
        array = image.clamp(0, 1).permute(1, 2, 0).numpy()
        cv2.imwrite(str(target_dir / filename),
                    cv2.cvtColor((array * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR))


class TestEvBracketSampleInference(unittest.TestCase):

    def test_evb_dvs_sample_inference(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = load_config("dvs")
        cfg.DATASET.root = str(SAMPLE_ROOT / "EvB-DVS")
        cfg.DATASET.sample_step = 1
        cfg.DATASET.test_sample_step = 1
        cfg.DATASET.testing_only = True

        _, val_dataset = get_dataset(cfg.DATASET)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
        self.assertEqual(len(val_dataset), 14)

        model = get_model(cfg.MODEL)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 2743486)
        checkpoint = torch.load(PRETRAINED_ROOT / "EvB-DVS" / "model_best.pth.tar",
                                map_location="cpu", weights_only=False)
        state_dict = checkpoint["state_dict"]
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state_dict, "module.")
        model.load_state_dict(state_dict, strict=True)
        model.to(device).eval()
        metrics = get_metric(cfg.METRICS).to(device)

        first_batch = None
        with torch.no_grad():
            for batch in val_loader:
                batch = move_batch(batch, device)
                if first_batch is None:
                    first_batch = batch
                outputs = model(batch)
                values = metric_values(metrics, outputs)
                prediction = outputs[B.PRD]
                target = outputs[B.HQI]
                self.assertEqual(prediction.shape, target.shape)
                self.assertEqual(tuple(prediction.shape[-2:]), (256, 320))
                self.assertTrue(torch.isfinite(prediction).all())
                self.assertGreaterEqual(float(prediction.min()), 0.0)
                self.assertLessEqual(float(prediction.max()), 1.0)
                self.assertLess(values["Brightness-MAE"], 1e-4)
                self.assertGreater(values["PSNR"], 15.0)
                video_name = outputs[B.VIDEO_NAME][0]
                exposure = outputs[B.LQET][0]
                fusion_id = outputs[B.FUSION_ID][0]
                print(f"[EvB-DVS] {video_name} ({exposure}) fid={fusion_id} "
                      f"PSNR={values['PSNR']:.4f} SSIM={values['SSIM']:.4f} "
                      f"Brightness-MAE={values['Brightness-MAE']:.3e}")
                save_visuals(outputs, "EvB-DVS", video_name.split("/")[-1], fusion_id)

            prompt_batch = dict(first_batch)
            prompt_batch[B.BRIGHTNESS_PROMPT] = torch.full((1, 1, 1, 1), 0.35, device=device)
            prompt_outputs = model(prompt_batch)
            prompt_mean = float(prompt_outputs[B.PRD].mean())
            self.assertLess(abs(prompt_mean - 0.35), 1e-4)
            print(f"[EvB-DVS] BRIGHTNESS_PROMPT=0.35 prediction-mean={prompt_mean:.6f}")

    def test_evb_hvs_sample_inference(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = load_config("hvs")
        sample_root = SAMPLE_ROOT / "EvB-HVS"
        datasets = []
        for group_dir in sorted(path for path in sample_root.iterdir() if path.is_dir()):
            for exposure in sorted(path.name for path in group_dir.iterdir()
                                   if path.is_dir() and path.name in ("low", "normal")):
                datasets.append(SeeMEHVSDataset(
                    group_dir,
                    exposure,
                    in_frames=cfg.DATASET.in_frames,
                    crop_h=cfg.DATASET.val_crop_h,
                    crop_w=cfg.DATASET.val_crop_w,
                    is_training=False,
                    sample_step=1,
                    event_window_frames=cfg.DATASET.event_window_frames,
                    event_representation_config=cfg.DATASET.event_representation_config,
                    load_confidence=False,
                ))
        val_dataset = with_history(
            ConcatDataset(datasets),
            mode=cfg.DATASET.history_mode,
            steps=cfg.DATASET.history_steps,
        )
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
        self.assertEqual(len(val_dataset), 4)

        model = get_model(cfg.MODEL)
        checkpoint = torch.load(PRETRAINED_ROOT / "EvB-HVS" / "model_best.pth.tar",
                                map_location="cpu", weights_only=False)
        state_dict = checkpoint["state_dict"]
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state_dict, "module.")
        model.load_state_dict(state_dict, strict=True)
        model.to(device).eval()
        metrics = get_metric(cfg.METRICS).to(device)

        with torch.no_grad():
            for batch in val_loader:
                batch = move_batch(batch, device)
                outputs = model(batch)
                values = metric_values(metrics, outputs)
                prediction = outputs[B.PRD]
                target = outputs[B.HQI]
                self.assertEqual(tuple(prediction.shape), (1, 3, 1024, 1024))
                self.assertEqual(prediction.shape, target.shape)
                self.assertTrue(torch.isfinite(prediction).all())
                self.assertGreaterEqual(float(prediction.min()), 0.0)
                self.assertLessEqual(float(prediction.max()), 1.0)
                self.assertLess(values["Brightness-MAE"], 1e-4)
                self.assertGreater(values["PSNR"], 20.0)
                video_name = outputs[B.VIDEO_NAME][0]
                fusion_id = outputs[B.FUSION_ID][0]
                print(f"[EvB-HVS] {video_name} fid={fusion_id} "
                      f"PSNR={values['PSNR']:.4f} SSIM={values['SSIM']:.4f} "
                      f"Brightness-MAE={values['Brightness-MAE']:.3e}")
                save_visuals(outputs, "EvB-HVS", video_name.replace("/", "_"), fusion_id)


if __name__ == "__main__":
    unittest.main()
