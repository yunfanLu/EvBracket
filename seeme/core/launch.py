import math
import os
import random
import shutil
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import torch
import torch.nn as nn
from absl.logging import flags, info
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from seeme.core.optimizer import Optimizer
from seeme.datasets import get_dataset
from seeme.datasets.basic_batch import EVENT_GUIDED_MULTI_EXPOSURE_BATCH as B
from seeme.losses import get_loss, get_metric
from seeme.models import get_model
from seeme.visualize import get_visulization
FLAGS = flags.FLAGS

def move_tensors_to_cuda(dictionary_of_tensors):
    if isinstance(dictionary_of_tensors, dict):
        return {key: move_tensors_to_cuda(value) for key, value in dictionary_of_tensors.items()}
    if isinstance(dictionary_of_tensors, torch.Tensor):
        return dictionary_of_tensors.cuda(non_blocking=True)
    else:
        return dictionary_of_tensors

def atomic_save(checkpoint, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

def get_grad_clip_settings(config):
    grad_clip = getattr(config, 'GRAD_CLIP', None)
    if grad_clip is None:
        return (False, 1.0)
    enabled = bool(getattr(grad_clip, 'ENABLED', False))
    max_norm = float(getattr(grad_clip, 'MAX_NORM', 1.0))
    return (enabled, max_norm)

def seed_data_epoch(loader, config, epoch):
    data_seed = getattr(config, 'DATA_SEED', None)
    if data_seed is not None:
        loader.generator.manual_seed(int(data_seed) + epoch)
        if loader.num_workers == 0:
            random.seed(int(data_seed) + epoch)
            np.random.seed((int(data_seed) + epoch) % 2 ** 32)

class BatchDataParallel(nn.DataParallel):

    def forward(self, batch):
        tensors = {key: value for key, value in batch.items() if torch.is_tensor(value)}
        return {**batch, **super().forward(tensors)}

class AverageMeter:

    def __init__(self, name):
        self.name = name
        self.total = 0.0
        self.count = 0

    def update(self, value):
        self.total += value
        self.count += 1

    @property
    def avg(self):
        return self.total / max(1, self.count)

class ParallelLaunch:

    def __init__(self, config):
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '6666'
        info(f"MASTER_ADDR: {os.environ['MASTER_ADDR']}")
        info(f"MASTER_PORT: {os.environ['MASTER_PORT']}")
        self.config = config
        self.ema = None
        self.amp_enabled = config.IS_CUDA and config.MIX_PRECISION
        self.amp_dtype = torch.bfloat16 if self.amp_enabled and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.amp_enabled and self.amp_dtype == torch.float16)
        info(f'Forward precision: {(self.amp_dtype if self.amp_enabled else torch.float32)}')
        torch.manual_seed(config.SEED)
        torch.cuda.manual_seed(config.SEED)
        random.seed(config.SEED)
        np.random.seed(config.SEED)
        self.tb_recoder = SummaryWriter(FLAGS.log_dir)
        self.visualizer = None
        if config.VISUALIZE:
            self.visualizer = get_visulization(config.VISUALIZATION)

    def run(self):
        train_dataset, val_dataset = get_dataset(self.config.DATASET, visualize=self.config.VISUALIZE)
        model = get_model(self.config.MODEL)
        criterion = get_loss(self.config.LOSS)
        metrics = get_metric(self.config.METRICS)
        if self.config.IS_CUDA:
            model = BatchDataParallel(model)
            model = model.cuda()
            criterion = criterion.cuda()
            metrics = metrics.cuda()
        network = model.module if isinstance(model, nn.DataParallel) else model
        if not self.config.TEST_ONLY:
            total_steps = None
            if self.config.OPTIMIZER.LR_SCHEDULER == 'step_cosine':
                total_steps = len(train_dataset) // self.config.TRAIN_BATCH_SIZE * self.config.END_EPOCH
            opt = Optimizer(self.config.OPTIMIZER, network, total_steps=total_steps)
            decay = getattr(self.config, 'EMA_DECAY', None)
            if decay is not None:
                from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
                self.ema = AveragedModel(network, multi_avg_fn=get_ema_multi_avg_fn(decay))
        best_psnr = -math.inf
        save_dir = Path(self.config.SAVE_DIR)
        best_path = save_dir / 'model_best.pth.tar'
        if self.config.RESUME.PATH:
            resume_path = Path(self.config.RESUME.PATH)
            checkpoint = torch.load(resume_path, map_location='cpu')
            state = checkpoint['state_dict']
            if not self.config.TEST_ONLY and self.config.RESUME.SET_EPOCH and ('online_state_dict' in checkpoint):
                state = checkpoint['online_state_dict']
            if self.config.TEST_ONLY and 'ema' in checkpoint:
                state = checkpoint['ema']
            torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state, 'module.')
            if self.config.RESUME_STRICT:
                network.load_state_dict(state)
            else:
                current = network.state_dict()
                network.load_state_dict({k: v for k, v in state.items() if k in current and current[k].shape == v.shape}, strict=False)
            if self.config.RESUME.SET_EPOCH and (not self.config.TEST_ONLY):
                self.config.START_EPOCH = checkpoint['epoch'] + int('index' not in checkpoint)
                if self.ema is not None and 'ema' in checkpoint:
                    self.ema.module.load_state_dict(checkpoint['ema'])
                    self.ema.n_averaged.fill_(checkpoint['ema_updates'])
                opt.optimizer.load_state_dict(checkpoint['optimizer'])
                opt.scheduler.load_state_dict(checkpoint['scheduler'])
                if self.scaler.is_enabled() and checkpoint.get('scaler'):
                    self.scaler.load_state_dict(checkpoint['scaler'])
                if 'rng' in checkpoint:
                    rng = checkpoint['rng']
                    torch.set_rng_state(rng['torch'])
                    random.setstate(rng['python'])
                    np.random.set_state(rng['numpy'])
                    if self.config.IS_CUDA:
                        for device, cuda_state in enumerate(rng['cuda'][:torch.cuda.device_count()]):
                            torch.cuda.set_rng_state(cuda_state, device)
                best_psnr = checkpoint.get('best_psnr', -math.inf)
                source_best = resume_path.with_name(best_path.name)
                if math.isfinite(best_psnr) and source_best.is_file() and (source_best.resolve() != best_path.resolve()):
                    shutil.copyfile(source_best, best_path)
                info(f'Resuming at epoch {self.config.START_EPOCH}, best validation PSNR {best_psnr}')
            del checkpoint, state
        val_loader = DataLoader(dataset=val_dataset, batch_size=self.config.VAL_BATCH_SIZE, shuffle=False, num_workers=self.config.JOBS, pin_memory=True, drop_last=False)
        if self.config.TEST_ONLY:
            self.valid(val_loader, model, criterion, metrics, 0)
            return
        train_loader = DataLoader(dataset=train_dataset, batch_size=self.config.TRAIN_BATCH_SIZE, shuffle=True, num_workers=self.config.JOBS, pin_memory=True, drop_last=True, generator=torch.Generator() if getattr(self.config, 'DATA_SEED', None) is not None else None)
        if not len(train_loader) or not len(val_loader):
            raise ValueError('PSNR checkpoint selection requires nonempty train and validation loaders')
        if 'PSNR' not in [metric.NAME for metric in self.config.METRICS]:
            raise ValueError('Checkpoint selection requires PSNR in METRICS')
        for epoch in range(self.config.START_EPOCH, self.config.END_EPOCH):
            self.train(train_loader, model, criterion, metrics, opt, epoch)
            improved = False
            if epoch % self.config.VAL_INTERVAL == 0 or epoch == self.config.END_EPOCH - 1:
                psnr = self.valid(val_loader, self.ema.module if self.ema is not None else model, criterion, metrics, epoch)
                improved = math.isfinite(psnr) and psnr > best_psnr
                if improved:
                    best_psnr = psnr
            rng_name, rng_keys, *rng_position = np.random.get_state()
            checkpoint = {'epoch': epoch, 'state_dict': network.state_dict(), 'optimizer': opt.optimizer.state_dict(), 'scheduler': opt.scheduler.state_dict(), 'scaler': self.scaler.state_dict(), 'best_psnr': best_psnr, 'rng': {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if self.config.IS_CUDA else [], 'python': random.getstate(), 'numpy': (rng_name, rng_keys.tolist(), *rng_position)}}
            if self.ema is not None:
                checkpoint.update(ema=self.ema.module.state_dict(), ema_updates=int(self.ema.n_averaged))
            if improved:
                best_checkpoint = checkpoint
                if self.ema is not None:
                    best_checkpoint = {**checkpoint, 'state_dict': checkpoint['ema'], 'online_state_dict': checkpoint['state_dict']}
                atomic_save(best_checkpoint, best_path)
                info(f'New best validation PSNR {best_psnr:.4f} at epoch {epoch}')
            atomic_save(checkpoint, save_dir / 'checkpoint.pth.tar')

    def forward_batch(self, model, batch, criterion, metrics):
        with torch.amp.autocast('cuda', enabled=self.amp_enabled, dtype=self.amp_dtype):
            outputs = model(batch)
        outputs = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in outputs.items()}
        loss, parts = criterion(outputs)
        with torch.no_grad():
            measures = metrics(outputs)
        return (outputs, loss, parts, measures)

    def train(self, train_loader, model, criterion, metrics, opt, epoch):
        seed_data_epoch(train_loader, self.config, epoch)
        model = model.train()
        info(f'Train Epoch[{epoch}/{self.config.END_EPOCH}]:len({len(train_loader)})')
        length = len(train_loader)
        losses_meter = {'TotalLoss': AverageMeter(f'Valid/TotalLoss')}
        for config in self.config.LOSS:
            losses_meter[config.NAME] = AverageMeter(f'Train/{config.NAME}')
        metric_meter = {}
        for config in self.config.METRICS:
            metric_meter[config.NAME] = AverageMeter(f'Train/{config.NAME}')
        batch_time_meter = AverageMeter('Train/BatchTime')
        start_time = time.time()
        time_recoder = time.time()
        grad_clip_enabled, grad_clip_max_norm = get_grad_clip_settings(self.config)
        skipped = 0
        for index, batch in enumerate(train_loader):
            if getattr(self.config, 'SKIP_ZERO_CONFIDENCE_BATCH', False):
                confidence = batch[B.CONFIDENCE]
                if not torch.isfinite(confidence).all() or (confidence < 0).any() or (confidence > 1).any():
                    raise ValueError('Confidence must be finite and in [0,1]')
                if confidence.sum().item() == 0:
                    skipped += 1
                    continue
            if self.config.IS_CUDA:
                batch = move_tensors_to_cuda(batch)
            if hasattr(criterion, 'set_progress'):
                criterion.set_progress((epoch * length + index) / max(1, self.config.END_EPOCH * length - 1))
            opt.zero_grad()
            _, losses, name_to_loss, name_to_measure = self.forward_batch(model, batch, criterion, metrics)
            self.scaler.scale(losses).backward()
            if grad_clip_enabled:
                self.scaler.unscale_(opt.optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_max_norm)
            scale_before = self.scaler.get_scale()
            self.scaler.step(opt.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() >= scale_before:
                opt.batch_schedule()
                if self.ema is not None:
                    self.ema.update_parameters(model.module if isinstance(model, nn.DataParallel) else model)
            now = time.time()
            batch_time_meter.update(now - time_recoder)
            time_recoder = now
            losses_meter['TotalLoss'].update(losses.detach().item())
            for name, loss_item in name_to_loss:
                loss_item = loss_item.detach().item()
                losses_meter[name].update(loss_item)
            for name, measure_item in name_to_measure:
                measure_item = measure_item.detach().item()
                metric_meter[name].update(measure_item)
            if index % self.config.LOG_INTERVAL == 0:
                info(f'ConfigFile: {FLAGS.yaml_file}')
                info(f'Train Epoch[{epoch}/{self.config.END_EPOCH}, {index}/{length}]:')
                for name, meter in losses_meter.items():
                    info(f'    loss:    {name}: {meter.avg}')
                for name, measure in metric_meter.items():
                    info(f'    measure: {name}: {measure.avg}')
        info(f'Train skipped zero-confidence batches: {skipped}')
        epoch_time = time.time() - start_time
        batch_time = batch_time_meter.avg
        info(f'Train Epoch[{epoch}/{self.config.END_EPOCH}]:time:epoch({epoch_time}),batch({batch_time})lr({opt.get_lr()})')
        self.tb_recoder.add_scalar(f'Train/EpochTime', epoch_time, epoch)
        self.tb_recoder.add_scalar(f'Train/BatchTime', batch_time, epoch)
        self.tb_recoder.add_scalar(f'Train/LR', opt.get_lr(), epoch)
        for name, meter in losses_meter.items():
            info(f'    loss:    {name}: {meter.avg}')
            self.tb_recoder.add_scalar(f'Train/{name}', meter.avg, epoch)
        for name, measure in metric_meter.items():
            info(f'    measure: {name}: {measure.avg}')
            self.tb_recoder.add_scalar(f'Train/{name}', measure.avg, epoch)
        opt.lr_schedule()

    def valid(self, valid_loader, model, criterion, metrics, epoch):
        model = model.eval()
        length = len(valid_loader)
        info(f'Valid Epoch[{epoch}/{self.config.END_EPOCH}] starting: length({length})')
        losses_meter = {'total': AverageMeter(f'Valid/TotalLoss')}
        for config in self.config.LOSS:
            losses_meter[config.NAME] = AverageMeter(f'Valid/{config.NAME}')
        metric_meter = {}
        for config in self.config.METRICS:
            metric_meter[config.NAME] = AverageMeter(f'Valid/{config.NAME}')
        batch_time_meter = AverageMeter('Valid/BatchTime')
        time_recoder = time.time()
        start_time = time_recoder
        for index, batch in enumerate(valid_loader):
            if self.config.IS_CUDA:
                batch = move_tensors_to_cuda(batch)
            with torch.no_grad():
                outputs, losses, name_to_loss, name_to_measure = self.forward_batch(model, batch, criterion, metrics)
            if self.visualizer:
                self.visualizer(outputs)
                if self.config.TEST_ONLY and self.config.VISUALIZATION.ONLY_VIS:
                    continue
            now = time.time()
            batch_time_meter.update(now - time_recoder)
            time_recoder = now
            loss = losses.detach().item() if isinstance(losses, torch.Tensor) else losses
            losses_meter['total'].update(loss)
            for name, loss_item in name_to_loss:
                loss_item = loss_item.detach().item() if isinstance(loss_item, torch.Tensor) else loss_item
                losses_meter[name].update(loss_item)
            for name, measure_item in name_to_measure:
                measure_item = measure_item.detach().item() if isinstance(measure_item, torch.Tensor) else measure_item
                metric_meter[name].update(measure_item)
            if index % self.config.LOG_INTERVAL == 0:
                info(f'ConfigFile: {FLAGS.yaml_file}')
                info(f'Valid Epoch[{epoch}/{self.config.END_EPOCH}, {index}/{length}]:')
                info(f'    batch-time: {batch_time_meter.avg}')
                for name, meter in losses_meter.items():
                    info(f'    loss:    {name}: {meter.avg}')
                for name, measure in metric_meter.items():
                    info(f'    measure: {name}: {measure.avg}')
        epoch_time = time.time() - start_time
        batch_time = batch_time_meter.avg
        info(f'Valid Epoch[{epoch}/{self.config.END_EPOCH}]:time:epoch({epoch_time}),batch({batch_time})')
        self.tb_recoder.add_scalar(f'Valid/EpochTime', epoch_time, epoch)
        self.tb_recoder.add_scalar(f'Valid/BatchTime', batch_time, epoch)
        for name, meter in losses_meter.items():
            info(f'    loss:    {name}: {meter.avg}')
            self.tb_recoder.add_scalar(f'Valid/{name}', meter.avg, epoch)
        for name, measure in metric_meter.items():
            info(f'    measure: {name}: {measure.avg}')
            self.tb_recoder.add_scalar(f'Valid/{name}', measure.avg, epoch)
        return metric_meter['PSNR'].avg if 'PSNR' in metric_meter else math.nan
