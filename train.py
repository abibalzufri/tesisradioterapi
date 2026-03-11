"""
Training Loop untuk 3D U-Net CBCT → sCT
=========================================
Fitur:
- Mixed precision (AMP) training
- Gradient clipping
- LR scheduler (CosineAnnealing + Warmup)
- TensorBoard logging
- Checkpoint save/load
- Evaluasi metrik: MAE (HU), SSIM, PSNR
- Opsional GAN training
"""

import os
import time
import math
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from model   import UNet3D_CBCT, PatchDiscriminator3D
from losses  import CBCTRestorationLoss, GANLoss
from dataset import CBCTPCTDataset, get_dataloaders, denormalize_hu

try:
    from skimage.metrics import structural_similarity as ssim_fn
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def compute_metrics(pred_hu: np.ndarray, target_hu: np.ndarray):
    """
    Hitung MAE (HU), SSIM, PSNR pada volume HU

    pred_hu / target_hu: (D, H, W) dalam satuan HU asli
    """
    mae = float(np.abs(pred_hu - target_hu).mean())

    if HAS_SKIMAGE:
        hu_range = 4000.0  # [-1000, 3000]
        # SSIM pada setiap slice axial, rata-rata
        ssim_vals = []
        for z in range(pred_hu.shape[0]):
            s = ssim_fn(target_hu[z], pred_hu[z],
                        data_range=hu_range)
            ssim_vals.append(s)
        ssim = float(np.mean(ssim_vals))

        psnr = float(psnr_fn(target_hu, pred_hu, data_range=hu_range))
    else:
        ssim = 0.0
        psnr = 0.0

    return {'mae_hu': mae, 'ssim': ssim, 'psnr': psnr}


# ─────────────────────────────────────────────
# WARMUP + COSINE LR SCHEDULER
# ─────────────────────────────────────────────

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.opt           = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs  = total_epochs
        self.min_lr        = min_lr
        self.base_lrs      = [pg['lr'] for pg in optimizer.param_groups]

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            factor = (epoch + 1) / max(self.warmup_epochs, 1)
        else:
            progress = (epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1)
            factor = 0.5 * (1 + math.cos(math.pi * progress))

        for pg, base_lr in zip(self.opt.param_groups, self.base_lrs):
            pg['lr'] = max(self.min_lr, base_lr * factor)


# ─────────────────────────────────────────────
# CHECKPOINT
# ─────────────────────────────────────────────

def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    print(f"  ✓ Checkpoint saved → {path}")


def load_checkpoint(path: str, model, optimizer=None, disc=None):
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    if optimizer and 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
    if disc and 'disc' in ckpt:
        disc.load_state_dict(ckpt['disc'])
    print(f"  ✓ Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    return ckpt.get('epoch', 0), ckpt.get('best_mae', float('inf'))


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer,
                    scaler, device, epoch,
                    disc=None, disc_opt=None, gan_loss=None,
                    use_gan=False):
    model.train()
    if disc: disc.train()

    total_losses = {}
    n_batches = 0

    for batch in loader:
        cbct   = batch['cbct'].to(device, non_blocking=True)
        target = batch['pct' ].to(device, non_blocking=True)

        # ── Discriminator update ──
        if use_gan and disc and disc_opt:
            disc_opt.zero_grad()
            with autocast():
                with torch.no_grad():
                    fake = model(cbct)
                real_score = disc(cbct, target)
                fake_score = disc(cbct, fake.detach())
                d_real = gan_loss(real_score, is_real=True)
                d_fake = gan_loss(fake_score, is_real=False)
                d_loss = (d_real + d_fake) * 0.5
            scaler.scale(d_loss).backward()
            scaler.step(disc_opt)
            scaler.update()

        # ── Generator update ──
        optimizer.zero_grad()
        with autocast():
            pred = model(cbct)
            disc_fake = disc(cbct, pred) if (use_gan and disc) else None
            losses = criterion(pred, target, disc_fake)

        scaler.scale(losses['total']).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        # Akumulasi losses
        for k, v in losses.items():
            total_losses[k] = total_losses.get(k, 0.0) + v.item()
        n_batches += 1

    return {k: v / n_batches for k, v in total_losses.items()}


@torch.no_grad()
def validate(model, loader, criterion, device, hu_min=-1000.0, hu_max=3000.0):
    model.eval()
    val_losses  = {}
    val_metrics = {'mae_hu': [], 'ssim': [], 'psnr': []}

    for batch in loader:
        cbct   = batch['cbct'].to(device)
        target = batch['pct' ].to(device)

        with autocast():
            pred   = model(cbct)
            losses = criterion(pred, target)

        for k, v in losses.items():
            val_losses[k] = val_losses.get(k, 0.0) + v.item()

        # Metrik pada HU asli
        pred_np   = pred[0, 0].cpu().float().numpy()
        target_np = target[0, 0].cpu().float().numpy()
        pred_hu   = denormalize_hu(pred_np,   hu_min, hu_max)
        target_hu = denormalize_hu(target_np, hu_min, hu_max)
        m = compute_metrics(pred_hu, target_hu)
        for k, v in m.items():
            val_metrics[k].append(v)

    n = len(loader)
    val_losses = {k: v / n for k, v in val_losses.items()}
    val_metrics = {k: float(np.mean(v)) for k, v in val_metrics.items()}
    return val_losses, val_metrics


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  3D U-Net CBCT → sCT Training")
    print(f"  Device  : {device}")
    print(f"  Data    : {cfg.data_root}")
    print(f"  Epochs  : {cfg.epochs}")
    print(f"  Patch   : {cfg.patch_size}")
    print(f"  GAN     : {cfg.use_gan}")
    print(f"{'='*60}\n")

    # ── Data ──
    train_loader, val_loader = get_dataloaders(
        cfg.data_root,
        patch_size=tuple(cfg.patch_size),
        patches_per_volume=cfg.patches_per_volume,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )

    # ── Model ──
    model = UNet3D_CBCT(in_ch=1, out_ch=1, base_ch=cfg.base_ch).to(device)
    disc  = PatchDiscriminator3D(in_ch=2).to(device) if cfg.use_gan else None

    # ── Optimizer ──
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr,
                             weight_decay=1e-4)
    disc_opt  = optim.AdamW(disc.parameters(), lr=cfg.lr * 0.5,
                             weight_decay=1e-4) if disc else None

    # ── Loss ──
    criterion = CBCTRestorationLoss(
        lambda_mae=cfg.lambda_mae,
        lambda_ssim=cfg.lambda_ssim,
        lambda_grad=cfg.lambda_grad,
        lambda_hu=cfg.lambda_hu,
        lambda_gan=cfg.lambda_gan,
        use_gan=cfg.use_gan
    )
    gan_loss = GANLoss(mode='lsgan') if cfg.use_gan else None

    # ── Scheduler & Scaler ──
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=5,
                                       total_epochs=cfg.epochs)
    scaler = GradScaler()

    # ── Logging ──
    writer = SummaryWriter(log_dir=os.path.join(cfg.save_dir, 'logs'))

    # ── Resume ──
    start_epoch = 0
    best_mae    = float('inf')
    if cfg.resume and os.path.exists(cfg.resume):
        start_epoch, best_mae = load_checkpoint(
            cfg.resume, model, optimizer, disc)

    os.makedirs(cfg.save_dir, exist_ok=True)

    # ── Training Loop ──
    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        scheduler.step(epoch)
        lr = optimizer.param_groups[0]['lr']

        # Train
        train_losses = train_one_epoch(
            model, train_loader, criterion, optimizer,
            scaler, device, epoch,
            disc, disc_opt, gan_loss, cfg.use_gan
        )

        # Validate
        if (epoch + 1) % cfg.val_every == 0:
            val_losses, val_metrics = validate(
                model, val_loader, criterion, device)

            elapsed = time.time() - t0
            print(f"Epoch [{epoch+1:4d}/{cfg.epochs}] "
                  f"lr={lr:.2e}  "
                  f"train_total={train_losses['total']:.4f}  "
                  f"val_total={val_losses['total']:.4f}  "
                  f"MAE={val_metrics['mae_hu']:.1f}HU  "
                  f"SSIM={val_metrics['ssim']:.4f}  "
                  f"PSNR={val_metrics['psnr']:.2f}dB  "
                  f"[{elapsed:.1f}s]")

            # TensorBoard
            for k, v in train_losses.items():
                writer.add_scalar(f'train/{k}', v, epoch)
            for k, v in val_losses.items():
                writer.add_scalar(f'val/{k}', v, epoch)
            for k, v in val_metrics.items():
                writer.add_scalar(f'metric/{k}', v, epoch)
            writer.add_scalar('lr', lr, epoch)

            # Save best
            if val_metrics['mae_hu'] < best_mae:
                best_mae = val_metrics['mae_hu']
                save_checkpoint({
                    'epoch':     epoch + 1,
                    'model':     model.state_dict(),
                    'disc':      disc.state_dict() if disc else None,
                    'optimizer': optimizer.state_dict(),
                    'best_mae':  best_mae,
                    'config':    vars(cfg),
                }, os.path.join(cfg.save_dir, 'best_model.pth'))

        # Periodic checkpoint
        if (epoch + 1) % cfg.save_every == 0:
            save_checkpoint({
                'epoch':     epoch + 1,
                'model':     model.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, os.path.join(cfg.save_dir, f'epoch_{epoch+1:04d}.pth'))

    writer.close()
    print(f"\n✓ Training selesai. Best MAE: {best_mae:.2f} HU")
    print(f"  Model tersimpan di: {cfg.save_dir}/best_model.pth")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train 3D U-Net CBCT → sCT')

    # Data
    parser.add_argument('--data_root',          type=str,   default='./data')
    parser.add_argument('--save_dir',           type=str,   default='./checkpoints')
    parser.add_argument('--resume',             type=str,   default='')

    # Training
    parser.add_argument('--epochs',             type=int,   default=200)
    parser.add_argument('--batch_size',         type=int,   default=2)
    parser.add_argument('--lr',                 type=float, default=2e-4)
    parser.add_argument('--num_workers',        type=int,   default=4)
    parser.add_argument('--val_every',          type=int,   default=5)
    parser.add_argument('--save_every',         type=int,   default=20)

    # Architecture
    parser.add_argument('--base_ch',            type=int,   default=32)
    parser.add_argument('--patch_size',         type=int,   nargs=3, default=[64, 64, 64])
    parser.add_argument('--patches_per_volume', type=int,   default=16)

    # Loss
    parser.add_argument('--lambda_mae',         type=float, default=10.0)
    parser.add_argument('--lambda_ssim',        type=float, default=5.0)
    parser.add_argument('--lambda_grad',        type=float, default=2.0)
    parser.add_argument('--lambda_hu',          type=float, default=3.0)
    parser.add_argument('--lambda_gan',         type=float, default=1.0)
    parser.add_argument('--use_gan',            action='store_true')

    cfg = parser.parse_args()
    main(cfg)
