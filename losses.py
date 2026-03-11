"""
Loss Functions untuk CBCT → sCT Restoration
============================================
Kombinasi loss yang relevan untuk kualitas dosimetri radioterapi:

1. MAE (L1)       - preservasi nilai HU absolut (penting untuk dosis)
2. SSIM 3D        - preservasi struktur & kontras jaringan
3. Gradient       - ketajaman tepi organ (OAR, target)
4. HU-region      - penalti khusus per rentang HU (bone, tissue, air)
5. GAN (opsional) - realisme tekstur
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─────────────────────────────────────────────
# 1. MAE / L1
# ─────────────────────────────────────────────

class MAELoss(nn.Module):
    def forward(self, pred, target):
        return F.l1_loss(pred, target)


# ─────────────────────────────────────────────
# 2. SSIM 3D
# ─────────────────────────────────────────────

def gaussian_kernel_3d(kernel_size=11, sigma=1.5):
    coords = torch.arange(kernel_size, dtype=torch.float32)
    coords -= kernel_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel = g[:, None, None] * g[None, :, None] * g[None, None, :]
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, kernel_size, kernel_size, kernel_size)


class SSIM3DLoss(nn.Module):
    """
    Structural Similarity Index (SSIM) untuk volume 3D
    Loss = 1 - SSIM
    """
    def __init__(self, kernel_size=11, sigma=1.5, C1=0.01**2, C2=0.03**2):
        super().__init__()
        self.C1 = C1
        self.C2 = C2
        self.ks = kernel_size
        kernel = gaussian_kernel_3d(kernel_size, sigma)
        self.register_buffer('kernel', kernel)

    def forward(self, pred, target):
        B, C = pred.shape[:2]
        # expand kernel ke semua channel
        kernel = self.kernel.expand(C, 1, self.ks, self.ks, self.ks)
        pad = self.ks // 2

        mu_p  = F.conv3d(pred,   kernel, padding=pad, groups=C)
        mu_t  = F.conv3d(target, kernel, padding=pad, groups=C)
        mu_p2 = mu_p * mu_p
        mu_t2 = mu_t * mu_t
        mu_pt = mu_p * mu_t

        sig_p  = F.conv3d(pred*pred,   kernel, padding=pad, groups=C) - mu_p2
        sig_t  = F.conv3d(target*target, kernel, padding=pad, groups=C) - mu_t2
        sig_pt = F.conv3d(pred*target,  kernel, padding=pad, groups=C) - mu_pt

        # Clamp untuk numerical stability
        sig_p  = sig_p.clamp(min=0)
        sig_t  = sig_t.clamp(min=0)

        num = (2 * mu_pt + self.C1) * (2 * sig_pt + self.C2)
        den = (mu_p2 + mu_t2 + self.C1) * (sig_p + sig_t + self.C2)
        ssim_map = num / (den + 1e-8)

        return 1.0 - ssim_map.mean()


# ─────────────────────────────────────────────
# 3. Gradient Loss (edge sharpness)
# ─────────────────────────────────────────────

class GradientLoss3D(nn.Module):
    """
    Penalti perbedaan gradien 3D (finite difference).
    Menjaga ketajaman batas organ (liver, spinal cord, dsb.)
    """
    def forward(self, pred, target):
        def grad(vol):
            dx = vol[:, :, 1:, :, :] - vol[:, :, :-1, :, :]
            dy = vol[:, :, :, 1:, :] - vol[:, :, :, :-1, :]
            dz = vol[:, :, :, :, 1:] - vol[:, :, :, :, :-1]
            return dx, dy, dz

        pdx, pdy, pdz = grad(pred)
        tdx, tdy, tdz = grad(target)
        loss = (F.l1_loss(pdx, tdx) +
                F.l1_loss(pdy, tdy) +
                F.l1_loss(pdz, tdz)) / 3.0
        return loss


# ─────────────────────────────────────────────
# 4. HU-Region Weighted Loss
# ─────────────────────────────────────────────

class HURegionLoss(nn.Module):
    """
    Loss dengan bobot berbeda per rentang HU.
    Penting untuk dosimetri: kesalahan HU bone lebih berpengaruh.

    Asumsi input sudah dinormalisasi ke [-1, 1]:
      HU_real = pred * HU_scale + HU_shift  (default: scale=2000, shift=-1000)
    """
    def __init__(self, hu_scale=2000.0, hu_shift=-1000.0):
        super().__init__()
        self.scale = hu_scale
        self.shift = hu_shift

    def _denorm(self, x):
        return x * self.scale + self.shift  # → HU asli

    def forward(self, pred, target):
        pred_hu   = self._denorm(pred)
        target_hu = self._denorm(target)

        # Mask per region
        air_mask  = (target_hu < -500).float()     # udara: HU < -500
        soft_mask = ((target_hu >= -500) &
                     (target_hu < 200)).float()    # jaringan lunak
        bone_mask = (target_hu >= 200).float()     # tulang: HU ≥ 200

        # Hitung MAE per region
        diff = (pred_hu - target_hu).abs()

        # Bone sangat penting untuk dosis (bobot 3×)
        loss_air  = (diff * air_mask).sum()  / (air_mask.sum()  + 1e-6)
        loss_soft = (diff * soft_mask).sum() / (soft_mask.sum() + 1e-6)
        loss_bone = (diff * bone_mask).sum() / (bone_mask.sum() + 1e-6)

        return loss_air * 0.5 + loss_soft * 1.0 + loss_bone * 3.0


# ─────────────────────────────────────────────
# 5. GAN Losses
# ─────────────────────────────────────────────

class GANLoss(nn.Module):
    """Vanilla / LSGAN loss untuk generator & discriminator"""
    def __init__(self, mode='lsgan'):
        super().__init__()
        self.mode = mode
        self.loss  = nn.MSELoss() if mode == 'lsgan' else nn.BCEWithLogitsLoss()

    def __call__(self, preds, is_real):
        target = torch.ones_like(preds) if is_real else torch.zeros_like(preds)
        return self.loss(preds, target)


# ─────────────────────────────────────────────
# COMBINED LOSS
# ─────────────────────────────────────────────

class CBCTRestorationLoss(nn.Module):
    """
    Total loss untuk training CBCT → sCT

    L_total = λ_mae * L_mae
            + λ_ssim * L_ssim
            + λ_grad * L_grad
            + λ_hu   * L_hu
            + λ_gan  * L_gan   (jika use_gan=True)
    """
    def __init__(self,
                 lambda_mae=10.0,
                 lambda_ssim=5.0,
                 lambda_grad=2.0,
                 lambda_hu=3.0,
                 lambda_gan=1.0,
                 use_gan=False):
        super().__init__()
        self.lambda_mae  = lambda_mae
        self.lambda_ssim = lambda_ssim
        self.lambda_grad = lambda_grad
        self.lambda_hu   = lambda_hu
        self.lambda_gan  = lambda_gan
        self.use_gan     = use_gan

        self.mae_loss  = MAELoss()
        self.ssim_loss = SSIM3DLoss()
        self.grad_loss = GradientLoss3D()
        self.hu_loss   = HURegionLoss()
        if use_gan:
            self.gan_loss = GANLoss(mode='lsgan')

    def forward(self, pred, target, disc_fake_score=None):
        losses = {}

        losses['mae']  = self.mae_loss(pred, target)  * self.lambda_mae
        losses['ssim'] = self.ssim_loss(pred, target) * self.lambda_ssim
        losses['grad'] = self.grad_loss(pred, target) * self.lambda_grad
        losses['hu']   = self.hu_loss(pred, target)   * self.lambda_hu

        if self.use_gan and disc_fake_score is not None:
            # Generator ingin discriminator mengira fake sebagai real
            losses['gan'] = self.gan_loss(disc_fake_score, is_real=True) * self.lambda_gan

        losses['total'] = sum(losses.values())
        return losses


# ─────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    B, C, D, H, W = 1, 1, 64, 64, 64
    pred   = torch.randn(B, C, D, H, W)
    target = torch.randn(B, C, D, H, W)

    criterion = CBCTRestorationLoss(use_gan=False)
    losses = criterion(pred, target)

    for k, v in losses.items():
        print(f"  {k:6s}: {v.item():.4f}")
