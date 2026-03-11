"""
Inference: CBCT → Synthetic CT (sCT)
======================================
Menghasilkan sCT full-volume dari CBCT menggunakan sliding window.
Output disimpan dalam format .npy dan/atau .nii.gz.

Metrik kualitas sCT vs pCT ground truth (opsional):
  - MAE (HU) keseluruhan dan per jaringan
  - SSIM
  - PSNR
  - DVH-relevant: bone MAE, soft-tissue MAE
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast

from model   import UNet3D_CBCT
from dataset import normalize_hu, denormalize_hu
from train   import compute_metrics


# ─────────────────────────────────────────────
# SLIDING WINDOW INFERENCE
# ─────────────────────────────────────────────

def sliding_window_inference(model, volume: np.ndarray,
                              patch_size: tuple = (64, 64, 64),
                              stride: tuple     = (32, 32, 32),
                              device: str = 'cpu') -> np.ndarray:
    """
    Inferensi pada volume penuh menggunakan sliding window 3D.
    Overlap diatasi dengan Gaussian weighting untuk mengurangi artefak.

    Parameters
    ----------
    model       : UNet3D_CBCT sudah di-load
    volume      : (D, H, W) normalized [-1, 1]
    patch_size  : ukuran patch inference
    stride      : langkah sliding window (overlap = patch - stride)

    Returns
    -------
    output      : (D, H, W) predicted sCT normalized [-1, 1]
    """
    model.eval()
    D, H, W = volume.shape
    pd, ph, pw = patch_size
    sd, sh, sw = stride

    # Pad volume agar habis dibagi stride
    pad_d = max(0, pd + ((D - pd) % sd if (D - pd) % sd != 0 else 0))
    pad_h = max(0, ph + ((H - ph) % sh if (H - ph) % sh != 0 else 0))
    pad_w = max(0, pw + ((W - pw) % sw if (W - pw) % sw != 0 else 0))

    pD = max(D, pd + ((D - pd + sd - 1) // sd) * sd)
    pH = max(H, ph + ((H - ph + sh - 1) // sh) * sh)
    pW = max(W, pw + ((W - pw + sw - 1) // sw) * sw)

    vol_pad = np.pad(volume,
                     [(0, pD - D), (0, pH - H), (0, pW - W)],
                     mode='reflect')

    # Gaussian weight map untuk blending overlap
    def gaussian_patch(size):
        coords = [np.linspace(-1, 1, s) for s in size]
        grids  = np.meshgrid(*coords, indexing='ij')
        g = np.exp(-sum(g**2 for g in grids) / 0.5)
        return g.astype(np.float32)

    gauss = gaussian_patch(patch_size)

    pred_acc   = np.zeros_like(vol_pad)
    weight_acc = np.zeros_like(vol_pad)

    # Iterate patches
    z_starts = list(range(0, pD - pd + 1, sd))
    y_starts = list(range(0, pH - ph + 1, sh))
    x_starts = list(range(0, pW - pw + 1, sw))

    total = len(z_starts) * len(y_starts) * len(x_starts)
    count = 0

    with torch.no_grad():
        for z in z_starts:
            for y in y_starts:
                for x in x_starts:
                    patch = vol_pad[z:z+pd, y:y+ph, x:x+pw]
                    inp   = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0).to(device)

                    with autocast():
                        out = model(inp)

                    out_np = out[0, 0].cpu().float().numpy()
                    pred_acc  [z:z+pd, y:y+ph, x:x+pw] += out_np * gauss
                    weight_acc[z:z+pd, y:y+ph, x:x+pw] += gauss

                    count += 1
                    if count % 50 == 0:
                        print(f"  Patch {count}/{total} ({100*count/total:.1f}%)")

    pred_full = pred_acc / (weight_acc + 1e-8)
    # Crop kembali ke ukuran asli
    return pred_full[:D, :H, :W]


# ─────────────────────────────────────────────
# MAIN INFERENCE
# ─────────────────────────────────────────────

def run_inference(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    print(f"Loading model dari: {cfg.checkpoint}")

    # Load model
    model = UNet3D_CBCT(in_ch=1, out_ch=1, base_ch=cfg.base_ch).to(device)
    ckpt  = torch.load(cfg.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print("✓ Model berhasil dimuat")

    # Load CBCT
    print(f"Loading CBCT: {cfg.cbct_path}")
    if cfg.cbct_path.endswith('.npy'):
        cbct_hu = np.load(cfg.cbct_path).astype(np.float32)
    else:
        import nibabel as nib
        cbct_hu = nib.load(cfg.cbct_path).get_fdata().astype(np.float32)

    print(f"  Shape: {cbct_hu.shape}, HU range: [{cbct_hu.min():.0f}, {cbct_hu.max():.0f}]")

    # Normalize
    cbct_norm = normalize_hu(cbct_hu, cfg.hu_min, cfg.hu_max)

    # Inference
    print("Menjalankan sliding window inference...")
    stride = tuple(p // 2 for p in cfg.patch_size)
    sct_norm = sliding_window_inference(
        model, cbct_norm,
        patch_size=tuple(cfg.patch_size),
        stride=stride,
        device=device
    )

    # Denormalize
    sct_hu = denormalize_hu(sct_norm, cfg.hu_min, cfg.hu_max)
    print(f"✓ sCT selesai. HU range: [{sct_hu.min():.0f}, {sct_hu.max():.0f}]")

    # Simpan output
    os.makedirs(cfg.output_dir, exist_ok=True)
    out_npy = os.path.join(cfg.output_dir, 'sct.npy')
    np.save(out_npy, sct_hu)
    print(f"✓ Disimpan: {out_npy}")

    # Simpan NIfTI jika diminta
    if cfg.save_nifti:
        try:
            import nibabel as nib
            if cfg.cbct_path.endswith('.nii.gz') or cfg.cbct_path.endswith('.nii'):
                ref = nib.load(cfg.cbct_path)
                img = nib.Nifti1Image(sct_hu, ref.affine, ref.header)
            else:
                img = nib.Nifti1Image(sct_hu, np.eye(4))
            out_nii = os.path.join(cfg.output_dir, 'sct.nii.gz')
            nib.save(img, out_nii)
            print(f"✓ NIfTI disimpan: {out_nii}")
        except Exception as e:
            print(f"  ⚠ Gagal simpan NIfTI: {e}")

    # Evaluasi vs ground truth (opsional)
    if cfg.pct_path:
        print(f"\nEvaluasi vs ground truth: {cfg.pct_path}")
        if cfg.pct_path.endswith('.npy'):
            pct_hu = np.load(cfg.pct_path).astype(np.float32)
        else:
            pct_hu = nib.load(cfg.pct_path).get_fdata().astype(np.float32)

        metrics = compute_metrics(sct_hu, pct_hu)

        # Per-region MAE
        air_mask  = (pct_hu < -500)
        soft_mask = (pct_hu >= -500) & (pct_hu < 200)
        bone_mask = (pct_hu >= 200)

        diff = np.abs(sct_hu - pct_hu)
        mae_air  = float(diff[air_mask].mean())  if air_mask.any()  else 0
        mae_soft = float(diff[soft_mask].mean()) if soft_mask.any() else 0
        mae_bone = float(diff[bone_mask].mean()) if bone_mask.any() else 0

        print(f"\n{'─'*45}")
        print(f"  MAE (keseluruhan)  : {metrics['mae_hu']:8.2f} HU")
        print(f"  MAE (udara)        : {mae_air:8.2f} HU")
        print(f"  MAE (jaringan lunak): {mae_soft:8.2f} HU")
        print(f"  MAE (tulang)       : {mae_bone:8.2f} HU")
        print(f"  SSIM               : {metrics['ssim']:8.4f}")
        print(f"  PSNR               : {metrics['psnr']:8.2f} dB")
        print(f"{'─'*45}")

        # Simpan hasil evaluasi
        with open(os.path.join(cfg.output_dir, 'metrics.txt'), 'w') as f:
            f.write(f"MAE_overall  = {metrics['mae_hu']:.2f} HU\n")
            f.write(f"MAE_air      = {mae_air:.2f} HU\n")
            f.write(f"MAE_soft     = {mae_soft:.2f} HU\n")
            f.write(f"MAE_bone     = {mae_bone:.2f} HU\n")
            f.write(f"SSIM         = {metrics['ssim']:.4f}\n")
            f.write(f"PSNR         = {metrics['psnr']:.2f} dB\n")
        print(f"✓ Metrics disimpan: {cfg.output_dir}/metrics.txt")

    return sct_hu


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Inference CBCT → sCT')

    parser.add_argument('--cbct_path',   type=str, required=True,
                        help='Path ke CBCT (.npy atau .nii.gz)')
    parser.add_argument('--checkpoint',  type=str, required=True,
                        help='Path ke model checkpoint (.pth)')
    parser.add_argument('--output_dir',  type=str, default='./output_sct')
    parser.add_argument('--pct_path',    type=str, default='',
                        help='(Opsional) Path ke Planning CT untuk evaluasi')
    parser.add_argument('--patch_size',  type=int, nargs=3, default=[64, 64, 64])
    parser.add_argument('--base_ch',     type=int, default=32)
    parser.add_argument('--hu_min',      type=float, default=-1000.0)
    parser.add_argument('--hu_max',      type=float, default=3000.0)
    parser.add_argument('--save_nifti',  action='store_true',
                        help='Simpan output juga dalam format NIfTI')

    cfg = parser.parse_args()
    run_inference(cfg)
