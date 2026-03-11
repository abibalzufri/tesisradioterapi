# 3D U-Net CBCT → Synthetic CT (sCT)
## Restorasi Citra untuk Radioterapi

---

## Gambaran Arsitektur

```
CBCT Input (1,D,H,W)
        │
  ┌─────▼──────────────────────────────────────────────┐
  │ ENCODER                                             │
  │  enc1: Conv+Res → 32ch  ──────────────── skip1     │
  │    ↓ MaxPool                                        │
  │  enc2: Conv+Res → 64ch  ──────────────── skip2     │
  │    ↓ MaxPool                                        │
  │  enc3: Conv+Res → 128ch ──────────────── skip3     │
  │    ↓ MaxPool                                        │
  │  enc4: Conv+Res → 256ch ──────────────── skip4     │
  │    ↓ MaxPool                                        │
  ├─────────────────────────────────────────────────────┤
  │ BOTTLENECK (Dilated Conv: d=1,2,4,8) → 512ch        │
  ├─────────────────────────────────────────────────────┤
  │ DECODER (+ Attention Gates)                         │
  │  dec4: Upsample + Att(skip4) → 256ch               │
  │  dec3: Upsample + Att(skip3) → 128ch               │
  │  dec2: Upsample + Att(skip2) → 64ch                │
  │  dec1: Upsample + Att(skip1) → 32ch                │
  └─────▼──────────────────────────────────────────────┘
        │ Conv 1×1 + Tanh
  sCT Output (1,D,H,W)  [normalized -1 to 1]
```

---

## Struktur File

```
cbct_restoration/
├── model.py        ← Arsitektur 3D Attention U-Net + PatchGAN Discriminator
├── losses.py       ← MAE + SSIM3D + Gradient + HU-Region + GAN loss
├── dataset.py      ← CBCTPCTDataset, preprocessing, augmentasi
├── train.py        ← Training loop, evaluasi, checkpoint
├── inference.py    ← Sliding window inference pada volume penuh
└── requirements.txt
```

---

## Instalasi

```bash
pip install -r requirements.txt
```

---

## Struktur Data

```
data/
├── patient_001/
│   ├── cbct.npy    ← CBCT volume (D×H×W), HU
│   └── pct.npy     ← Planning CT volume (D×H×W), HU  [sudah co-registered]
├── patient_002/
│   └── ...
```

**Format yang didukung:** `.npy` (direkomendasikan) atau `.nii` / `.nii.gz`

> **Penting:** CBCT dan Planning CT harus sudah **diregistrasi** (rigid/deformable)
> sebelum training. Gunakan tools seperti Elastix, ANTs, atau plastimatch.

---

## Training

### Tanpa GAN (supervised saja, lebih stabil):
```bash
python train.py \
  --data_root    ./data \
  --save_dir     ./checkpoints \
  --epochs       200 \
  --batch_size   2 \
  --patch_size   64 64 64 \
  --lr           2e-4
```

### Dengan GAN (kualitas tekstur lebih tinggi):
```bash
python train.py \
  --data_root  ./data \
  --save_dir   ./checkpoints_gan \
  --epochs     200 \
  --use_gan \
  --lambda_gan 1.0
```

### Resume training:
```bash
python train.py --data_root ./data --resume ./checkpoints/epoch_0100.pth
```

---

## Inference

### Konversi CBCT → sCT:
```bash
python inference.py \
  --cbct_path   ./patient_new/cbct.npy \
  --checkpoint  ./checkpoints/best_model.pth \
  --output_dir  ./output_sct \
  --save_nifti
```

### Evaluasi vs Planning CT ground truth:
```bash
python inference.py \
  --cbct_path  ./patient/cbct.npy \
  --checkpoint ./checkpoints/best_model.pth \
  --pct_path   ./patient/pct.npy \
  --output_dir ./eval_output
```

---

## Metrik Evaluasi

| Metrik | Keterangan | Target Klinis |
|--------|------------|---------------|
| MAE overall | Mean Absolute Error (HU) keseluruhan | < 40 HU |
| MAE soft tissue | MAE jaringan lunak [-500, 200) HU | < 30 HU |
| MAE bone | MAE tulang (≥200 HU) | < 60 HU |
| SSIM | Structural Similarity (0–1) | > 0.90 |
| PSNR | Peak Signal-to-Noise Ratio (dB) | > 28 dB |

---

## Loss Functions

| Loss | Bobot Default | Tujuan |
|------|---------------|--------|
| MAE (L1) | λ=10 | Akurasi HU absolut |
| SSIM 3D | λ=5 | Preservasi struktur & kontras |
| Gradient | λ=2 | Ketajaman tepi organ |
| HU-Region | λ=3 | Penalti khusus tulang (3×) |
| GAN | λ=1 | Realisme tekstur (opsional) |

---

## Konfigurasi Hardware

| Penggunaan | VRAM | Batch | Patch |
|------------|------|-------|-------|
| Minimal (1 GPU, 8GB) | ~7 GB | 1 | 64³ |
| Direkomendasikan (1 GPU, 24GB) | ~20 GB | 2–4 | 96³ |
| Multi-GPU | DDP | 4+ | 96³–128³ |

---

## Catatan Klinis

- **sCT untuk dosimetri:** MAE < 40 HU sudah diterima untuk perencanaan dosis (literatur menunjukkan perbedaan dosis < 1% jika MAE < 30 HU).
- **Registrasi:** Kualitas registrasi CBCT↔pCT sangat menentukan kualitas training. Deformable image registration (DIR) lebih baik untuk area deformable (abdomen, pelvis).
- **Rentang HU:** Model menggunakan clip [-1000, 3000] HU. Pastikan implant logam di-handle (metal artifact reduction) sebelum training.
- **Validasi:** Selalu validasi sCT dengan dosimetri 3D menggunakan TPS (Eclipse, RayStation, dsb.) sebelum penggunaan klinis.
