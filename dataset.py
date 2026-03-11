"""
Dataset & Preprocessing Pipeline untuk CBCT → sCT
===================================================
Menangani:
- Paired CBCT / Planning CT (NIfTI / DICOM)
- Registrasi (asumsi sudah diregistrasi, atau rigid alignment)
- Normalisasi HU
- Patch extraction 3D (sliding window / random sampling)
- Augmentasi (flip, rotasi kecil)
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import random


# ─────────────────────────────────────────────
# HU NORMALIZATION
# ─────────────────────────────────────────────

HU_MIN  = -1000.0   # udara
HU_MAX  =  3000.0   # tulang keras / implant

def normalize_hu(volume: np.ndarray,
                 hu_min: float = HU_MIN,
                 hu_max: float = HU_MAX) -> np.ndarray:
    """Clip HU ke [hu_min, hu_max] lalu normalisasi ke [-1, 1]"""
    volume = np.clip(volume, hu_min, hu_max)
    volume = (volume - hu_min) / (hu_max - hu_min)  # [0, 1]
    volume = volume * 2.0 - 1.0                      # [-1, 1]
    return volume.astype(np.float32)


def denormalize_hu(volume: np.ndarray,
                   hu_min: float = HU_MIN,
                   hu_max: float = HU_MAX) -> np.ndarray:
    """Kembalikan dari [-1, 1] ke HU asli"""
    volume = (volume + 1.0) / 2.0                    # [0, 1]
    volume = volume * (hu_max - hu_min) + hu_min      # HU
    return volume.astype(np.float32)


# ─────────────────────────────────────────────
# PATCH EXTRACTION
# ─────────────────────────────────────────────

def extract_patch(cbct: np.ndarray,
                  pct:  np.ndarray,
                  patch_size: tuple = (64, 64, 64),
                  mode: str = 'random') -> tuple:
    """
    Ekstrak patch 3D dari pasangan (CBCT, pCT)

    mode:
      'random'  - posisi acak (training)
      'center'  - tengah volume (validasi cepat)
    """
    D, H, W = cbct.shape
    pd, ph, pw = patch_size

    if mode == 'center':
        z = (D - pd) // 2
        y = (H - ph) // 2
        x = (W - pw) // 2
    else:
        z = random.randint(0, max(D - pd, 0))
        y = random.randint(0, max(H - ph, 0))
        x = random.randint(0, max(W - pw, 0))

    cbct_patch = cbct[z:z+pd, y:y+ph, x:x+pw]
    pct_patch  = pct [z:z+pd, y:y+ph, x:x+pw]
    return cbct_patch, pct_patch


def pad_to_size(volume: np.ndarray,
                target_size: tuple = (64, 64, 64)) -> np.ndarray:
    """Pad volume 3D agar minimal target_size"""
    pads = []
    for i, (cur, tgt) in enumerate(zip(volume.shape, target_size)):
        diff = max(tgt - cur, 0)
        pads.append((diff // 2, diff - diff // 2))
    return np.pad(volume, pads, mode='reflect')


# ─────────────────────────────────────────────
# AUGMENTATION
# ─────────────────────────────────────────────

def augment_pair(cbct: np.ndarray, pct: np.ndarray) -> tuple:
    """
    Augmentasi konsisten pada pasangan CBCT / pCT
    - Random flip pada 3 axis
    - Rotasi 90° kecil (opsional)
    """
    for axis in [0, 1, 2]:
        if random.random() > 0.5:
            cbct = np.flip(cbct, axis=axis)
            pct  = np.flip(pct,  axis=axis)

    # Rotasi 90° multipel pada slice axial (preservasi anatomi)
    k = random.choice([0, 1, 2, 3])
    if k > 0:
        cbct = np.rot90(cbct, k=k, axes=(1, 2))
        pct  = np.rot90(pct,  k=k, axes=(1, 2))

    return cbct.copy(), pct.copy()


# ─────────────────────────────────────────────
# DATASET CLASS
# ─────────────────────────────────────────────

class CBCTPCTDataset(Dataset):
    """
    Dataset untuk pasangan CBCT / Planning CT

    Struktur folder yang diharapkan:
    ─ data_root/
      ├── patient_001/
      │   ├── cbct.npy    (atau cbct.nii.gz)
      │   └── pct.npy
      ├── patient_002/
      │   └── ...

    Mendukung .npy (direkomendasikan untuk kecepatan)
    dan .nii / .nii.gz (via nibabel opsional)
    """

    def __init__(self,
                 data_root: str,
                 patch_size: tuple = (64, 64, 64),
                 patches_per_volume: int = 16,
                 mode: str = 'train',   # 'train' | 'val' | 'test'
                 augment: bool = True,
                 hu_min: float = HU_MIN,
                 hu_max: float = HU_MAX):

        self.data_root  = data_root
        self.patch_size = patch_size
        self.patches_per_volume = patches_per_volume
        self.mode       = mode
        self.augment    = augment and (mode == 'train')
        self.hu_min     = hu_min
        self.hu_max     = hu_max

        # Cari semua pasangan
        self.pairs = self._find_pairs()
        print(f"[{mode.upper()}] Ditemukan {len(self.pairs)} pasangan CBCT/pCT")

    def _find_pairs(self):
        """Cari pasangan CBCT-pCT di direktori"""
        pairs = []
        if not os.path.isdir(self.data_root):
            return pairs
        for patient_id in sorted(os.listdir(self.data_root)):
            pdir = os.path.join(self.data_root, patient_id)
            if not os.path.isdir(pdir):
                continue
            cbct_path = self._find_file(pdir, ['cbct.npy', 'cbct.nii.gz', 'cbct.nii'])
            pct_path  = self._find_file(pdir, ['pct.npy',  'ct.npy', 'pct.nii.gz',
                                                'ct.nii.gz', 'pct.nii'])
            if cbct_path and pct_path:
                pairs.append((cbct_path, pct_path))
        return pairs

    def _find_file(self, directory, candidates):
        for name in candidates:
            p = os.path.join(directory, name)
            if os.path.exists(p):
                return p
        return None

    def _load_volume(self, path: str) -> np.ndarray:
        """Muat volume dari .npy atau .nii.gz"""
        if path.endswith('.npy'):
            vol = np.load(path).astype(np.float32)
        elif path.endswith('.nii.gz') or path.endswith('.nii'):
            import nibabel as nib
            vol = nib.load(path).get_fdata().astype(np.float32)
        else:
            raise ValueError(f"Format tidak dikenal: {path}")
        return vol

    def __len__(self):
        return len(self.pairs) * self.patches_per_volume

    def __getitem__(self, idx):
        # Tentukan pasangan mana
        pair_idx = idx % len(self.pairs)
        cbct_path, pct_path = self.pairs[pair_idx]

        # Load & normalize
        cbct = normalize_hu(self._load_volume(cbct_path), self.hu_min, self.hu_max)
        pct  = normalize_hu(self._load_volume(pct_path),  self.hu_min, self.hu_max)

        # Pad jika terlalu kecil
        cbct = pad_to_size(cbct, self.patch_size)
        pct  = pad_to_size(pct,  self.patch_size)

        # Extract patch
        patch_mode = 'random' if self.mode == 'train' else 'center'
        cbct_p, pct_p = extract_patch(cbct, pct, self.patch_size, mode=patch_mode)

        # Augmentasi
        if self.augment:
            cbct_p, pct_p = augment_pair(cbct_p, pct_p)

        # Tambah channel dim → (1, D, H, W)
        cbct_t = torch.from_numpy(cbct_p).unsqueeze(0)
        pct_t  = torch.from_numpy(pct_p ).unsqueeze(0)

        return {'cbct': cbct_t, 'pct': pct_t,
                'pair_idx': pair_idx}


# ─────────────────────────────────────────────
# DATA LOADERS
# ─────────────────────────────────────────────

def get_dataloaders(data_root: str,
                    patch_size: tuple = (64, 64, 64),
                    patches_per_volume: int = 16,
                    batch_size: int = 2,
                    num_workers: int = 4,
                    val_split: float = 0.2):
    """
    Buat DataLoader untuk train & validasi.

    Asumsi semua pasien ada di data_root/.
    Split dilakukan berdasarkan pasien (tidak campur patch).
    """
    all_pairs = CBCTPCTDataset(
        data_root, patch_size, 1, mode='train', augment=False
    ).pairs

    n_val   = max(1, int(len(all_pairs) * val_split))
    n_train = len(all_pairs) - n_val

    # Simpan pair list untuk masing-masing split
    train_pairs = all_pairs[:n_train]
    val_pairs   = all_pairs[n_train:]

    class SubsetDataset(CBCTPCTDataset):
        def __init__(self, pairs, **kwargs):
            super().__init__(**kwargs)
            self.pairs = pairs

    train_ds = SubsetDataset(
        train_pairs, data_root=data_root, patch_size=patch_size,
        patches_per_volume=patches_per_volume, mode='train', augment=True
    )
    val_ds = SubsetDataset(
        val_pairs, data_root=data_root, patch_size=patch_size,
        patches_per_volume=4, mode='val', augment=False
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=1,
                              shuffle=False, num_workers=num_workers)

    return train_loader, val_loader


# ─────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Buat dummy data untuk uji
    dummy_root = "/tmp/dummy_data"
    for pid in ["patient_001", "patient_002"]:
        pdir = os.path.join(dummy_root, pid)
        os.makedirs(pdir, exist_ok=True)
        cbct = np.random.uniform(-1000, 1000, (128, 128, 100)).astype(np.float32)
        pct  = np.random.uniform(-1000, 1000, (128, 128, 100)).astype(np.float32)
        np.save(os.path.join(pdir, 'cbct.npy'), cbct)
        np.save(os.path.join(pdir, 'pct.npy'),  pct)

    ds = CBCTPCTDataset(dummy_root, patch_size=(64, 64, 64),
                        patches_per_volume=4, mode='train')
    sample = ds[0]
    print(f"CBCT patch: {sample['cbct'].shape}, range [{sample['cbct'].min():.2f}, {sample['cbct'].max():.2f}]")
    print(f"pCT  patch: {sample['pct'].shape},  range [{sample['pct'].min():.2f}, {sample['pct'].max():.2f}]")
    print(f"Dataset length: {len(ds)}")
