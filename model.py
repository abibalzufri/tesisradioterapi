"""
3D U-Net untuk Restorasi Citra CBCT → Planning CT (Synthetic CT)
================================================================
Konteks: Radioterapi - menghasilkan Synthetic CT (sCT) dari CBCT
         agar setara kualitas CT Simulator / Planning CT

Arsitektur:
  - Encoder: 4 level downsampling dengan residual blocks
  - Bottleneck: Dilated convolutions untuk menangkap konteks global
  - Decoder: 4 level upsampling dengan skip connections
  - Output: Single-channel HU (Hounsfield Unit) image

Loss Function:
  - L1 (MAE) + Perceptual/Feature loss + SSIM loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16


# ─────────────────────────────────────────────
# BUILDING BLOCKS
# ─────────────────────────────────────────────

class ConvBnReLU(nn.Module):
    """Conv3d + BatchNorm3d + LeakyReLU"""
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel, stride=stride,
                      padding=padding if dilation == 1 else dilation,
                      dilation=dilation, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock3D(nn.Module):
    """Residual block dengan dua ConvBnReLU + shortcut"""
    def __init__(self, ch):
        super().__init__()
        self.conv1 = ConvBnReLU(ch, ch)
        self.conv2 = nn.Sequential(
            nn.Conv3d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(ch)
        )
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.relu(out + residual)
        return out


class EncoderBlock(nn.Module):
    """Encoder block: ResidualBlock + MaxPool3d downsampling"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv_in = ConvBnReLU(in_ch, out_ch)
        self.res    = ResidualBlock3D(out_ch)
        self.pool   = nn.MaxPool3d(2)

    def forward(self, x):
        x = self.conv_in(x)
        skip = self.res(x)       # simpan untuk skip connection
        out  = self.pool(skip)
        return out, skip


class Bottleneck(nn.Module):
    """Bottleneck dengan dilated convolutions"""
    def __init__(self, ch):
        super().__init__()
        self.d1 = ConvBnReLU(ch, ch, dilation=1)
        self.d2 = ConvBnReLU(ch, ch, dilation=2, padding=2)
        self.d4 = ConvBnReLU(ch, ch, dilation=4, padding=4)
        self.d8 = ConvBnReLU(ch, ch, dilation=8, padding=8)
        self.fuse = ConvBnReLU(ch * 4, ch)

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(x)
        d4 = self.d4(x)
        d8 = self.d8(x)
        out = torch.cat([d1, d2, d4, d8], dim=1)
        return self.fuse(out)


class DecoderBlock(nn.Module):
    """Decoder block: Upsample + concat skip + ResidualBlock"""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBnReLU(out_ch + skip_ch, out_ch)
        self.res  = ResidualBlock3D(out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # pad jika ukuran tidak sama persis
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return self.res(x)


class AttentionGate(nn.Module):
    """Attention gate untuk fokus pada region anatomi relevan"""
    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.Wg = nn.Conv3d(g_ch, inter_ch, 1)
        self.Wx = nn.Conv3d(x_ch, inter_ch, 1)
        self.psi = nn.Sequential(
            nn.Conv3d(inter_ch, 1, 1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.Wg(g)
        x1 = self.Wx(x)
        if g1.shape != x1.shape:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='trilinear', align_corners=False)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


# ─────────────────────────────────────────────
# 3D U-NET UTAMA
# ─────────────────────────────────────────────

class UNet3D_CBCT(nn.Module):
    """
    3D Attention U-Net untuk CBCT → sCT (Synthetic CT)

    Input  : (B, 1, D, H, W) - CBCT patch, HU normalized ke [-1, 1]
    Output : (B, 1, D, H, W) - Predicted sCT, HU normalized ke [-1, 1]

    Channels per level: [32, 64, 128, 256] → bottleneck: 512
    """
    def __init__(self, in_ch=1, out_ch=1, base_ch=32):
        super().__init__()
        ch = base_ch  # 32

        # ── Encoder ──
        self.enc1 = EncoderBlock(in_ch,  ch)       # → 32
        self.enc2 = EncoderBlock(ch,     ch*2)     # → 64
        self.enc3 = EncoderBlock(ch*2,   ch*4)     # → 128
        self.enc4 = EncoderBlock(ch*4,   ch*8)     # → 256

        # ── Bottleneck ──
        self.bottleneck = Bottleneck(ch*16)         # 512
        self.bridge = ConvBnReLU(ch*8, ch*16)       # bridge enc4→bottleneck

        # ── Attention Gates ──
        self.att4 = AttentionGate(ch*16, ch*8,  ch*4)
        self.att3 = AttentionGate(ch*8,  ch*4,  ch*2)
        self.att2 = AttentionGate(ch*4,  ch*2,  ch)
        self.att1 = AttentionGate(ch*2,  ch,    ch//2)

        # ── Decoder ──
        self.dec4 = DecoderBlock(ch*16, ch*8,  ch*8)
        self.dec3 = DecoderBlock(ch*8,  ch*4,  ch*4)
        self.dec2 = DecoderBlock(ch*4,  ch*2,  ch*2)
        self.dec1 = DecoderBlock(ch*2,  ch,    ch)

        # ── Output Head ──
        self.out_conv = nn.Sequential(
            ConvBnReLU(ch, ch),
            nn.Conv3d(ch, out_ch, 1),
            nn.Tanh()   # output [-1, 1], de-normalize ke HU saat inference
        )

    def forward(self, x):
        # Encoder
        x1, skip1 = self.enc1(x)    # skip1: (B,32,D,H,W)
        x2, skip2 = self.enc2(x1)   # skip2: (B,64,D/2,H/2,W/2)
        x3, skip3 = self.enc3(x2)   # skip3: (B,128,D/4,...)
        x4, skip4 = self.enc4(x3)   # skip4: (B,256,D/8,...)

        # Bottleneck
        b = self.bridge(x4)
        b = self.bottleneck(b)       # (B,512,D/16,...)

        # Decoder + Attention
        s4 = self.att4(b, skip4)
        d4 = self.dec4(b, s4)

        s3 = self.att3(d4, skip3)
        d3 = self.dec3(d4, s3)

        s2 = self.att2(d3, skip2)
        d2 = self.dec2(d3, s2)

        s1 = self.att1(d2, skip1)
        d1 = self.dec1(d2, s1)

        return self.out_conv(d1)


# ─────────────────────────────────────────────
# DISCRIMINATOR (untuk GAN training opsional)
# ─────────────────────────────────────────────

class PatchDiscriminator3D(nn.Module):
    """
    3D PatchGAN Discriminator
    Mengevaluasi realisme patch lokal (bukan seluruh volume)
    """
    def __init__(self, in_ch=2):  # concat CBCT + sCT
        super().__init__()
        self.model = nn.Sequential(
            # (B,2,D,H,W) → (B,64,D/2,...)
            nn.Conv3d(in_ch, 64,  4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # → (B,128,...)
            nn.Conv3d(64,  128, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # → (B,256,...)
            nn.Conv3d(128, 256, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # → (B,512,...) stride=1
            nn.Conv3d(256, 512, 4, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(512),
            nn.LeakyReLU(0.2, inplace=True),
            # Output patch score
            nn.Conv3d(512, 1, 4, stride=1, padding=1)
        )

    def forward(self, cbct, sct):
        x = torch.cat([cbct, sct], dim=1)
        return self.model(x)


# ─────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    model = UNet3D_CBCT(in_ch=1, out_ch=1, base_ch=32).to(device)
    disc  = PatchDiscriminator3D(in_ch=2).to(device)

    # Patch 64³ (typical untuk 3D training)
    x = torch.randn(1, 1, 64, 64, 64).to(device)
    y = model(x)

    print(f"Input  shape : {x.shape}")
    print(f"Output shape : {y.shape}")
    print(f"Output range : [{y.min():.3f}, {y.max():.3f}]")

    score = disc(x, y)
    print(f"Disc output  : {score.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params : {total_params:,}")
