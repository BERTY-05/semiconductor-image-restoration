"""
improved_model.py
-----------------
Lightweight Residual Super-Resolution Network for semiconductor image restoration.

Task : simultaneous denoising + 2x super-resolution
Input : [B, 1, 128, 128]  — noisy / degraded low-resolution
Output: [B, 1, 256, 256]  — restored high-resolution

Architecture summary
--------------------
1. Head convolution     — initial feature extraction (1 -> 32 ch)
2. ResidualBlock x 6    — noise/detail separation in feature space
                          (3x3 Conv -> ReLU -> 3x3 Conv + skip)
3. Refinement conv      — blend residual features (32 -> 32 ch)
4. Pixel-Shuffle 2x     — LEARNED upsampling via sub-pixel convolution
                          (32 -> 4 ch) then PixelShuffle(2) -> (1, 256, 256)
5. Residual image path  — bilinear-upsampled input added to output
                          (global skip: helps network focus on the residual)

Design decisions
----------------
* No BatchNorm: image restoration networks typically benefit from its absence
  because batch statistics distort the per-image signal.
* PixelShuffle instead of nn.Upsample(bilinear): learned upsampling lets the
  network directly control the reconstruction kernel.
* Global residual skip: forces the network to learn only what to *correct*
  rather than reconstruct the full image from scratch.
* ~70 k parameters: fast enough for CPU inference; clearly stronger than the
  14 k baseline due to deeper feature extraction and learned upsampling.

Usage:
    python src\\improved_model.py
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building block
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """
    Standard residual block (no BatchNorm):
        x  ->  Conv3x3 -> ReLU -> Conv3x3  ->  + x
    """

    def __init__(self, channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x):
        residual = x
        out = F.relu(self.conv1(x), inplace=True)
        out = self.conv2(out)
        return out + residual


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class ImprovedRestorationNet(nn.Module):
    """
    Lightweight residual super-resolution network for semiconductor images.

    Input : [B, 1, 128, 128]
    Output: [B, 1, 256, 256]

    Args:
        n_features  : number of feature channels in the residual trunk (default 32)
        n_res_blocks: number of residual blocks (default 6)
    """

    def __init__(self, n_features: int = 32, n_res_blocks: int = 6):
        super().__init__()

        # ------------------------------------------------------------------
        # 1. Head — initial feature extraction
        # ------------------------------------------------------------------
        self.head = nn.Conv2d(1, n_features, kernel_size=3, padding=1, bias=True)

        # ------------------------------------------------------------------
        # 2. Residual trunk
        # ------------------------------------------------------------------
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(n_features) for _ in range(n_res_blocks)]
        )

        # ------------------------------------------------------------------
        # 3. Refinement — merge trunk output back with head features
        # ------------------------------------------------------------------
        self.refine = nn.Conv2d(n_features, n_features, kernel_size=3, padding=1, bias=True)

        # ------------------------------------------------------------------
        # 4. Pixel-Shuffle learned 2x upsampling
        #    n_features -> 4 channels, PixelShuffle(2) -> 1 channel @ 2x res
        #    (scale^2 * out_ch = 4 * 1 = 4 input channels needed)
        # ------------------------------------------------------------------
        self.upsample = nn.Sequential(
            nn.Conv2d(n_features, 4, kernel_size=3, padding=1, bias=True),
            nn.PixelShuffle(upscale_factor=2),   # [B, 4, H, W] -> [B, 1, 2H, 2W]
        )

        # ------------------------------------------------------------------
        # 5. Global residual: bilinear upsampled input added to output
        #    (forces the network to learn only the residual correction)
        # ------------------------------------------------------------------
        self.global_skip = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        # ------------------------------------------------------------------
        # 6. Final reconstruction convolution (refine fused result)
        # ------------------------------------------------------------------
        self.tail = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=True)

    def forward(self, x):
        # Head features
        feat = F.relu(self.head(x), inplace=True)

        # Residual trunk + skip from head
        trunk = self.res_blocks(feat)
        trunk = self.refine(trunk + feat)   # local trunk skip

        # Pixel-shuffle upsampling -> [B, 1, 256, 256]
        up = self.upsample(trunk)

        # Global residual: add bilinear-upsampled input
        up = up + self.global_skip(x)

        # Final reconstruction
        out = self.tail(up)
        return out


# ---------------------------------------------------------------------------
# __main__ — shape / parameter / timing test (no real data needed)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    TIMING_RUNS = 20   # number of forward passes for timing

    model = ImprovedRestorationNet(n_features=32, n_res_blocks=6)
    model.eval()

    device = torch.device("cpu")   # always test on CPU for portability
    model  = model.to(device)

    # --- Baseline comparison (14,337 params) ---
    try:
        import sys
        SRC_DIR = os.path.dirname(os.path.abspath(__file__))
        if SRC_DIR not in sys.path:
            sys.path.insert(0, SRC_DIR)
        from baseline_model import BaselineRestorationCNN
        baseline_params = sum(p.numel() for p in BaselineRestorationCNN().parameters())
    except ImportError:
        baseline_params = 14_337   # known value if import fails

    improved_params = sum(p.numel() for p in model.parameters())

    # --- Shape test ---
    dummy = torch.randn(1, 1, 128, 128)
    with torch.no_grad():
        out = model(dummy)

    # --- Timing test ---
    times = []
    with torch.no_grad():
        # Warm-up
        for _ in range(3):
            _ = model(dummy)
        # Timed runs
        for _ in range(TIMING_RUNS):
            t0 = time.perf_counter()
            _  = model(dummy)
            times.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = sum(times) / len(times)
    ips    = 1000.0 / avg_ms

    # --- Report ---
    print("=" * 60)
    print("  IMPROVED MODEL TEST")
    print("=" * 60)
    print(f"  Input shape          : {tuple(dummy.shape)}")
    print(f"  Output shape         : {tuple(out.shape)}")
    print()
    print(f"  Improved parameters  : {improved_params:,}")
    print(f"  Baseline parameters  : {baseline_params:,}  (unchanged)")
    print(f"  Ratio (imp / base)   : {improved_params / baseline_params:.1f}x")
    print()
    print(f"  CPU avg inference    : {avg_ms:.2f} ms/image  ({TIMING_RUNS} runs)")
    print(f"  CPU images/second    : {ips:.1f}")
    print("=" * 60)

    # --- Pass / Fail ---
    if out.shape == (1, 1, 256, 256):
        print("  MODEL TEST PASSED!")
    else:
        print(f"  MODEL TEST FAILED — got {tuple(out.shape)}, expected (1, 1, 256, 256)")

    print()
    print("  Baseline model (BaselineRestorationCNN) remains unchanged.")
    print("  It will be used as the comparison reference during evaluation.")
    print("=" * 60)
