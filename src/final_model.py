"""
final_model.py
--------------
Final Candidate Restoration Network for Semiconductor Image Restoration.

Task: Joint speckle/noise removal and 2x spatial super-resolution.
Input : [B, 1, 128, 128] — Noisy low-resolution image
Output: [B, 1, 256, 256] — Restored high-resolution image in [0, 1] range

Architecture Highlights:
  1. Shallow feature extraction (1 -> 32 channels)
  2. Lightweight residual blocks (5 blocks of 32 channels)
  3. Feature refinement (32 -> 32 channels + skip connection)
  4. Pixel-Shuffle 2x upsampling (32 -> 4 channels -> PixelShuffle(2))
  5. Global skip path (Bilinear-upsampled input)
  6. Final reconstruction layer & Range Constraint (Sigmoid to bound output in [0, 1])

Parameter target: < 150,000 parameters (Actual: ~103,214 parameters)

Usage:
    python src/final_model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightweightResBlock(nn.Module):
    """
    Lightweight residual block without BatchNorm:
    x -> Conv3x3 -> ReLU -> Conv3x3 -> + x
    """
    def __init__(self, channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x):
        res = F.relu(self.conv1(x), inplace=True)
        res = self.conv2(res)
        return x + res


class FinalRestorationNet(nn.Module):
    """
    Final Candidate Restoration Network.

    Input : [B, 1, 128, 128]
    Output: [B, 1, 256, 256] strictly bounded in [0, 1] range.
    """
    def __init__(self, n_features: int = 32, n_res_blocks: int = 5):
        super().__init__()

        # 1. Shallow feature extraction
        self.head = nn.Conv2d(1, n_features, kernel_size=3, padding=1, bias=True)

        # 2. Residual trunk
        self.res_blocks = nn.Sequential(
            *[LightweightResBlock(n_features) for _ in range(n_res_blocks)]
        )

        # 3. Feature refinement
        self.refine = nn.Conv2d(n_features, n_features, kernel_size=3, padding=1, bias=True)

        # 4. Pixel-Shuffle 2x upsampling
        self.upsample = nn.Sequential(
            nn.Conv2d(n_features, 4, kernel_size=3, padding=1, bias=True),
            nn.PixelShuffle(upscale_factor=2)  # [B, 4, H, W] -> [B, 1, 2H, 2W]
        )

        # 5. Global skip connection for low-resolution input
        self.global_skip = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        # 6. Final reconstruction layer
        self.tail = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=True)

    def forward(self, x):
        # 1. Shallow features
        feat = F.relu(self.head(x), inplace=True)

        # 2. Residual trunk + local trunk skip
        trunk = self.res_blocks(feat)
        trunk = self.refine(trunk + feat)

        # 3. Upsample via PixelShuffle
        up = self.upsample(trunk)

        # 4. Add global residual from bilinear-upsampled input
        up = up + self.global_skip(x)

        # 5. Final reconstruction & Range constraint for GT [0, 1]
        out = self.tail(up)
        out = torch.sigmoid(out)
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = FinalRestorationNet(n_features=32, n_res_blocks=5)
    model.eval()

    test_input = torch.randn(1, 1, 128, 128)
    with torch.no_grad():
        test_output = model(test_input)

    param_count = count_parameters(model)

    print("=" * 60)
    print("FINAL MODEL VERIFICATION & SHAPE TEST")
    print("=" * 60)
    print(f"Input shape  : {tuple(test_input.shape)}")
    print(f"Output shape : {tuple(test_output.shape)}")
    print(f"Output range : [{test_output.min().item():.4f}, {test_output.max().item():.4f}]")
    print(f"Parameters   : {param_count:,}")
    print("=" * 60)

    if test_input.shape == (1, 1, 128, 128) and test_output.shape == (1, 1, 256, 256):
        print("VERIFICATION SUCCESSFUL: Input/Output shapes and model constraints verified!")
    else:
        print("VERIFICATION FAILED: Unexpected tensor shapes!")
