"""
train_final.py
--------------
Training script for FinalRestorationNet on the SEMICON hackathon dataset.

Trains FinalRestorationNet using KLAImageDataset with existing 2880/320 train/val splits.
Loss Function: Combined Restoration Loss (L1 + SSIM Loss)

Usage (from project root):
    python src/train_final.py
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# Resolve project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import KLAImageDataset             # noqa: E402
from final_model import FinalRestorationNet, count_parameters  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NOISY_DIR       = PROJECT_ROOT / "data" / "train" / "train" / "NoisyLR"
GT_DIR          = PROJECT_ROOT / "data" / "train" / "train" / "GT"
TRAIN_SPLIT     = PROJECT_ROOT / "data" / "train_split.txt"
VAL_SPLIT       = PROJECT_ROOT / "data" / "val_split.txt"
CHECKPOINT_DIR  = PROJECT_ROOT / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "final_best.pth"

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 4
EPOCHS     = 3
LR         = 1e-4
SEED       = 42


# ---------------------------------------------------------------------------
# SSIM & Combined Loss
# ---------------------------------------------------------------------------

def create_gaussian_window(window_size=11, sigma=1.5, channels=1):
    _1d = torch.tensor([
        np.exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2))
        for x in range(window_size)
    ], dtype=torch.float32)
    _1d = _1d / _1d.sum()
    _2d = _1d.unsqueeze(1) @ _1d.unsqueeze(0)
    window = _2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)
    return window


class SSIMLoss(nn.Module):
    """
    Differentiable Structural Similarity (SSIM) Loss in PyTorch.
    Returns 1.0 - mean(SSIM_map).
    """
    def __init__(self, window_size=11, sigma=1.5, data_range=1.0):
        super().__init__()
        self.window_size = window_size
        self.data_range = data_range
        self.C1 = (0.01 * data_range) ** 2
        self.C2 = (0.03 * data_range) ** 2
        
        window = create_gaussian_window(window_size, sigma, 1)
        self.register_buffer("window", window)

    def forward(self, img1, img2):
        mu1 = F.conv2d(img1, self.window, padding=self.window_size // 2, groups=1)
        mu2 = F.conv2d(img2, self.window, padding=self.window_size // 2, groups=1)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1 * img1, self.window, padding=self.window_size // 2, groups=1) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, self.window, padding=self.window_size // 2, groups=1) - mu2_sq
        sigma12   = F.conv2d(img1 * img2, self.window, padding=self.window_size // 2, groups=1) - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + self.C1) * (2 * sigma12 + self.C2)) / \
                   ((mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2))

        return 1.0 - ssim_map.mean()


class CombinedRestorationLoss(nn.Module):
    """
    Combined Restoration Loss = L1 Loss + alpha * SSIM Loss
    """
    def __init__(self, l1_weight=1.0, ssim_weight=0.2):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.ssim_loss = SSIMLoss()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight

    def forward(self, pred, target):
        l1 = self.l1_loss(pred, target)
        ssim_val = self.ssim_loss(pred, target)
        return self.l1_weight * l1 + self.ssim_weight * ssim_val


# ---------------------------------------------------------------------------
# Split-filtered dataset
# ---------------------------------------------------------------------------

class SplitDataset(Dataset):
    def __init__(self, noisy_dir, gt_dir, split_file):
        self._full = KLAImageDataset(noisy_dir=noisy_dir, gt_dir=gt_dir)
        split_path = Path(split_file)
        if not split_path.exists():
            raise FileNotFoundError(f"Split file not found: {split_path}")

        stems = set(
            line.strip()
            for line in split_path.read_text().splitlines()
            if line.strip()
        )

        self._indices = []
        for i, (noisy_path, _) in enumerate(self._full.file_pairs):
            if noisy_path.stem in stems:
                self._indices.append(i)

        if len(self._indices) == 0:
            raise ValueError(f"No matching samples found for split file: {split_path}")

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, idx):
        return self._full[self._indices[idx]]


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train(train)
    total_loss = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch_idx, (noisy, gt) in enumerate(loader):
            noisy = noisy.to(device)
            gt    = gt.to(device)

            if train:
                optimizer.zero_grad()

            output = model(noisy)
            loss   = criterion(output, gt)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

            if train and (batch_idx + 1) % 50 == 0:
                print(
                    f"  [batch {batch_idx + 1:>4}/{len(loader)}]  "
                    f"loss: {loss.item():.6f}",
                    flush=True,
                )

    return total_loss / n_batches if n_batches > 0 else float("inf")


def main():
    set_seed(SEED)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu")
        gpu_name = None

    print("Loading datasets...", flush=True)
    train_dataset = SplitDataset(NOISY_DIR, GT_DIR, TRAIN_SPLIT)
    val_dataset   = SplitDataset(NOISY_DIR, GT_DIR, VAL_SPLIT)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = FinalRestorationNet(n_features=32, n_res_blocks=5).to(device)
    param_count = count_parameters(model)
    optimizer   = torch.optim.Adam(model.parameters(), lr=LR)
    criterion   = CombinedRestorationLoss(l1_weight=1.0, ssim_weight=0.2).to(device)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 60)
    print("  FINAL MODEL TRAINING -- SEMICON IMAGE RESTORATION")
    print("=" * 60)
    print(f"  Device            : {device}")
    if gpu_name:
        print(f"  GPU               : {gpu_name}")
    print(f"  Parameters        : {param_count:,}")
    print(f"  Batch size        : {BATCH_SIZE}")
    print(f"  Epochs            : {EPOCHS}")
    print(f"  Learning rate     : {LR}")
    print(f"  Loss Function     : Combined (L1 + 0.2 * SSIM)")
    print(f"  Training samples  : {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Checkpoint path   : {CHECKPOINT_PATH}")
    print("=" * 60)
    print()

    best_val_loss = float("inf")
    training_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        print(f"Epoch [{epoch}/{EPOCHS}] -- training...", flush=True)
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True)

        print(f"Epoch [{epoch}/{EPOCHS}] -- validating...", flush=True)
        val_loss = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

        elapsed = time.time() - epoch_start
        print(
            f"\nEpoch [{epoch}/{EPOCHS}]  "
            f"train_loss: {train_loss:.6f}  "
            f"val_loss: {val_loss:.6f}  "
            f"time: {elapsed:.1f}s",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch":                epoch,
                    "model_state_dict":     model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss":           train_loss,
                    "val_loss":             val_loss,
                    "param_count":          param_count,
                },
                CHECKPOINT_PATH,
            )
            print(f"  >> New best final model saved (val_loss: {best_val_loss:.6f})", flush=True)

        print()

    total_time = time.time() - training_start
    print("=" * 60)
    print("  FINAL MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Best validation loss : {best_val_loss:.6f}")
    print(f"  Parameter Count      : {param_count:,}")
    print(f"  Checkpoint saved to  : {CHECKPOINT_PATH}")
    print(f"  Total training time  : {total_time:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
