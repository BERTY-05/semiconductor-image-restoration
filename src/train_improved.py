"""
train_improved.py
-----------------
Training script for ImprovedRestorationNet on the SEMICON hackathon dataset.

Identical training conditions to train_baseline.py for fair comparison:
  - same dataset / split files
  - batch size 4, epochs 3, lr 1e-4, Adam, L1Loss

Usage (from project root):
    python src\\train_improved.py
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# Resolve project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import KLAImageDataset            # noqa: E402
from improved_model import ImprovedRestorationNet  # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NOISY_DIR       = PROJECT_ROOT / "data" / "train" / "train" / "NoisyLR"
GT_DIR          = PROJECT_ROOT / "data" / "train" / "train" / "GT"
TRAIN_SPLIT     = PROJECT_ROOT / "data" / "train_split.txt"
VAL_SPLIT       = PROJECT_ROOT / "data" / "val_split.txt"
CHECKPOINT_DIR  = PROJECT_ROOT / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "improved_best.pth"

# ---------------------------------------------------------------------------
# Hyper-parameters  (identical to baseline for fair comparison)
# ---------------------------------------------------------------------------
BATCH_SIZE = 4
EPOCHS     = 3
LR         = 1e-4

# ---------------------------------------------------------------------------
# Split-filtered dataset  (mirrors train_baseline.py)
# ---------------------------------------------------------------------------

class SplitDataset(Dataset):
    """
    Wraps KLAImageDataset and filters it to the filenames in a split file.

    Split files contain one 6-digit stem per line (no extension):
        001308
        003187
        ...
    """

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


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    """One full pass over the DataLoader. Returns average loss."""
    model.train(train)
    total_loss = 0.0
    n_batches  = 0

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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        device   = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
    else:
        device   = torch.device("cpu")
        gpu_name = None

    # ------------------------------------------------------------------
    # Datasets & loaders
    # ------------------------------------------------------------------
    print("Loading datasets ...", flush=True)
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

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = ImprovedRestorationNet(n_features=32, n_res_blocks=6).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # ------------------------------------------------------------------
    # Startup banner
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("  IMPROVED MODEL TRAINING")
    print("=" * 60)
    print(f"  Device             : {device}")
    if gpu_name:
        print(f"  GPU                : {gpu_name}")
    print(f"  Training samples   : {len(train_dataset)}")
    print(f"  Validation samples : {len(val_dataset)}")
    print(f"  Batch size         : {BATCH_SIZE}")
    print(f"  Epochs             : {EPOCHS}")
    print(f"  Learning rate      : {LR}")
    print(f"  Model parameters   : {n_params:,}")
    print(f"  Checkpoint path    : {CHECKPOINT_PATH}")
    print("=" * 60)
    print()

    # ------------------------------------------------------------------
    # Optimizer & loss
    # ------------------------------------------------------------------
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.L1Loss()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    best_val_loss  = float("inf")
    training_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        print(f"Epoch [{epoch}/{EPOCHS}]  -- training ...", flush=True)
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True)

        print(f"Epoch [{epoch}/{EPOCHS}]  -- validating ...", flush=True)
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
                },
                CHECKPOINT_PATH,
            )
            print(f"  >> New best model saved  (val_loss: {best_val_loss:.6f})", flush=True)

        print()

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    total_time = time.time() - training_start
    print("=" * 60)
    print("  TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Best validation L1   : {best_val_loss:.6f}")
    print(f"  Checkpoint           : {CHECKPOINT_PATH}")
    print(f"  Total training time  : {total_time:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
