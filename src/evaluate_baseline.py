"""
evaluate_baseline.py
--------------------
Evaluates the trained BaselineRestorationCNN on the 320-image validation set.

Produces:
  results/baseline/summary.txt
  results/baseline/metrics.csv
  results/baseline/comparison_*.png

Usage (from project root):
    python src\\evaluate_baseline.py
"""

import sys
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

# ---------------------------------------------------------------------------
# Resolve project root so imports work regardless of CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # C:\Users\berty\SEMICON
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import KLAImageDataset               # noqa: E402
from baseline_model import BaselineRestorationCNN  # noqa: E402
from torch.utils.data import Dataset, DataLoader   # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NOISY_DIR       = PROJECT_ROOT / "data" / "train" / "train" / "NoisyLR"
GT_DIR          = PROJECT_ROOT / "data" / "train" / "train" / "GT"
VAL_SPLIT       = PROJECT_ROOT / "data" / "val_split.txt"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "baseline_best.pth"
RESULTS_DIR     = PROJECT_ROOT / "results" / "baseline"

# Number of representative comparison images to save
NUM_COMPARISONS = 10

# ---------------------------------------------------------------------------
# Check optional dependency: scikit-image
# ---------------------------------------------------------------------------
try:
    from skimage.metrics import structural_similarity as ssim_fn
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    print(
        "\n[WARNING] scikit-image is NOT installed.\n"
        "  SSIM cannot be calculated.\n"
        "  Install it with:  pip install scikit-image\n"
        "  Then re-run this script.\n"
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Matplotlib (for saving comparison images)
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend — safe on all systems
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print(
        "\n[WARNING] matplotlib is NOT installed.\n"
        "  Comparison images cannot be saved.\n"
        "  Install it with:  pip install matplotlib\n"
        "  Then re-run this script.\n"
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def compute_psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio. Both arrays must be in [0, data_range]."""
    mse = np.mean((pred - target) ** 2)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def compute_ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    """Structural Similarity Index using skimage."""
    return float(
        ssim_fn(target, pred, data_range=data_range)
    )


# ---------------------------------------------------------------------------
# Split-filtered dataset (mirrors train_baseline.py)
# ---------------------------------------------------------------------------

class SplitDataset(Dataset):
    """
    Wraps KLAImageDataset and filters it to the filenames listed in a split file.

    Split files contain one 6-digit stem per line (no extension), e.g.:
        001308
        003187
        ...

    Also exposes the ordered list of filenames so callers can associate metrics
    with each image.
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
        self.filenames = []   # ordered list of stems for reporting
        for i, (noisy_path, _gt_path) in enumerate(self._full.file_pairs):
            if noisy_path.stem in stems:
                self._indices.append(i)
                self.filenames.append(noisy_path.stem)

        if len(self._indices) == 0:
            raise ValueError(
                f"No matching samples found for split file: {split_path}"
            )

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, idx):
        return self._full[self._indices[idx]]


# ---------------------------------------------------------------------------
# Comparison image saver
# ---------------------------------------------------------------------------

def save_comparison(
    noisy_np: np.ndarray,
    gt_np: np.ndarray,
    pred_np: np.ndarray,
    filename: str,
    psnr: float,
    ssim: float,
    out_path: Path,
):
    """
    Save a three-panel comparison image:
      LEFT  : degraded NoisyLR input, upscaled to 256x256 for display only
      CENTER: Ground Truth
      RIGHT : Baseline Restored Output
    """
    from PIL import Image as PILImage

    # Upscale noisy to 256x256 for display — nearest-neighbour keeps it honest
    noisy_pil = PILImage.fromarray(
        np.clip(noisy_np * 255.0, 0, 255).astype(np.uint8), mode="L"
    ).resize((256, 256), PILImage.NEAREST)
    noisy_disp = np.array(noisy_pil) / 255.0

    # GT and prediction are already 256x256
    gt_disp   = np.clip(gt_np,   0.0, 1.0)
    pred_disp = np.clip(pred_np, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    titles = [
        f"NoisyLR Input\n(upscaled for display)",
        f"Ground Truth",
        f"Baseline Restored\nPSNR: {psnr:.2f} dB  SSIM: {ssim:.4f}",
    ]
    panels = [noisy_disp, gt_disp, pred_disp]

    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle(f"File: {filename}", fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ------------------------------------------------------------------
    # Device selection
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu")
        gpu_name = None

    # ------------------------------------------------------------------
    # Verify checkpoint exists
    # ------------------------------------------------------------------
    if not CHECKPOINT_PATH.exists():
        print(f"[ERROR] Checkpoint not found: {CHECKPOINT_PATH}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Load model and restore weights
    # ------------------------------------------------------------------
    print(f"Loading checkpoint: {CHECKPOINT_PATH}", flush=True)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    # Validate checkpoint keys
    required_keys = {"epoch", "model_state_dict", "optimizer_state_dict", "train_loss", "val_loss"}
    missing = required_keys - set(checkpoint.keys())
    if missing:
        print(f"[ERROR] Checkpoint is missing keys: {missing}")
        sys.exit(1)

    model = BaselineRestorationCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    ckpt_epoch     = checkpoint["epoch"]
    ckpt_val_loss  = checkpoint["val_loss"]
    ckpt_train_loss = checkpoint["train_loss"]

    print(
        f"  Checkpoint loaded from epoch {ckpt_epoch}  "
        f"(train_loss={ckpt_train_loss:.6f}, val_loss={ckpt_val_loss:.6f})"
    )

    # ------------------------------------------------------------------
    # Validation dataset (no_grad — never used for training)
    # ------------------------------------------------------------------
    print("\nLoading validation split ...", flush=True)
    val_dataset = SplitDataset(NOISY_DIR, GT_DIR, VAL_SPLIT)
    val_loader  = DataLoader(
        val_dataset,
        batch_size=1,      # one image at a time for accurate per-image timing
        shuffle=False,
        num_workers=0,     # required on Windows
        pin_memory=(device.type == "cuda"),
    )

    print(f"  Validation samples loaded: {len(val_dataset)}", flush=True)

    # ------------------------------------------------------------------
    # Output directories
    # ------------------------------------------------------------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Startup banner
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("  BASELINE EVALUATION -- SEMICON IMAGE RESTORATION")
    print("=" * 60)
    print(f"  Device            : {device}")
    if gpu_name:
        print(f"  GPU               : {gpu_name}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Checkpoint epoch  : {ckpt_epoch}")
    print(f"  Results directory : {RESULTS_DIR}")
    print("=" * 60)
    print()

    # ------------------------------------------------------------------
    # Inference loop
    # ------------------------------------------------------------------
    criterion = nn.L1Loss(reduction="mean")

    all_l1   = []
    all_psnr = []
    all_ssim = []
    all_time_ms = []
    csv_rows = []

    # Indices at which to save comparison images (evenly spread)
    save_indices = set(
        int(round(i * (len(val_dataset) - 1) / (NUM_COMPARISONS - 1)))
        for i in range(NUM_COMPARISONS)
    )
    comparison_count = 0

    print(f"Running inference on {len(val_dataset)} validation images ...", flush=True)
    total_inference_start = time.perf_counter()

    with torch.no_grad():
        for sample_idx, (noisy, gt) in enumerate(val_loader):
            filename = val_dataset.filenames[sample_idx]

            noisy = noisy.to(device)
            gt    = gt.to(device)

            # --- Timed inference (excludes data transfer overhead) ---
            t0     = time.perf_counter()
            output = model(noisy)
            t1     = time.perf_counter()
            elapsed_ms = (t1 - t0) * 1000.0

            # --- L1 loss (raw model output vs GT) ---
            l1 = criterion(output, gt).item()

            # --- Convert to numpy for metric calculation ---
            # Shape: [1, 1, H, W] -> [H, W]
            pred_np = output[0, 0].cpu().numpy()
            gt_np   = gt[0, 0].cpu().numpy()
            noisy_np = noisy[0, 0].cpu().numpy()

            # Clamp model output to [0,1] for image-quality metrics ONLY
            pred_clamped = np.clip(pred_np, 0.0, 1.0)
            gt_clamped   = np.clip(gt_np,   0.0, 1.0)   # GT is already [0,1]

            psnr = compute_psnr(pred_clamped, gt_clamped, data_range=1.0)
            ssim = compute_ssim(pred_clamped, gt_clamped, data_range=1.0)

            all_l1.append(l1)
            all_psnr.append(psnr)
            all_ssim.append(ssim)
            all_time_ms.append(elapsed_ms)

            csv_rows.append({
                "filename":         filename,
                "l1":               f"{l1:.8f}",
                "psnr":             f"{psnr:.4f}",
                "ssim":             f"{ssim:.6f}",
                "inference_time_ms": f"{elapsed_ms:.4f}",
            })

            # --- Save comparison image ---
            if sample_idx in save_indices:
                comp_path = RESULTS_DIR / f"comparison_{filename}.png"
                save_comparison(
                    noisy_np=noisy_np,
                    gt_np=gt_clamped,
                    pred_np=pred_clamped,
                    filename=filename,
                    psnr=psnr,
                    ssim=ssim,
                    out_path=comp_path,
                )
                comparison_count += 1

            # Progress every 50 images
            if (sample_idx + 1) % 50 == 0 or (sample_idx + 1) == len(val_dataset):
                print(
                    f"  [{sample_idx + 1:>3}/{len(val_dataset)}]  "
                    f"L1: {l1:.6f}  PSNR: {psnr:.2f} dB  SSIM: {ssim:.4f}  "
                    f"({elapsed_ms:.1f} ms)",
                    flush=True,
                )

    total_inference_time = time.perf_counter() - total_inference_start

    # ------------------------------------------------------------------
    # Aggregate metrics
    # ------------------------------------------------------------------
    avg_l1   = float(np.mean(all_l1))
    avg_psnr = float(np.mean(all_psnr))
    avg_ssim = float(np.mean(all_ssim))
    avg_time_ms   = float(np.mean(all_time_ms))
    images_per_sec = len(val_dataset) / total_inference_time

    # ------------------------------------------------------------------
    # Write metrics.csv
    # ------------------------------------------------------------------
    csv_path = RESULTS_DIR / "metrics.csv"
    fieldnames = ["filename", "l1", "psnr", "ssim", "inference_time_ms"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # ------------------------------------------------------------------
    # Write summary.txt
    # ------------------------------------------------------------------
    summary_path = RESULTS_DIR / "summary.txt"
    summary_lines = [
        "BASELINE EVALUATION",
        "===================",
        "",
        f"Validation samples     : {len(val_dataset)}",
        f"Average L1             : {avg_l1:.6f}",
        f"Average PSNR           : {avg_psnr:.4f} dB",
        f"Average SSIM           : {avg_ssim:.6f}",
        "",
        f"Total inference time   : {total_inference_time:.2f} seconds",
        f"Average time per image : {avg_time_ms:.2f} ms",
        f"Images per second      : {images_per_sec:.2f}",
        "",
        f"Device                 : {device}",
        f"GPU name               : {gpu_name if gpu_name else 'N/A'}",
        "",
        f"Checkpoint             : {CHECKPOINT_PATH}",
        f"Checkpoint epoch       : {ckpt_epoch}",
        f"Checkpoint val_loss    : {ckpt_val_loss:.6f}",
        "",
        f"Comparison images saved: {comparison_count}",
        f"Results directory      : {RESULTS_DIR}",
    ]
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines) + "\n")

    # ------------------------------------------------------------------
    # Final verification checks
    # ------------------------------------------------------------------
    print("\nRunning verification checks ...", flush=True)
    errors = []

    if len(all_l1) != 320:
        errors.append(f"Expected 320 evaluated images, got {len(all_l1)}")

    # Count data rows in CSV (excluding header)
    with open(csv_path, "r") as f:
        csv_data_rows = sum(1 for _ in f) - 1   # subtract header
    if csv_data_rows != 320:
        errors.append(f"Expected 320 rows in metrics.csv, got {csv_data_rows}")

    if comparison_count < 10:
        errors.append(f"Expected at least 10 comparison images, got {comparison_count}")

    if errors:
        print("\n[VERIFICATION FAILED]")
        for e in errors:
            print(f"  !! {e}")
    else:
        print("  [OK] 320 validation images evaluated")
        print(f"  [OK] metrics.csv has {csv_data_rows} data rows")
        print(f"  [OK] {comparison_count} comparison images created")
        print("  [OK] Checkpoint loaded successfully")

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("  BASELINE EVALUATION")
    print("=" * 60)
    print(f"  Validation samples  : {len(val_dataset)}")
    print(f"  Average L1          : {avg_l1:.6f}")
    print(f"  Average PSNR        : {avg_psnr:.4f} dB")
    print(f"  Average SSIM        : {avg_ssim:.6f}")
    print(f"  Total inference     : {total_inference_time:.2f} seconds")
    print(f"  Time/image          : {avg_time_ms:.2f} ms")
    print(f"  Images/second       : {images_per_sec:.2f}")
    print(f"  Device              : {device}")
    if gpu_name:
        print(f"  GPU                 : {gpu_name}")
    print("=" * 60)
    print(f"\n  summary.txt -> {summary_path}")
    print(f"  metrics.csv -> {csv_path}")
    print(f"  Comparison images -> {RESULTS_DIR}/comparison_*.png")
    print()


if __name__ == "__main__":
    main()
