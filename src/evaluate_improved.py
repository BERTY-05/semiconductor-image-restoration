"""
evaluate_improved.py
--------------------
Evaluates ImprovedRestorationNet on the 320-image validation set.

Uses identical methodology to evaluate_baseline.py for a fair comparison.

Outputs:
  results/improved/summary.txt
  results/improved/metrics.csv
  results/improved/comparison_*.png

Usage (from project root):
    python src\\evaluate_improved.py
"""

import sys
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

# ---------------------------------------------------------------------------
# Resolve project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import KLAImageDataset                # noqa: E402
from improved_model import ImprovedRestorationNet   # noqa: E402
from torch.utils.data import Dataset, DataLoader    # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NOISY_DIR       = PROJECT_ROOT / "data" / "train" / "train" / "NoisyLR"
GT_DIR          = PROJECT_ROOT / "data" / "train" / "train" / "GT"
VAL_SPLIT       = PROJECT_ROOT / "data" / "val_split.txt"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "improved_best.pth"
RESULTS_DIR     = PROJECT_ROOT / "results" / "improved"

NUM_COMPARISONS = 10

# Baseline reference values for the comparison table
BASELINE = {
    "l1":    0.036682,
    "psnr":  26.6224,
    "ssim":  0.695202,
    "ms":    18.48,
    "ips":   22.34,
}

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
try:
    from skimage.metrics import structural_similarity as ssim_fn
except ImportError:
    print(
        "\n[ERROR] scikit-image is not installed.\n"
        "  Install with: pip install scikit-image\n"
    )
    sys.exit(1)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print(
        "\n[ERROR] matplotlib is not installed.\n"
        "  Install with: pip install matplotlib\n"
    )
    sys.exit(1)

try:
    from PIL import Image as PILImage
except ImportError:
    print(
        "\n[ERROR] Pillow is not installed.\n"
        "  Install with: pip install pillow\n"
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Metrics  (identical to evaluate_baseline.py)
# ---------------------------------------------------------------------------

def compute_psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    mse = np.mean((pred - target) ** 2)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def compute_ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    return float(ssim_fn(target, pred, data_range=data_range))


# ---------------------------------------------------------------------------
# Split-filtered dataset  (identical pattern to train_improved.py)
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

        self._indices  = []
        self.filenames = []
        for i, (noisy_path, _) in enumerate(self._full.file_pairs):
            if noisy_path.stem in stems:
                self._indices.append(i)
                self.filenames.append(noisy_path.stem)

        if len(self._indices) == 0:
            raise ValueError(f"No matching samples found for: {split_path}")

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, idx):
        return self._full[self._indices[idx]]


# ---------------------------------------------------------------------------
# Comparison image  (identical layout to evaluate_baseline.py)
# ---------------------------------------------------------------------------

def save_comparison(noisy_np, gt_np, pred_np, filename, psnr, ssim, out_path):
    noisy_pil = PILImage.fromarray(
        np.clip(noisy_np * 255.0, 0, 255).astype(np.uint8), mode="L"
    ).resize((256, 256), PILImage.NEAREST)
    noisy_disp = np.array(noisy_pil) / 255.0

    gt_disp   = np.clip(gt_np,   0.0, 1.0)
    pred_disp = np.clip(pred_np, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = [noisy_disp, gt_disp, pred_disp]
    titles = [
        "NoisyLR Input\n(upscaled for display)",
        "Ground Truth",
        f"Improved Restored\nPSNR: {psnr:.2f} dB  SSIM: {ssim:.4f}",
    ]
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
    # Device
    # ------------------------------------------------------------------
    if torch.cuda.is_available():
        device   = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
    else:
        device   = torch.device("cpu")
        gpu_name = None

    # ------------------------------------------------------------------
    # Verify checkpoint
    # ------------------------------------------------------------------
    if not CHECKPOINT_PATH.exists():
        print(f"[ERROR] Checkpoint not found: {CHECKPOINT_PATH}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    print(f"Loading checkpoint: {CHECKPOINT_PATH}", flush=True)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    required_keys = {"epoch", "model_state_dict", "optimizer_state_dict", "train_loss", "val_loss"}
    missing = required_keys - set(checkpoint.keys())
    if missing:
        print(f"[ERROR] Checkpoint missing keys: {missing}")
        sys.exit(1)

    model = ImprovedRestorationNet(n_features=32, n_res_blocks=6).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    ckpt_epoch      = checkpoint["epoch"]
    ckpt_val_loss   = checkpoint["val_loss"]
    ckpt_train_loss = checkpoint["train_loss"]

    print(
        f"  Checkpoint from epoch {ckpt_epoch}  "
        f"(train_loss={ckpt_train_loss:.6f}, val_loss={ckpt_val_loss:.6f})"
    )

    # ------------------------------------------------------------------
    # Validation dataset
    # ------------------------------------------------------------------
    print("\nLoading validation split ...", flush=True)
    val_dataset = SplitDataset(NOISY_DIR, GT_DIR, VAL_SPLIT)
    val_loader  = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    print(f"  Validation samples: {len(val_dataset)}", flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Startup banner
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("  IMPROVED MODEL EVALUATION")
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

    all_l1      = []
    all_psnr    = []
    all_ssim    = []
    all_time_ms = []
    csv_rows    = []

    save_indices = set(
        int(round(i * (len(val_dataset) - 1) / (NUM_COMPARISONS - 1)))
        for i in range(NUM_COMPARISONS)
    )
    comparison_count = 0

    print(f"Running inference on {len(val_dataset)} validation images ...", flush=True)
    total_start = time.perf_counter()

    with torch.no_grad():
        for sample_idx, (noisy, gt) in enumerate(val_loader):
            filename = val_dataset.filenames[sample_idx]

            noisy = noisy.to(device)
            gt    = gt.to(device)

            t0     = time.perf_counter()
            output = model(noisy)
            t1     = time.perf_counter()
            elapsed_ms = (t1 - t0) * 1000.0

            l1 = criterion(output, gt).item()

            pred_np  = output[0, 0].cpu().numpy()
            gt_np    = gt[0, 0].cpu().numpy()
            noisy_np = noisy[0, 0].cpu().numpy()

            # Clamp to [0,1] for image-quality metrics only
            pred_clamped = np.clip(pred_np, 0.0, 1.0)
            gt_clamped   = np.clip(gt_np,  0.0, 1.0)

            psnr = compute_psnr(pred_clamped, gt_clamped, data_range=1.0)
            ssim = compute_ssim(pred_clamped, gt_clamped, data_range=1.0)

            all_l1.append(l1)
            all_psnr.append(psnr)
            all_ssim.append(ssim)
            all_time_ms.append(elapsed_ms)

            csv_rows.append({
                "filename":          filename,
                "l1":                f"{l1:.8f}",
                "psnr":              f"{psnr:.4f}",
                "ssim":              f"{ssim:.6f}",
                "inference_time_ms": f"{elapsed_ms:.4f}",
            })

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

            if (sample_idx + 1) % 50 == 0 or (sample_idx + 1) == len(val_dataset):
                print(
                    f"  [{sample_idx + 1:>3}/{len(val_dataset)}]  "
                    f"L1: {l1:.6f}  PSNR: {psnr:.2f} dB  SSIM: {ssim:.4f}  "
                    f"({elapsed_ms:.1f} ms)",
                    flush=True,
                )

    total_inference_time = time.perf_counter() - total_start

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------
    avg_l1    = float(np.mean(all_l1))
    avg_psnr  = float(np.mean(all_psnr))
    avg_ssim  = float(np.mean(all_ssim))
    avg_ms    = float(np.mean(all_time_ms))
    ips       = len(val_dataset) / total_inference_time

    # ------------------------------------------------------------------
    # Write metrics.csv
    # ------------------------------------------------------------------
    csv_path = RESULTS_DIR / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "l1", "psnr", "ssim", "inference_time_ms"]
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    # ------------------------------------------------------------------
    # Write summary.txt
    # ------------------------------------------------------------------
    summary_path = RESULTS_DIR / "summary.txt"
    summary_lines = [
        "IMPROVED MODEL EVALUATION",
        "=========================",
        "",
        f"Validation samples     : {len(val_dataset)}",
        f"Average L1             : {avg_l1:.6f}",
        f"Average PSNR           : {avg_psnr:.4f} dB",
        f"Average SSIM           : {avg_ssim:.6f}",
        "",
        f"Total inference time   : {total_inference_time:.2f} seconds",
        f"Average time per image : {avg_ms:.2f} ms",
        f"Images per second      : {ips:.2f}",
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
        "",
        "--- Baseline comparison ---",
        f"Baseline L1            : {BASELINE['l1']:.6f}",
        f"Baseline PSNR          : {BASELINE['psnr']:.4f} dB",
        f"Baseline SSIM          : {BASELINE['ssim']:.6f}",
        f"Baseline ms/image      : {BASELINE['ms']:.2f}",
    ]
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines) + "\n")

    # ------------------------------------------------------------------
    # Comparison table helpers
    # ------------------------------------------------------------------
    def delta_pct(improved, baseline, lower_is_better=False):
        """Return signed % change and a +/- indicator (+ = improvement)."""
        if baseline == 0:
            return 0.0, "n/a"
        pct = (improved - baseline) / abs(baseline) * 100.0
        if lower_is_better:
            arrow = "+" if pct < 0 else ("-" if pct > 0 else "=")
            return abs(pct), f"{arrow}{abs(pct):.2f}%"
        else:
            arrow = "+" if pct > 0 else ("-" if pct < 0 else "=")
            return abs(pct), f"{arrow}{abs(pct):.2f}%"

    _, l1_chg   = delta_pct(avg_l1,  BASELINE["l1"],   lower_is_better=True)
    _, psnr_chg = delta_pct(avg_psnr, BASELINE["psnr"], lower_is_better=False)
    _, ssim_chg = delta_pct(avg_ssim, BASELINE["ssim"], lower_is_better=False)
    _, ms_chg   = delta_pct(avg_ms,   BASELINE["ms"],   lower_is_better=True)

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------
    print("\nRunning verification checks ...", flush=True)
    errors = []

    n_eval = len(all_l1)
    if n_eval != 320:
        errors.append(f"Expected 320 evaluated images, got {n_eval}")

    with open(csv_path) as f:
        csv_data_rows = sum(1 for _ in f) - 1
    if csv_data_rows != 320:
        errors.append(f"Expected 320 rows in metrics.csv, got {csv_data_rows}")

    if comparison_count < 10:
        errors.append(f"Expected >= 10 comparison images, got {comparison_count}")

    if errors:
        print("\n[VERIFICATION FAILED]")
        for e in errors:
            print(f"  !! {e}")
    else:
        print(f"  [OK] {n_eval} validation images evaluated")
        print(f"  [OK] metrics.csv has {csv_data_rows} data rows")
        print(f"  [OK] {comparison_count} comparison images created")
        print("  [OK] Checkpoint loaded successfully")

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("  IMPROVED MODEL EVALUATION")
    print("=" * 60)
    print(f"  Validation samples  : {n_eval}")
    print(f"  Average L1          : {avg_l1:.6f}")
    print(f"  Average PSNR        : {avg_psnr:.4f} dB")
    print(f"  Average SSIM        : {avg_ssim:.6f}")
    print(f"  Total inference     : {total_inference_time:.2f} seconds")
    print(f"  Time/image          : {avg_ms:.2f} ms")
    print(f"  Images/second       : {ips:.2f}")
    print(f"  Device              : {device}")
    if gpu_name:
        print(f"  GPU                 : {gpu_name}")
    print("=" * 60)

    # Comparison table
    w = 18
    print()
    print(f"  {'':20s}  {'BASELINE':>{w}}  {'IMPROVED':>{w}}  {'CHANGE':>10}")
    print(f"  {'-'*20}  {'-'*w}  {'-'*w}  {'-'*10}")
    print(f"  {'L1 (lower=better)':20s}  {BASELINE['l1']:>{w}.6f}  {avg_l1:>{w}.6f}  {l1_chg:>10}")
    print(f"  {'PSNR dB (higher=bet.)':20s}  {BASELINE['psnr']:>{w}.4f}  {avg_psnr:>{w}.4f}  {psnr_chg:>10}")
    print(f"  {'SSIM (higher=better)':20s}  {BASELINE['ssim']:>{w}.6f}  {avg_ssim:>{w}.6f}  {ssim_chg:>10}")
    print(f"  {'ms/image (lower=bet.)':20s}  {BASELINE['ms']:>{w}.2f}  {avg_ms:>{w}.2f}  {ms_chg:>10}")
    print(f"  {'images/sec':20s}  {BASELINE['ips']:>{w}.2f}  {ips:>{w}.2f}")
    print()
    print(f"  summary.txt  -> {summary_path}")
    print(f"  metrics.csv  -> {csv_path}")
    print(f"  Comparisons  -> {RESULTS_DIR / 'comparison_*.png'}")
    print()


if __name__ == "__main__":
    main()
