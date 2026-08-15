"""
evaluate_final.py
-----------------
Evaluates FinalRestorationNet on the 320-image validation set.

Uses identical methodology to evaluate_baseline.py and evaluate_improved.py
for a fair comparison across all three models.

Outputs:
  results/final/summary.txt
  results/final/metrics.csv
  results/final/comparison_*.png

Usage (from project root):
    python src/evaluate_final.py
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
from final_model import FinalRestorationNet       # noqa: E402
from torch.utils.data import Dataset, DataLoader    # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NOISY_DIR       = PROJECT_ROOT / "data" / "train" / "train" / "NoisyLR"
GT_DIR          = PROJECT_ROOT / "data" / "train" / "train" / "GT"
VAL_SPLIT       = PROJECT_ROOT / "data" / "val_split.txt"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "final_best.pth"
RESULTS_DIR     = PROJECT_ROOT / "results" / "final"

NUM_COMPARISONS = 10

# Reference values for baseline and improved models
BASELINE = {
    "l1":    0.036682,
    "psnr":  26.6224,
    "ssim":  0.695202,
    "ms":    18.48,
}

IMPROVED = {
    "l1":    0.035119,
    "psnr":  26.6380,
    "ssim":  0.721249,
    "ms":    29.49,
}

# ---------------------------------------------------------------------------
# Dependencies check
# ---------------------------------------------------------------------------
try:
    from skimage.metrics import structural_similarity as ssim_fn
except ImportError:
    print("[ERROR] scikit-image is not installed. Run: pip install scikit-image")
    sys.exit(1)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("[ERROR] matplotlib is not installed. Run: pip install matplotlib")
    sys.exit(1)

try:
    from PIL import Image as PILImage
except ImportError:
    print("[ERROR] Pillow is not installed. Run: pip install pillow")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    mse = np.mean((pred - target) ** 2)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def compute_ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    return float(ssim_fn(target, pred, data_range=data_range))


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

        self._indices  = []
        self.filenames = []
        for i, (noisy_path, _) in enumerate(self._full.file_pairs):
            if noisy_path.stem in stems:
                self._indices.append(i)
                self.filenames.append(noisy_path.stem)

        if len(self._indices) == 0:
            raise ValueError(f"No matching samples found for split file: {split_path}")

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, idx):
        return self._full[self._indices[idx]]


# ---------------------------------------------------------------------------
# Comparison Image Generation
# ---------------------------------------------------------------------------

def save_comparison(noisy_np, gt_np, pred_np, filename, psnr, ssim, out_path):
    noisy_pil = PILImage.fromarray(
        np.clip(noisy_np * 255.0, 0, 255).astype(np.uint8), mode="L"
    ).resize((256, 256), PILImage.NEAREST)
    noisy_disp = np.array(noisy_pil) / 255.0

    gt_disp   = np.clip(gt_np, 0.0, 1.0)
    pred_disp = np.clip(pred_np, 0.0, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = [noisy_disp, gt_disp, pred_disp]
    titles = [
        "Degraded Input\n(upscaled for display)",
        "Ground Truth",
        f"Final Output\nPSNR: {psnr:.2f} dB  SSIM: {ssim:.4f}",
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
# Main Evaluation Function
# ---------------------------------------------------------------------------

def main():
    if torch.cuda.is_available():
        device   = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
    else:
        device   = torch.device("cpu")
        gpu_name = None

    if not CHECKPOINT_PATH.exists():
        print(f"[ERROR] Checkpoint not found: {CHECKPOINT_PATH}")
        sys.exit(1)

    print(f"Loading checkpoint: {CHECKPOINT_PATH}", flush=True)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    model = FinalRestorationNet(n_features=32, n_res_blocks=5).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    ckpt_epoch      = checkpoint.get("epoch", "N/A")
    ckpt_val_loss   = checkpoint.get("val_loss", 0.0)
    ckpt_train_loss = checkpoint.get("train_loss", 0.0)

    print(
        f"  Checkpoint successfully loaded! Epoch {ckpt_epoch}  "
        f"(train_loss={ckpt_train_loss:.6f}, val_loss={ckpt_val_loss:.6f})"
    )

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

    print(f"\nRunning inference on {len(val_dataset)} validation images ...", flush=True)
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

            # Clamp output to [0, 1] for metrics calculation
            pred_clamped = np.clip(pred_np, 0.0, 1.0)
            gt_clamped   = np.clip(gt_np, 0.0, 1.0)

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

    avg_l1   = float(np.mean(all_l1))
    avg_psnr = float(np.mean(all_psnr))
    avg_ssim = float(np.mean(all_ssim))
    avg_ms   = float(np.mean(all_time_ms))
    ips      = len(val_dataset) / total_inference_time

    # Save metrics.csv
    csv_path = RESULTS_DIR / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["filename", "l1", "psnr", "ssim", "inference_time_ms"]
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    # Save summary.txt
    summary_path = RESULTS_DIR / "summary.txt"
    summary_lines = [
        "FINAL MODEL EVALUATION",
        "======================",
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
    ]
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines) + "\n")

    # Helper for % change calculations
    def pct_change(final, ref, lower_is_better=False):
        if ref == 0:
            return "N/A"
        diff = ((final - ref) / abs(ref)) * 100.0
        if lower_is_better:
            sign = "-" if diff < 0 else "+"
        else:
            sign = "+" if diff > 0 else "-"
        return f"{sign}{abs(diff):.2f}%"

    l1_vs_base   = pct_change(avg_l1,   BASELINE["l1"],   lower_is_better=True)
    psnr_vs_base = pct_change(avg_psnr, BASELINE["psnr"], lower_is_better=False)
    ssim_vs_base = pct_change(avg_ssim, BASELINE["ssim"], lower_is_better=False)
    ms_vs_base   = pct_change(avg_ms,   BASELINE["ms"],   lower_is_better=True)

    l1_vs_imp   = pct_change(avg_l1,   IMPROVED["l1"],   lower_is_better=True)
    psnr_vs_imp = pct_change(avg_psnr, IMPROVED["psnr"], lower_is_better=False)
    ssim_vs_imp = pct_change(avg_ssim, IMPROVED["ssim"], lower_is_better=False)
    ms_vs_imp   = pct_change(avg_ms,   IMPROVED["ms"],   lower_is_better=True)

    # Verification checks
    print("\n------------------------------------------------------------")
    print("VERIFICATION CHECKS")
    print("------------------------------------------------------------")
    n_eval = len(all_l1)
    with open(csv_path) as f:
        csv_data_rows = sum(1 for _ in f) - 1

    v1 = n_eval == 320
    v2 = csv_data_rows == 320
    v3 = CHECKPOINT_PATH.exists()
    v4 = comparison_count >= 10

    print(f"[{'OK' if v1 else 'FAIL'}] 320 validation images evaluated ({n_eval})")
    print(f"[{'OK' if v2 else 'FAIL'}] metrics.csv contains 320 rows ({csv_data_rows})")
    print(f"[{'OK' if v3 else 'FAIL'}] checkpoint loaded successfully")
    print(f"[{'OK' if v4 else 'FAIL'}] at least 10 comparison images generated ({comparison_count})")

    # Direct Model Comparison Table
    w = 16
    print()
    print("=" * 70)
    print("                    DIRECT MODEL COMPARISON")
    print("=" * 70)
    print(f"  {'Metric':<22}  {'BASELINE':>{w}}  {'IMPROVED':>{w}}  {'FINAL':>{w}}")
    print(f"  {'-'*22}  {'-'*w}  {'-'*w}  {'-'*w}")
    print(f"  {'L1':<22}  {BASELINE['l1']:>{w}.6f}  {IMPROVED['l1']:>{w}.6f}  {avg_l1:>{w}.6f}")
    print(f"  {'PSNR (dB)':<22}  {BASELINE['psnr']:>{w}.4f}  {IMPROVED['psnr']:>{w}.4f}  {avg_psnr:>{w}.4f}")
    print(f"  {'SSIM':<22}  {BASELINE['ssim']:>{w}.6f}  {IMPROVED['ssim']:>{w}.6f}  {avg_ssim:>{w}.6f}")
    print(f"  {'Inference ms/image':<22}  {BASELINE['ms']:>{w}.2f}  {IMPROVED['ms']:>{w}.2f}  {avg_ms:>{w}.2f}")
    print("=" * 70)

    print("\nFINAL Percentage Change:")
    print(f"  vs BASELINE : L1: {l1_vs_base:<8} | PSNR: {psnr_vs_base:<8} | SSIM: {ssim_vs_base:<8} | Time: {ms_vs_base}")
    print(f"  vs IMPROVED : L1: {l1_vs_imp:<8} | PSNR: {psnr_vs_imp:<8} | SSIM: {ssim_vs_imp:<8} | Time: {ms_vs_imp}")
    print("=" * 70)


if __name__ == "__main__":
    main()
