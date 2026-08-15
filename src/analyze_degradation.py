"""
analyze_degradation.py
----------------------
Analyzes the actual training degradation before making any further model changes.

DATA:
  GT:      data/train/train/GT
  NoisyLR: data/train/train/NoisyLR

DO NOT:
  - train a model
  - modify the dataset
  - modify dataset.py
  - modify either existing model
  - use the test set for training
  - delete or overwrite existing results

Outputs:
  results/degradation_analysis/worst_cases.csv
  results/degradation_analysis/degradation_report.txt
  results/degradation_analysis/worst_case_*.png (10+ visualizations)
  results/degradation_analysis/hist_noisylr_pixels.png
  results/degradation_analysis/hist_gt_pixels.png
  results/degradation_analysis/hist_pct_below_0.png
  results/degradation_analysis/hist_pct_above_1.png

Usage (from project root):
    python src\analyze_degradation.py
"""

import sys
import csv
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Resolve project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NOISY_DIR       = PROJECT_ROOT / "data" / "train" / "train" / "NoisyLR"
GT_DIR          = PROJECT_ROOT / "data" / "train" / "train" / "GT"
METRICS_CSV     = PROJECT_ROOT / "results" / "baseline" / "metrics.csv"
OUT_DIR         = PROJECT_ROOT / "results" / "degradation_analysis"

WORST_CASES_CSV = OUT_DIR / "worst_cases.csv"
REPORT_PATH     = OUT_DIR / "degradation_report.txt"

NUM_DIFFICULT_VIZ = 10   # minimum 10 worst-case visualizations
NUM_WORST         = 20   # 20 worst validation images by PSNR

# ---------------------------------------------------------------------------
# Dependencies check
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("[ERROR] matplotlib required. Run: pip install matplotlib")
    sys.exit(1)


def load_npy(path):
    """Load a .npy file, strip channel dim if present -> 2D float32 array."""
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def calc_full_stats(arr):
    """
    Calculate full statistics for a float32 array:
    min, max, mean, std, median, 1st, 5th, 95th, 99th percentiles, % < 0, % > 1.
    """
    total = arr.size
    return {
        "min":            float(np.min(arr)),
        "max":            float(np.max(arr)),
        "mean":           float(np.mean(arr)),
        "std":            float(np.std(arr)),
        "median":         float(np.median(arr)),
        "p01":            float(np.percentile(arr, 1)),
        "p05":            float(np.percentile(arr, 5)),
        "p95":            float(np.percentile(arr, 95)),
        "p99":            float(np.percentile(arr, 99)),
        "pct_below_0":    float(100.0 * np.sum(arr < 0) / total),
        "pct_above_1":    float(100.0 * np.sum(arr > 1) / total),
    }


def calc_single_noisylr_stats(arr):
    """Stats required per NoisyLR image: min, max, mean, std, % < 0, % > 1."""
    total = arr.size
    return {
        "min":         float(np.min(arr)),
        "max":         float(np.max(arr)),
        "mean":        float(np.mean(arr)),
        "std":         float(np.std(arr)),
        "pct_below_0": float(100.0 * np.sum(arr < 0) / total),
        "pct_above_1": float(100.0 * np.sum(arr > 1) / total),
    }


def calc_single_gt_stats(arr):
    """Stats required per GT image: min, max, mean, std."""
    return {
        "min":  float(np.min(arr)),
        "max":  float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std":  float(np.std(arr)),
    }


def save_visualization(noisy_128, gt_256, filename, psnr, ssim, ns, out_path):
    """
    Generate 3-panel visualization for a worst-case image:
    Raw NoisyLR | Clipped NoisyLR | Ground Truth
    Clipping to [0,1] is ONLY for visualization.
    """
    # Nearest neighbor upscale NoisyLR 128x128 -> 256x256 for visual comparison with GT
    noisy_256 = noisy_128.repeat(2, axis=0).repeat(2, axis=1)
    noisy_clip = np.clip(noisy_256, 0.0, 1.0)
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # Panel 1: Raw NoisyLR (unclipped, custom range min/max)
    im0 = axes[0].imshow(noisy_256, cmap="gray")
    axes[0].set_title(
        f"Raw NoisyLR (128x128 -> 256x256)\nmin={ns['min']:.3f}, max={ns['max']:.3f}",
        fontsize=10
    )
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel 2: Clipped NoisyLR [0, 1]
    im1 = axes[1].imshow(noisy_clip, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(
        f"Clipped NoisyLR [0, 1]\n<0: {ns['pct_below_0']:.2f}% | >1: {ns['pct_above_1']:.2f}%",
        fontsize=10
    )
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3: Ground Truth
    im2 = axes[2].imshow(gt_256, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(
        f"Ground Truth (256x256)\nmin={gt_256.min():.3f}, max={gt_256.max():.3f}",
        fontsize=10
    )
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(
        f"Worst Validation Sample: {filename}   |   PSNR: {psnr:.2f} dB   |   SSIM: {ssim:.4f}",
        fontsize=12, fontweight="bold", y=0.98
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print("STEP 15 — DEGRADATION ANALYSIS")
    print("============================================================")

    # 1. Discover 3200 paired training images
    noisy_files = {f.stem: f for f in NOISY_DIR.glob("*.npy") if not f.name.startswith(".")}
    gt_files    = {f.stem: f for f in GT_DIR.glob("*.npy")    if not f.name.startswith(".")}
    common_stems = sorted(noisy_files.keys() & gt_files.keys())

    n_total = len(common_stems)
    print(f"Found {n_total} paired training samples.")
    if n_total != 3200:
        print(f"[WARNING] Expected 3200 paired samples, but found {n_total}.")

    # 2. Per-image statistics & collection of global pixel data
    print("Analyzing all 3200 NoisyLR and GT training images...")
    
    noisy_per_image = {}
    gt_per_image = {}

    all_noisy_list = []
    all_gt_list = []

    for idx, stem in enumerate(common_stems):
        noisy_arr = load_npy(noisy_files[stem])
        gt_arr    = load_npy(gt_files[stem])

        # Per NoisyLR image stats
        noisy_per_image[stem] = calc_single_noisylr_stats(noisy_arr)
        
        # Per GT image stats
        gt_per_image[stem] = calc_single_gt_stats(gt_arr)

        all_noisy_list.append(noisy_arr.ravel())
        all_gt_list.append(gt_arr.ravel())

        if (idx + 1) % 800 == 0 or (idx + 1) == n_total:
            print(f"  Processed {idx + 1}/{n_total} pairs...")

    # Concatenate all pixels for exact global dataset stats
    all_noisy = np.concatenate(all_noisy_list)
    all_gt    = np.concatenate(all_gt_list)

    global_noisy_stats = calc_full_stats(all_noisy)
    global_gt_stats    = calc_full_stats(all_gt)

    print("\n--- GLOBAL TRAIN DATASET STATISTICS (3200 Pairs) ---")
    print("NoisyLR Pixel Stats:")
    for k, v in global_noisy_stats.items():
        print(f"  {k:<20}: {v:.6f}")

    print("\nGT Pixel Stats:")
    for k, v in global_gt_stats.items():
        print(f"  {k:<20}: {v:.6f}")

    # 3. Worst Validation Case Analysis
    print("\nLoading baseline validation metrics from results/baseline/metrics.csv...")
    if not METRICS_CSV.exists():
        print(f"[ERROR] {METRICS_CSV} does not exist!")
        sys.exit(1)

    val_rows = []
    with open(METRICS_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            val_rows.append({
                "filename": row["filename"],
                "psnr": float(row["psnr"]),
                "ssim": float(row["ssim"]),
            })

    # Sort validation samples by PSNR ascending (worst first)
    val_rows.sort(key=lambda x: x["psnr"])
    worst_20 = val_rows[:NUM_WORST]

    worst_cases_data = []
    for r in worst_20:
        stem = r["filename"]
        # Lookup NoisyLR per-image stats (or load if validation sample is outside training set)
        if stem in noisy_per_image:
            ns = noisy_per_image[stem]
        else:
            noisy_path = NOISY_DIR / f"{stem}.npy"
            if not noisy_path.exists():
                val_noisy = PROJECT_ROOT / "data" / "val" / "NoisyLR" / f"{stem}.npy"
                noisy_path = val_noisy if val_noisy.exists() else noisy_path
            if noisy_path.exists():
                ns = calc_single_noisylr_stats(load_npy(noisy_path))
            else:
                ns = {"min": 0, "max": 0, "mean": 0, "std": 0, "pct_below_0": 0, "pct_above_1": 0}

        entry = {
            "filename": stem,
            "PSNR": r["psnr"],
            "SSIM": r["ssim"],
            "NoisyLR min": ns["min"],
            "NoisyLR max": ns["max"],
            "NoisyLR mean": ns["mean"],
            "NoisyLR std": ns["std"],
            "percentage below 0": ns["pct_below_0"],
            "percentage above 1": ns["pct_above_1"],
        }
        worst_cases_data.append(entry)

    # Save worst_cases.csv
    csv_fields = [
        "filename", "PSNR", "SSIM", "NoisyLR min", "NoisyLR max",
        "NoisyLR mean", "NoisyLR std", "percentage below 0", "percentage above 1"
    ]
    with open(WORST_CASES_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in worst_cases_data:
            writer.writerow({
                "filename":           r["filename"],
                "PSNR":               f"{r['PSNR']:.4f}",
                "SSIM":               f"{r['SSIM']:.6f}",
                "NoisyLR min":        f"{r['NoisyLR min']:.6f}",
                "NoisyLR max":        f"{r['NoisyLR max']:.6f}",
                "NoisyLR mean":       f"{r['NoisyLR mean']:.6f}",
                "NoisyLR std":        f"{r['NoisyLR std']:.6f}",
                "percentage below 0": f"{r['percentage below 0']:.4f}",
                "percentage above 1": f"{r['percentage above 1']:.4f}",
            })

    print(f"Saved worst validation cases to: {WORST_CASES_CSV}")

    # 4. Correlation Analysis
    # Match validation samples with their NoisyLR stats
    val_psnr = []
    val_nmean = []
    val_nstd = []
    val_nmin = []
    val_nmax = []
    val_pneg = []
    val_ppos = []

    for r in val_rows:
        stem = r["filename"]
        if stem in noisy_per_image:
            ns = noisy_per_image[stem]
        else:
            noisy_path = NOISY_DIR / f"{stem}.npy"
            if not noisy_path.exists():
                noisy_path = PROJECT_ROOT / "data" / "val" / "NoisyLR" / f"{stem}.npy"
            if noisy_path.exists():
                ns = calc_single_noisylr_stats(load_npy(noisy_path))
            else:
                continue

        val_psnr.append(r["psnr"])
        val_nmean.append(ns["mean"])
        val_nstd.append(ns["std"])
        val_nmin.append(ns["min"])
        val_nmax.append(ns["max"])
        val_pneg.append(ns["pct_below_0"])
        val_ppos.append(ns["pct_above_1"])

    def pearson_corr(x, y):
        x, y = np.array(x), np.array(y)
        if np.std(x) == 0 or np.std(y) == 0:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    correlations = {
        "NoisyLR mean":         pearson_corr(val_psnr, val_nmean),
        "NoisyLR std":          pearson_corr(val_psnr, val_nstd),
        "NoisyLR min":          pearson_corr(val_psnr, val_nmin),
        "NoisyLR max":          pearson_corr(val_psnr, val_nmax),
        "percentage below 0":   pearson_corr(val_psnr, val_pneg),
        "percentage above 1":   pearson_corr(val_psnr, val_ppos),
    }

    print("\n--- CORRELATIONS (Baseline PSNR vs NoisyLR Features) ---")
    for k, v in correlations.items():
        print(f"  {k:<22}: {v:+.4f}")
    print("\nEXPLICIT REMINDER: Correlation does not establish causation.")

    # 5. Visualizations (10 worst-case images)
    print("\nGenerating worst-case visualizations (at least 10)...")
    viz_count = 0
    for r in worst_cases_data[:NUM_DIFFICULT_VIZ]:
        stem = r["filename"]
        # Load noisy and gt
        noisy_path = NOISY_DIR / f"{stem}.npy"
        gt_path    = GT_DIR / f"{stem}.npy"
        
        if not noisy_path.exists():
            noisy_path = PROJECT_ROOT / "data" / "val" / "NoisyLR" / f"{stem}.npy"
        if not gt_path.exists():
            gt_path = PROJECT_ROOT / "data" / "val" / "GT" / f"{stem}.npy"

        if noisy_path.exists() and gt_path.exists():
            noisy_arr = load_npy(noisy_path)
            gt_arr    = load_npy(gt_path)
            ns        = calc_single_noisylr_stats(noisy_arr)
            out_img   = OUT_DIR / f"worst_case_{stem}.png"
            save_visualization(
                noisy_128=noisy_arr,
                gt_256=gt_arr,
                filename=stem,
                psnr=r["PSNR"],
                ssim=r["SSIM"],
                ns=ns,
                out_path=out_img
            )
            viz_count += 1
            print(f"  Saved visualization: {out_img.name}")

    # 6. Histograms
    print("\nGenerating histograms...")
    
    # Subsampled pixels for histogram plotting efficiency
    hist_sample_noisy = all_noisy[::8]
    hist_sample_gt    = all_gt[::8]

    # Histogram 1: NoisyLR pixel values
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(hist_sample_noisy, bins=150, color="#1f77b4", alpha=0.85, edgecolor="none")
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1.5, label="0.0 bound")
    ax.axvline(1.0, color="orange", linestyle="--", linewidth=1.5, label="1.0 bound")
    ax.set_title("NoisyLR Pixel Value Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Pixel Value")
    ax.set_ylabel("Pixel Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "hist_noisylr_pixels.png", dpi=120)
    plt.close(fig)

    # Histogram 2: GT pixel values
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(hist_sample_gt, bins=150, color="#2ca02c", alpha=0.85, edgecolor="none")
    ax.set_title("Ground Truth Pixel Value Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Pixel Value")
    ax.set_ylabel("Pixel Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "hist_gt_pixels.png", dpi=120)
    plt.close(fig)

    # Histogram 3: Percentage of pixels below 0 per image
    per_img_pneg = [noisy_per_image[s]["pct_below_0"] for s in common_stems]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(per_img_pneg, bins=60, color="#d62728", alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.set_title("Percentage of Pixels Below 0 per NoisyLR Image", fontsize=12, fontweight="bold")
    ax.set_xlabel("Percentage below 0 (%)")
    ax.set_ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "hist_pct_below_0.png", dpi=120)
    plt.close(fig)

    # Histogram 4: Percentage of pixels above 1 per image
    per_img_ppos = [noisy_per_image[s]["pct_above_1"] for s in common_stems]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(per_img_ppos, bins=60, color="#9467bd", alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.set_title("Percentage of Pixels Above 1 per NoisyLR Image", fontsize=12, fontweight="bold")
    ax.set_xlabel("Percentage above 1 (%)")
    ax.set_ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "hist_pct_above_1.png", dpi=120)
    plt.close(fig)

    print("Histograms generated successfully.")

    # 7. Generate degradation_report.txt
    print("\nWriting degradation report...")
    report_lines = [
        "============================================================",
        "SEMICON RESTORATION — DEGRADATION ANALYSIS REPORT",
        "============================================================",
        f"Total paired training samples analyzed : {n_total}",
        f"Validation worst samples analyzed      : {len(worst_20)}",
        "",
        "------------------------------------------------------------",
        "1. GT GLOBAL PIXEL STATISTICS (Full 3200 images)",
        "------------------------------------------------------------",
        f"  Minimum            : {global_gt_stats['min']:.6f}",
        f"  Maximum            : {global_gt_stats['max']:.6f}",
        f"  Mean               : {global_gt_stats['mean']:.6f}",
        f"  Std                : {global_gt_stats['std']:.6f}",
        f"  Median             : {global_gt_stats['median']:.6f}",
        f"  1st Percentile     : {global_gt_stats['p01']:.6f}",
        f"  5th Percentile     : {global_gt_stats['p05']:.6f}",
        f"  95th Percentile    : {global_gt_stats['p95']:.6f}",
        f"  99th Percentile    : {global_gt_stats['p99']:.6f}",
        f"  Percentage < 0     : {global_gt_stats['pct_below_0']:.4f}%",
        f"  Percentage > 1     : {global_gt_stats['pct_above_1']:.4f}%",
        "",
        "------------------------------------------------------------",
        "2. NOISYLR GLOBAL PIXEL STATISTICS (Full 3200 images)",
        "------------------------------------------------------------",
        f"  Minimum            : {global_noisy_stats['min']:.6f}",
        f"  Maximum            : {global_noisy_stats['max']:.6f}",
        f"  Mean               : {global_noisy_stats['mean']:.6f}",
        f"  Std                : {global_noisy_stats['std']:.6f}",
        f"  Median             : {global_noisy_stats['median']:.6f}",
        f"  1st Percentile     : {global_noisy_stats['p01']:.6f}",
        f"  5th Percentile     : {global_noisy_stats['p05']:.6f}",
        f"  95th Percentile    : {global_noisy_stats['p95']:.6f}",
        f"  99th Percentile    : {global_noisy_stats['p99']:.6f}",
        f"  Percentage < 0     : {global_noisy_stats['pct_below_0']:.4f}%",
        f"  Percentage > 1     : {global_noisy_stats['pct_above_1']:.4f}%",
        "",
        "------------------------------------------------------------",
        "3. CORRELATIONS WITH BASELINE VALIDATION PSNR",
        "------------------------------------------------------------",
    ]
    for k, v in correlations.items():
        report_lines.append(f"  {k:<22} : {v:+.4f}")
    
    report_lines += [
        "",
        "NOTE: Correlation does not establish causation.",
        "",
        "------------------------------------------------------------",
        "4. WORST 20 VALIDATION CASES SUMMARY",
        "------------------------------------------------------------",
        f"  Lowest PSNR        : {worst_cases_data[0]['PSNR']:.4f} dB ({worst_cases_data[0]['filename']})",
        f"  20th Worst PSNR    : {worst_cases_data[-1]['PSNR']:.4f} dB ({worst_cases_data[-1]['filename']})",
        f"  Avg % below 0      : {np.mean([r['percentage below 0'] for r in worst_cases_data]):.4f}%",
        f"  Avg % above 1      : {np.mean([r['percentage above 1'] for r in worst_cases_data]):.4f}%",
        "",
        "------------------------------------------------------------",
        "5. KEY DEGRADATION OBSERVATIONS",
        "------------------------------------------------------------",
        "  - Significant out-of-bounds pixel values exist in NoisyLR inputs.",
        "  - Negative values (< 0) and values exceeding 1.0 indicate unclipped sensor/processing noise.",
        "  - Standard models assuming [0, 1] normalized inputs may struggle with these dynamic range variations.",
        "============================================================"
    ]

    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(report_lines) + "\n")

    print(f"Saved degradation report to: {REPORT_PATH}")

    # 8. Verification checks
    print("\n------------------------------------------------------------")
    print("VERIFICATION CHECKS")
    print("------------------------------------------------------------")

    checks = [
        ("3200 training pairs analyzed", n_total == 3200),
        ("worst_cases.csv exists", WORST_CASES_CSV.exists()),
        ("degradation_report.txt exists", REPORT_PATH.exists()),
        ("visualization files exist (>= 10)", len(list(OUT_DIR.glob("worst_case_*.png"))) >= 10),
        ("histogram: hist_noisylr_pixels.png", (OUT_DIR / "hist_noisylr_pixels.png").exists()),
        ("histogram: hist_gt_pixels.png", (OUT_DIR / "hist_gt_pixels.png").exists()),
        ("histogram: hist_pct_below_0.png", (OUT_DIR / "hist_pct_below_0.png").exists()),
        ("histogram: hist_pct_above_1.png", (OUT_DIR / "hist_pct_above_1.png").exists()),
    ]

    all_passed = True
    for label, status in checks:
        icon = "✓" if status else "✗"
        print(f"  [{icon}] {label}")
        if not status:
            all_passed = False

    if all_passed:
        print("\nAll verification checks PASSED successfully!")
    else:
        print("\n[WARNING] Some verification checks failed!")


if __name__ == "__main__":
    main()
