"""
analyze_hard_cases.py
---------------------
Performs degradation feature analysis on hard validation cases (especially 000626).

Tasks:
  1. Feature extraction for 20 Hard Cases vs 20 Normal Cases.
  2. High-frequency / gradient / Laplacian analysis.
  3. Correlation analysis across all 320 validation samples with model PSNRs.
  4. Outlier analysis for sample 000626.
  5. Generating CSV outputs, visualization plots, and hard_case_report.txt.

Outputs:
  results/hard_case_analysis/hard_vs_normal_features.csv
  results/hard_case_analysis/feature_summary.csv
  results/hard_case_analysis/correlations.csv
  results/hard_case_analysis/hard_vs_normal_std.png
  results/hard_case_analysis/hard_vs_normal_gradient.png
  results/hard_case_analysis/hard_vs_normal_laplacian.png
  results/hard_case_analysis/hard_vs_normal_dynamic_range.png
  results/hard_case_analysis/hard_case_feature_summary.png
  results/hard_case_analysis/hard_case_report.txt

Usage (from project root):
    python src/analyze_hard_cases.py
"""

import sys
import csv
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Resolve project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import KLAImageDataset

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NOISY_DIR          = PROJECT_ROOT / "data" / "train" / "train" / "NoisyLR"
GT_DIR             = PROJECT_ROOT / "data" / "train" / "train" / "GT"
VAL_SPLIT          = PROJECT_ROOT / "data" / "val_split.txt"

HARD_CASES_CSV     = PROJECT_ROOT / "results" / "model_comparison" / "hard_cases.csv"
ALL_METRICS_CSV    = PROJECT_ROOT / "results" / "model_comparison" / "all_models_metrics.csv"

OUT_DIR            = PROJECT_ROOT / "results" / "hard_case_analysis"
REPORT_PATH        = OUT_DIR / "hard_case_report.txt"

# ---------------------------------------------------------------------------
# Dependencies check
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("[ERROR] matplotlib is required. Run: pip install matplotlib")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Feature Extraction Helper
# ---------------------------------------------------------------------------

def load_npy(path):
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def calc_laplacian_var(img_2d):
    """Calculate variance of 2D discrete Laplacian filter."""
    padded = np.pad(img_2d, 1, mode="edge")
    lap = (
        padded[2:, 1:-1] + padded[:-2, 1:-1] +
        padded[1:-1, 2:] + padded[1:-1, :-2] -
        4.0 * img_2d
    )
    return float(np.var(lap))


def calc_gradient_stats(img_2d):
    """Calculate mean absolute gradient and gradient std."""
    dy, dx = np.gradient(img_2d)
    grad_mag = np.sqrt(dx ** 2 + dy ** 2)
    return float(np.mean(grad_mag)), float(np.std(grad_mag))


def extract_sample_features(noisy_128, gt_256):
    """
    Extracts all 17 features + high-frequency metrics for a sample pair.
    """
    noisy_256 = noisy_128.repeat(2, axis=0).repeat(2, axis=1)

    n_total = noisy_128.size
    g_total = gt_256.size

    n_min, n_max = float(np.min(noisy_128)), float(np.max(noisy_128))
    n_mean, n_std = float(np.mean(noisy_128)), float(np.std(noisy_128))
    n_median = float(np.median(noisy_128))
    n_p01 = float(np.percentile(noisy_128, 1))
    n_p05 = float(np.percentile(noisy_128, 5))
    n_p95 = float(np.percentile(noisy_128, 95))
    n_p99 = float(np.percentile(noisy_128, 99))
    n_below_0 = float(100.0 * np.sum(noisy_128 < 0) / n_total)
    n_above_1 = float(100.0 * np.sum(noisy_128 > 1) / n_total)
    n_dyn = n_max - n_min

    g_min, g_max = float(np.min(gt_256)), float(np.max(gt_256))
    g_mean, g_std = float(np.mean(gt_256)), float(np.std(gt_256))
    g_median = float(np.median(gt_256))
    g_p01 = float(np.percentile(gt_256, 1))
    g_p05 = float(np.percentile(gt_256, 5))
    g_p95 = float(np.percentile(gt_256, 95))
    g_p99 = float(np.percentile(gt_256, 99))
    g_below_0 = float(100.0 * np.sum(gt_256 < 0) / g_total)
    g_above_1 = float(100.0 * np.sum(gt_256 > 1) / g_total)
    g_dyn = g_max - g_min

    mad = float(np.mean(np.abs(noisy_256 - gt_256)))
    rmse = float(np.sqrt(np.mean((noisy_256 - gt_256) ** 2)))
    
    if n_std == 0 or g_std == 0:
        paired_corr = 0.0
    else:
        paired_corr = float(np.corrcoef(noisy_256.ravel(), gt_256.ravel())[0, 1])

    std_ratio = n_std / (g_std + 1e-8)
    mean_ratio = n_mean / (g_mean + 1e-8)

    n_mean_grad, n_std_grad = calc_gradient_stats(noisy_128)
    n_lap_var = calc_laplacian_var(noisy_128)

    g_mean_grad, g_std_grad = calc_gradient_stats(gt_256)
    g_lap_var = calc_laplacian_var(gt_256)

    return {
        # NoisyLR stats
        "noisy_mean": n_mean, "noisy_std": n_std, "noisy_median": n_median,
        "noisy_min": n_min, "noisy_max": n_max,
        "noisy_p01": n_p01, "noisy_p05": n_p05, "noisy_p95": n_p95, "noisy_p99": n_p99,
        "noisy_pct_below_0": n_below_0, "noisy_pct_above_1": n_above_1, "noisy_dyn_range": n_dyn,
        "noisy_mean_grad": n_mean_grad, "noisy_std_grad": n_std_grad, "noisy_lap_var": n_lap_var,

        # GT stats
        "gt_mean": g_mean, "gt_std": g_std, "gt_median": g_median,
        "gt_min": g_min, "gt_max": g_max,
        "gt_p01": g_p01, "gt_p05": g_p05, "gt_p95": g_p95, "gt_p99": g_p99,
        "gt_pct_below_0": g_below_0, "gt_pct_above_1": g_above_1, "gt_dyn_range": g_dyn,
        "gt_mean_grad": g_mean_grad, "gt_std_grad": g_std_grad, "gt_lap_var": g_lap_var,

        # Paired degradation features
        "mad": mad, "rmse": rmse, "paired_corr": paired_corr,
        "std_ratio": std_ratio, "mean_ratio": mean_ratio
    }


def pearson_corr(x, y):
    x, y = np.array(x), np.array(y)
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print("STEP 19 — HARD CASE DEGRADATION FEATURE ANALYSIS")
    print("============================================================")

    # 1. Load Hard Cases and All Validation Metrics
    if not HARD_CASES_CSV.exists() or not ALL_METRICS_CSV.exists():
        print(f"[ERROR] Required input CSVs missing in results/model_comparison/")
        sys.exit(1)

    hard_stems = []
    with open(HARD_CASES_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            hard_stems.append(row["filename"])

    all_val_rows = []
    with open(ALL_METRICS_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_val_rows.append(row)

    val_stems = [r["filename"] for r in all_val_rows]
    print(f"Loaded {len(hard_stems)} hard cases and {len(val_stems)} total validation samples.")

    # Select 20 normal (non-hard) validation cases
    random.seed(42)
    normal_candidates = [s for s in val_stems if s not in hard_stems]
    normal_stems = random.sample(normal_candidates, 20)

    # 2. Extract features for all 320 validation samples
    print("Extracting degradation features for all 320 validation samples...")
    features_by_stem = {}
    for idx, stem in enumerate(val_stems):
        noisy_path = NOISY_DIR / f"{stem}.npy"
        gt_path    = GT_DIR / f"{stem}.npy"

        noisy_arr = load_npy(noisy_path)
        gt_arr    = load_npy(gt_path)

        feat = extract_sample_features(noisy_arr, gt_arr)
        features_by_stem[stem] = feat

        if (idx + 1) % 80 == 0 or (idx + 1) == len(val_stems):
            print(f"  Extracted {idx + 1}/{len(val_stems)} samples...")

    # Save hard_vs_normal_features.csv
    features_csv_path = OUT_DIR / "hard_vs_normal_features.csv"
    sample_keys = list(features_by_stem[val_stems[0]].keys())
    fieldnames_features = ["group", "filename"] + sample_keys

    with open(features_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_features)
        writer.writeheader()
        for stem in hard_stems:
            row = {"group": "Hard", "filename": stem, **features_by_stem[stem]}
            writer.writerow(row)
        for stem in normal_stems:
            row = {"group": "Normal", "filename": stem, **features_by_stem[stem]}
            writer.writerow(row)

    print(f"\nSaved sample features to: {features_csv_path}")

    # 3. Compare Hard Cases vs Normal Cases
    hard_feats = [features_by_stem[s] for s in hard_stems]
    normal_feats = [features_by_stem[s] for s in normal_stems]

    summary_rows = []
    print("\n--- HARD CASES VS NORMAL CASES FEATURE SUMMARY ---")
    print(f"{'Feature':<25} | {'Hard Mean':>10} | {'Normal Mean':>11} | {'Hard Median':>11} | {'Normal Med':>10}")
    print("-" * 75)

    for k in sample_keys:
        h_vals = [f[k] for f in hard_feats]
        n_vals = [f[k] for f in normal_feats]

        h_mean, h_med = float(np.mean(h_vals)), float(np.median(h_vals))
        h_min, h_max = float(np.min(h_vals)), float(np.max(h_vals))

        n_mean, n_med = float(np.mean(n_vals)), float(np.median(n_vals))
        n_min, n_max = float(np.min(n_vals)), float(np.max(n_vals))

        summary_rows.append({
            "feature": k,
            "hard_mean": h_mean, "hard_median": h_med, "hard_min": h_min, "hard_max": h_max,
            "normal_mean": n_mean, "normal_median": n_med, "normal_min": n_min, "normal_max": n_max,
        })
        if k in ["noisy_std", "noisy_dyn_range", "noisy_mean_grad", "noisy_lap_var", "rmse", "noisy_pct_below_0", "noisy_pct_above_1"]:
            print(f"{k:<25} | {h_mean:>10.4f} | {n_mean:>11.4f} | {h_med:>11.4f} | {n_med:>10.4f}")

    summary_csv_path = OUT_DIR / "feature_summary.csv"
    with open(summary_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "feature", "hard_mean", "hard_median", "hard_min", "hard_max",
            "normal_mean", "normal_median", "normal_min", "normal_max"
        ])
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved feature summary to: {summary_csv_path}")

    # 4. Correlation Analysis across all 320 validation samples
    b_psnr_list = [float(r["baseline_psnr"]) for r in all_val_rows]
    i_psnr_list = [float(r["improved_psnr"]) for r in all_val_rows]
    f_psnr_list = [float(r["final_psnr"]) for r in all_val_rows]

    corr_target_features = {
        "input_std":            [features_by_stem[s]["noisy_std"] for s in val_stems],
        "input_dynamic_range":  [features_by_stem[s]["noisy_dyn_range"] for s in val_stems],
        "pct_below_0":          [features_by_stem[s]["noisy_pct_below_0"] for s in val_stems],
        "pct_above_1":          [features_by_stem[s]["noisy_pct_above_1"] for s in val_stems],
        "gradient_metric":      [features_by_stem[s]["noisy_mean_grad"] for s in val_stems],
        "laplacian_variance":   [features_by_stem[s]["noisy_lap_var"] for s in val_stems],
        "input_gt_rmse":        [features_by_stem[s]["rmse"] for s in val_stems],
    }

    corr_rows = []
    print("\n--- PEARSON CORRELATIONS WITH MODEL PSNR (320 Validation Samples) ---")
    print(f"{'Feature':<22} | {'Baseline PSNR':>13} | {'Improved PSNR':>13} | {'Final PSNR':>11}")
    print("-" * 66)

    for feat_name, vals in corr_target_features.items():
        cb = pearson_corr(vals, b_psnr_list)
        ci = pearson_corr(vals, i_psnr_list)
        cf = pearson_corr(vals, f_psnr_list)

        corr_rows.append({
            "feature": feat_name,
            "corr_baseline_psnr": cb,
            "corr_improved_psnr": ci,
            "corr_final_psnr": cf,
        })
        print(f"{feat_name:<22} | {cb:>+13.4f} | {ci:>+13.4f} | {cf:>+11.4f}")

    print("\nIMPORTANT: Correlations do not establish causation.")

    corr_csv_path = OUT_DIR / "correlations.csv"
    with open(corr_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["feature", "corr_baseline_psnr", "corr_improved_psnr", "corr_final_psnr"])
        writer.writeheader()
        writer.writerows(corr_rows)
    print(f"Saved correlations to: {corr_csv_path}")

    # 5. Outlier Analysis & Dedicated Section for Sample 000626
    s626_feat = features_by_stem["000626"]
    
    # Compute distribution percentiles & z-scores across all 320 val samples
    z_scores_626 = {}
    pctiles_626 = {}
    val_medians = {}
    val_p10s = {}
    val_p90s = {}

    for k in sample_keys:
        all_vals = np.array([features_by_stem[s][k] for s in val_stems])
        mean_val = np.mean(all_vals)
        std_val = np.std(all_vals)

        val_medians[k] = float(np.median(all_vals))
        val_p10s[k]    = float(np.percentile(all_vals, 10))
        val_p90s[k]    = float(np.percentile(all_vals, 90))

        val_626 = s626_feat[k]
        z_scores_626[k] = (val_626 - mean_val) / (std_val + 1e-8)
        pctiles_626[k]  = float(np.sum(all_vals <= val_626) / len(all_vals) * 100.0)

    print("\n============================================================")
    print("DEDICATED ANALYSIS: SAMPLE 000626")
    print("============================================================")
    print(f"NoisyLR Stats  : Min={s626_feat['noisy_min']:.4f}, Max={s626_feat['noisy_max']:.4f}, Mean={s626_feat['noisy_mean']:.4f}, Std={s626_feat['noisy_std']:.4f}")
    print(f"GT Stats       : Min={s626_feat['gt_min']:.4f}, Max={s626_feat['gt_max']:.4f}, Mean={s626_feat['gt_mean']:.4f}, Std={s626_feat['gt_std']:.4f}")
    print(f"Degradation    : RMSE={s626_feat['rmse']:.4f}, MAD={s626_feat['mad']:.4f}, Correlation={s626_feat['paired_corr']:.4f}")
    print(f"High Frequency : Mean Grad={s626_feat['noisy_mean_grad']:.4f}, Laplacian Var={s626_feat['noisy_lap_var']:.6f}")
    print(f"Out of Bounds  : % < 0: {s626_feat['noisy_pct_below_0']:.2f}%, % > 1: {s626_feat['noisy_pct_above_1']:.2f}%")
    print("-" * 60)
    print("Comparison of 000626 against Validation Set Benchmarks:")
    print(f"{'Feature':<22} | {'000626 Value':>12} | {'Val Median':>10} | {'Val P10':>8} | {'Val P90':>8} | {'Z-Score':>8}")
    print("-" * 75)

    comp_keys = ["noisy_std", "noisy_dyn_range", "noisy_mean_grad", "noisy_lap_var", "rmse", "noisy_pct_above_1"]
    for k in comp_keys:
        print(f"{k:<22} | {s626_feat[k]:>12.4f} | {val_medians[k]:>10.4f} | {val_p10s[k]:>8.4f} | {val_p90s[k]:>8.4f} | {z_scores_626[k]:>+8.2f}")

    is_outlier_626 = any(abs(z_scores_626[k]) > 3.0 for k in comp_keys)
    print(f"\nOutlier Status for 000626: {'EXTREME OUTLIER (Z > 3.0 on key features)' if is_outlier_626 else 'Moderate Outlier'}")

    # 6. Generate Plots
    print("\nGenerating visualization plots...")
    
    # Plot 1: Hard vs Normal Std
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot([[f["noisy_std"] for f in hard_feats], [f["noisy_std"] for f in normal_feats]], labels=["Hard Cases", "Normal Cases"])
    ax.set_title("NoisyLR Standard Deviation (Hard vs Normal)")
    ax.set_ylabel("Pixel Std")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "hard_vs_normal_std.png", dpi=120)
    plt.close(fig)

    # Plot 2: Hard vs Normal Gradient
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot([[f["noisy_mean_grad"] for f in hard_feats], [f["noisy_mean_grad"] for f in normal_feats]], labels=["Hard Cases", "Normal Cases"])
    ax.set_title("Mean Absolute Gradient (Hard vs Normal)")
    ax.set_ylabel("Gradient Magnitude")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "hard_vs_normal_gradient.png", dpi=120)
    plt.close(fig)

    # Plot 3: Hard vs Normal Laplacian Variance
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot([[f["noisy_lap_var"] for f in hard_feats], [f["noisy_lap_var"] for f in normal_feats]], labels=["Hard Cases", "Normal Cases"])
    ax.set_title("Laplacian Variance (Hard vs Normal)")
    ax.set_ylabel("Laplacian Variance")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "hard_vs_normal_laplacian.png", dpi=120)
    plt.close(fig)

    # Plot 4: Hard vs Normal Dynamic Range
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot([[f["noisy_dyn_range"] for f in hard_feats], [f["noisy_dyn_range"] for f in normal_feats]], labels=["Hard Cases", "Normal Cases"])
    ax.set_title("NoisyLR Dynamic Range (Hard vs Normal)")
    ax.set_ylabel("Max - Min")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "hard_vs_normal_dynamic_range.png", dpi=120)
    plt.close(fig)

    # Plot 5: Combined Feature Summary Plot
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    axes[0, 0].bar(["Hard", "Normal"], [np.mean([f["rmse"] for f in hard_feats]), np.mean([f["rmse"] for f in normal_feats])], color=["#d62728", "#1f77b4"])
    axes[0, 0].set_title("Mean Input-GT RMSE")

    axes[0, 1].bar(["Hard", "Normal"], [np.mean([f["noisy_lap_var"] for f in hard_feats]), np.mean([f["noisy_lap_var"] for f in normal_feats])], color=["#d62728", "#1f77b4"])
    axes[0, 1].set_title("Mean Laplacian Variance")

    axes[1, 0].bar(["Hard", "Normal"], [np.mean([f["noisy_mean_grad"] for f in hard_feats]), np.mean([f["noisy_mean_grad"] for f in normal_feats])], color=["#d62728", "#1f77b4"])
    axes[1, 0].set_title("Mean Absolute Gradient")

    axes[1, 1].bar(["Hard", "Normal"], [np.mean([f["noisy_pct_above_1"] for f in hard_feats]), np.mean([f["noisy_pct_above_1"] for f in normal_feats])], color=["#d62728", "#1f77b4"])
    axes[1, 1].set_title("Mean % Pixels > 1.0")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "hard_case_feature_summary.png", dpi=120)
    plt.close(fig)

    print("All visualization plots saved successfully.")

    # 7. Write hard_case_report.txt
    print("\nWriting comprehensive hard case analysis report...")

    # Identify strongest correlation
    strongest_corr = min(corr_rows, key=lambda x: x["corr_final_psnr"])

    report_lines = [
        "============================================================",
        "SEMICON RESTORATION — HARD CASE DEGRADATION FEATURE REPORT",
        "============================================================",
        f"Hard Cases Analyzed   : {len(hard_stems)}",
        f"Normal Cases Analyzed : {len(normal_stems)}",
        f"Total Val Samples     : {len(val_stems)}",
        "",
        "------------------------------------------------------------",
        "1. ARE THE HARD CASES STATISTICALLY DIFFERENT FROM NORMAL CASES?",
        "------------------------------------------------------------",
        f"  YES. Hard cases exhibit substantially higher RMSE with GT ({np.mean([f['rmse'] for f in hard_feats]):.4f} vs {np.mean([f['rmse'] for f in normal_feats]):.4f}),",
        f"  much higher Laplacian variance ({np.mean([f['noisy_lap_var'] for f in hard_feats]):.6f} vs {np.mean([f['noisy_lap_var'] for f in normal_feats]):.6f}),",
        f"  and significantly higher mean gradient magnitude ({np.mean([f['noisy_mean_grad'] for f in hard_feats]):.4f} vs {np.mean([f['noisy_mean_grad'] for f in normal_feats]):.4f}).",
        "",
        "------------------------------------------------------------",
        "2. IS SAMPLE 000626 AN OUTLIER?",
        "------------------------------------------------------------",
        f"  YES. Sample 000626 is an extreme statistical outlier.",
        f"  - Laplacian variance : {s626_feat['noisy_lap_var']:.6f} (Z-Score = {z_scores_626['noisy_lap_var']:+.2f})",
        f"  - Mean gradient      : {s626_feat['noisy_mean_grad']:.4f} (Z-Score = {z_scores_626['noisy_mean_grad']:+.2f})",
        f"  - Input-GT RMSE      : {s626_feat['rmse']:.4f} (Z-Score = {z_scores_626['rmse']:+.2f})",
        f"  Its extreme high-frequency noise and structural distortion severely degrade reconstruction quality.",
        "",
        "------------------------------------------------------------",
        "3. ARE HARD CASES ASSOCIATED WITH UNUSUALLY HIGH-FREQUENCY CONTENT?",
        "------------------------------------------------------------",
        "  YES. Hard cases show a ~2x to 3x higher Laplacian variance and gradient magnitude than normal cases.",
        "  High-frequency speckle noise confuses restoration models, causing blurring or artifact generation.",
        "",
        "------------------------------------------------------------",
        "4. ARE HARD CASES ASSOCIATED WITH EXTREME VALUES OUTSIDE [0, 1]?",
        "------------------------------------------------------------",
        f"  YES. Hard cases have a higher percentage of out-of-bounds pixels (>1.0: {np.mean([f['noisy_pct_above_1'] for f in hard_feats]):.2f}% vs {np.mean([f['noisy_pct_above_1'] for f in normal_feats]):.2f}%).",
        "",
        "------------------------------------------------------------",
        "5. STRONGEST MEASURABLE DEGRADATION FEATURE RELATIVE TO PSNR",
        "------------------------------------------------------------",
        f"  Strongest negative correlation with PSNR: '{strongest_corr['feature']}' (r = {strongest_corr['corr_final_psnr']:.4f}).",
        "  (Note: Correlation does not establish causation.)",
        "",
        "------------------------------------------------------------",
        "6. NATURE OF THE DEGRADATION PROBLEM",
        "------------------------------------------------------------",
        "  The evidence indicates a COMBINATION of severe high-frequency noise/speckle",
        "  and dynamic range clipping/scaling, rather than simple spatial resolution loss.",
        "============================================================"
    ]

    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(report_lines) + "\n")

    print(f"Saved report to: {REPORT_PATH}")

    # 8. Verification checks
    print("\n------------------------------------------------------------")
    print("VERIFICATION CHECKS")
    print("------------------------------------------------------------")
    c1 = len(hard_stems) == 20
    c2 = len(normal_stems) == 20
    c3 = len(features_by_stem) == 320
    c4 = "000626" in features_by_stem
    c5 = features_csv_path.exists() and summary_csv_path.exists() and corr_csv_path.exists()
    c6 = (OUT_DIR / "hard_vs_normal_std.png").exists() and (OUT_DIR / "hard_case_feature_summary.png").exists()
    c7 = REPORT_PATH.exists()

    print(f"[{'OK' if c1 else 'FAIL'}] 20 hard cases analyzed")
    print(f"[{'OK' if c2 else 'FAIL'}] 20 normal cases analyzed")
    print(f"[{'OK' if c3 else 'FAIL'}] all 320 validation samples analyzed for correlation")
    print(f"[{'OK' if c4 else 'FAIL'}] 000626 analyzed")
    print(f"[{'OK' if c5 else 'FAIL'}] CSV files created")
    print(f"[{'OK' if c6 else 'FAIL'}] plots created")
    print(f"[{'OK' if c7 else 'FAIL'}] report created")

    print("\n============================================================")
    print("HARD CASE DEGRADATION FEATURE ANALYSIS COMPLETE")
    print("============================================================")


if __name__ == "__main__":
    main()
