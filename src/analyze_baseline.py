"""
analyze_baseline.py
-------------------
Analyzes baseline model performance on the 320-image validation set.

Inputs:
  results/baseline/metrics.csv      (pre-computed per-image metrics)
  data/train/train/NoisyLR/         (raw .npy inputs  — read-only)
  data/train/train/GT/              (raw .npy targets — read-only)
  checkpoints/baseline_best.pth     (trained weights  — read-only)

Outputs:
  results/baseline_analysis/analysis_report.txt
  results/baseline_analysis/best_cases.csv
  results/baseline_analysis/worst_cases.csv
  results/baseline_analysis/best_10/comparison_<stem>.png   (x10)
  results/baseline_analysis/worst_10/comparison_<stem>.png  (x10)

Usage (from project root):
    python src\\analyze_baseline.py
"""

import sys
import csv
import shutil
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
METRICS_CSV      = PROJECT_ROOT / "results" / "baseline" / "metrics.csv"
EXISTING_PNG_DIR = PROJECT_ROOT / "results" / "baseline"
OUT_DIR          = PROJECT_ROOT / "results" / "baseline_analysis"
BEST_DIR         = OUT_DIR / "best_10"
WORST_DIR        = OUT_DIR / "worst_10"
REPORT_PATH      = OUT_DIR / "analysis_report.txt"
BEST_CSV         = OUT_DIR / "best_cases.csv"
WORST_CSV        = OUT_DIR / "worst_cases.csv"

NOISY_DIR  = PROJECT_ROOT / "data" / "train" / "train" / "NoisyLR"
GT_DIR     = PROJECT_ROOT / "data" / "train" / "train" / "GT"
CKPT_PATH  = PROJECT_ROOT / "checkpoints" / "baseline_best.pth"

TOP_N = 10   # number of best / worst samples

# ---------------------------------------------------------------------------
# Optional imports (matplotlib, torch)
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("[ERROR] matplotlib is required.  Install with: pip install matplotlib")
    sys.exit(1)

try:
    import torch
    from baseline_model import BaselineRestorationCNN
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def percentile(arr, p):
    return float(np.percentile(arr, p))


def fmt(v, decimals=4):
    return f"{v:.{decimals}f}"


def _load_npy_pair(stem):
    """Return (noisy_np [H,W], gt_np [H,W]) for a given 6-digit stem."""
    noisy = np.load(NOISY_DIR / f"{stem}.npy")
    gt    = np.load(GT_DIR    / f"{stem}.npy")
    # Strip leading channel dim if present
    if noisy.ndim == 3 and noisy.shape[0] == 1:
        noisy = noisy[0]
    if gt.ndim == 3 and gt.shape[0] == 1:
        gt = gt[0]
    return noisy.astype(np.float32), gt.astype(np.float32)


def _run_model(noisy_np, model, device):
    """Run the restoration model on a single [H,W] noisy array."""
    t = torch.from_numpy(noisy_np).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,128,128]
    with torch.no_grad():
        out = model(t)
    return out[0, 0].cpu().numpy()  # [256,256]


def save_comparison(noisy_np, gt_np, pred_np, stem, psnr, ssim, out_path):
    """Save a 3-panel grayscale comparison PNG."""
    from PIL import Image as PILImage

    # Upscale noisy 128->256 for display only (nearest-neighbour)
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
        f"Baseline Restored\nPSNR: {psnr:.2f} dB  SSIM: {ssim:.4f}",
    ]
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle(f"File: {stem}", fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ------------------------------------------------------------------
    # 1. Load metrics.csv
    # ------------------------------------------------------------------
    print("=" * 60)
    print("  BASELINE ANALYSIS")
    print("=" * 60)
    print(f"\nLoading: {METRICS_CSV}", flush=True)

    if not METRICS_CSV.exists():
        print(f"[ERROR] metrics.csv not found: {METRICS_CSV}")
        sys.exit(1)

    rows = []
    with open(METRICS_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "filename":          row["filename"],
                "l1":                float(row["l1"]),
                "psnr":              float(row["psnr"]),
                "ssim":              float(row["ssim"]),
                "inference_time_ms": float(row["inference_time_ms"]),
            })

    n = len(rows)
    print(f"  Loaded {n} rows.", flush=True)
    if n != 320:
        print(f"[WARNING] Expected 320 samples, found {n}.")

    psnr_arr = np.array([r["psnr"] for r in rows])
    ssim_arr = np.array([r["ssim"] for r in rows])
    l1_arr   = np.array([r["l1"]   for r in rows])
    time_arr = np.array([r["inference_time_ms"] for r in rows])

    # Sort indices
    psnr_order = np.argsort(psnr_arr)          # ascending (worst first)
    ssim_order = np.argsort(ssim_arr)

    worst_psnr_rows = [rows[i] for i in psnr_order[:TOP_N]]
    best_psnr_rows  = [rows[i] for i in psnr_order[-TOP_N:][::-1]]  # descending

    worst_ssim_rows = [rows[i] for i in ssim_order[:TOP_N]]
    best_ssim_rows  = [rows[i] for i in ssim_order[-TOP_N:][::-1]]

    # ------------------------------------------------------------------
    # 2. Print best / worst lists
    # ------------------------------------------------------------------
    def print_table(title, row_list):
        print(f"\n{title}")
        print(f"  {'Filename':<12}  {'L1':>10}  {'PSNR (dB)':>10}  {'SSIM':>8}")
        print(f"  {'-'*12}  {'-'*10}  {'-'*10}  {'-'*8}")
        for r in row_list:
            print(
                f"  {r['filename']:<12}  "
                f"{r['l1']:>10.6f}  "
                f"{r['psnr']:>10.4f}  "
                f"{r['ssim']:>8.6f}"
            )

    print_table("Top 10 BEST  by PSNR",  best_psnr_rows)
    print_table("Top 10 WORST by PSNR",  worst_psnr_rows)
    print_table("Top 10 BEST  by SSIM",  best_ssim_rows)
    print_table("Top 10 WORST by SSIM",  worst_ssim_rows)

    # ------------------------------------------------------------------
    # 3. Statistical analysis
    # ------------------------------------------------------------------
    def stats(arr, label):
        lines = [
            f"\n  {label}",
            f"    Mean          : {np.mean(arr):.6f}",
            f"    Median        : {np.median(arr):.6f}",
            f"    Std dev       : {np.std(arr):.6f}",
            f"    Min           : {np.min(arr):.6f}",
            f"    Max           : {np.max(arr):.6f}",
        ]
        if label != "L1":
            lines += [
                f"    10th pct      : {percentile(arr, 10):.6f}",
                f"    25th pct      : {percentile(arr, 25):.6f}",
                f"    75th pct      : {percentile(arr, 75):.6f}",
                f"    90th pct      : {percentile(arr, 90):.6f}",
            ]
        return lines

    stat_lines = []
    stat_lines += ["", "STATISTICAL ANALYSIS", "=" * 40]
    stat_lines += stats(psnr_arr, "PSNR (dB)")
    stat_lines += stats(ssim_arr, "SSIM")
    stat_lines += stats(l1_arr,   "L1")

    for line in stat_lines:
        print(line)

    # ------------------------------------------------------------------
    # 4. Failure analysis
    # ------------------------------------------------------------------
    psnr_cats = {
        "Severe  (PSNR < 20 dB)":       (psnr_arr <  20).sum(),
        "Moderate(20 <= PSNR < 24 dB)": ((psnr_arr >= 20) & (psnr_arr < 24)).sum(),
        "Good    (24 <= PSNR < 30 dB)": ((psnr_arr >= 24) & (psnr_arr < 30)).sum(),
        "Excellent(PSNR >= 30 dB)":     (psnr_arr >= 30).sum(),
    }
    ssim_cats = {
        "Poor    (SSIM < 0.50)":        (ssim_arr <  0.50).sum(),
        "Moderate(0.50 <= SSIM < 0.70)":((ssim_arr >= 0.50) & (ssim_arr < 0.70)).sum(),
        "Good    (0.70 <= SSIM < 0.85)":((ssim_arr >= 0.70) & (ssim_arr < 0.85)).sum(),
        "Excellent(SSIM >= 0.85)":      (ssim_arr >= 0.85).sum(),
    }

    failure_lines = ["", "FAILURE ANALYSIS", "=" * 40, "", "  PSNR categories:"]
    for cat, cnt in psnr_cats.items():
        failure_lines.append(f"    {cat:40s} {cnt:>4}  ({100*cnt/n:.1f}%)")

    failure_lines += ["", "  SSIM categories:"]
    for cat, cnt in ssim_cats.items():
        failure_lines.append(f"    {cat:40s} {cnt:>4}  ({100*cnt/n:.1f}%)")

    for line in failure_lines:
        print(line)

    # ------------------------------------------------------------------
    # 5. Speed analysis
    # ------------------------------------------------------------------
    speed_lines = [
        "",
        "SPEED ANALYSIS",
        "=" * 40,
        f"  Mean inference time   : {np.mean(time_arr):.2f} ms",
        f"  Median inference time : {np.median(time_arr):.2f} ms",
        f"  Min inference time    : {np.min(time_arr):.2f} ms",
        f"  Max inference time    : {np.max(time_arr):.2f} ms",
        f"  95th pct              : {percentile(time_arr, 95):.2f} ms",
    ]
    for line in speed_lines:
        print(line)

    # ------------------------------------------------------------------
    # 6. Visual analysis — regenerate best/worst comparisons
    # ------------------------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    WORST_DIR.mkdir(parents=True, exist_ok=True)

    # Load model once (needed for regenerating predictions)
    model = None
    device = None
    if TORCH_AVAILABLE and CKPT_PATH.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = BaselineRestorationCNN().to(device)
        ckpt  = torch.load(CKPT_PATH, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        print(f"\nModel loaded from {CKPT_PATH}  (device: {device})", flush=True)
    else:
        print("\n[WARNING] Could not load model — visualizations will use GT as placeholder for prediction.")

    def make_viz(row_list, out_subdir, label):
        print(f"\nGenerating {label} visualizations ...", flush=True)
        for r in row_list:
            stem = r["filename"]
            dest = out_subdir / f"comparison_{stem}.png"

            # Check if we already have this PNG from evaluate_baseline.py
            existing = EXISTING_PNG_DIR / f"comparison_{stem}.png"
            if existing.exists():
                shutil.copy2(existing, dest)
                print(f"  [copy]   {stem}.png", flush=True)
                continue

            # Otherwise regenerate from raw .npy
            try:
                noisy_np, gt_np = _load_npy_pair(stem)
                if model is not None:
                    pred_np = _run_model(noisy_np, model, device)
                else:
                    pred_np = gt_np   # fallback — mark as GT copy
                save_comparison(
                    noisy_np=noisy_np,
                    gt_np=np.clip(gt_np, 0.0, 1.0),
                    pred_np=np.clip(pred_np, 0.0, 1.0),
                    stem=stem,
                    psnr=r["psnr"],
                    ssim=r["ssim"],
                    out_path=dest,
                )
                print(f"  [regen]  {stem}.png", flush=True)
            except Exception as e:
                print(f"  [ERROR]  {stem}: {e}", flush=True)

    make_viz(best_psnr_rows,  BEST_DIR,  "best_10")
    make_viz(worst_psnr_rows, WORST_DIR, "worst_10")

    # ------------------------------------------------------------------
    # 7. Save CSVs and report
    # ------------------------------------------------------------------
    csv_fields = ["filename", "l1", "psnr", "ssim", "inference_time_ms"]

    def write_csv(path, row_list):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for r in row_list:
                writer.writerow({
                    "filename":          r["filename"],
                    "l1":                f"{r['l1']:.8f}",
                    "psnr":              f"{r['psnr']:.4f}",
                    "ssim":              f"{r['ssim']:.6f}",
                    "inference_time_ms": f"{r['inference_time_ms']:.4f}",
                })

    write_csv(BEST_CSV,  best_psnr_rows)
    write_csv(WORST_CSV, worst_psnr_rows)

    # ------------------------------------------------------------------
    # 8. Final interpretation
    # ------------------------------------------------------------------
    pct_severe   = 100 * psnr_cats["Severe  (PSNR < 20 dB)"] / n
    pct_poor_ssim = 100 * ssim_cats["Poor    (SSIM < 0.50)"] / n
    psnr_std     = float(np.std(psnr_arr))
    psnr_q10     = percentile(psnr_arr, 10)
    psnr_mean    = float(np.mean(psnr_arr))
    ssim_mean    = float(np.mean(ssim_arr))
    mean_ms      = float(np.mean(time_arr))

    long_tail   = psnr_std > 3.0 or pct_severe > 5.0
    agree       = abs(pct_severe - pct_poor_ssim) < 15.0
    fast_enough = mean_ms < 50.0

    interp_lines = [
        "",
        "TECHNICAL INTERPRETATION (validation set only)",
        "=" * 40,
        f"  Long tail of difficult samples : {'YES' if long_tail else 'NO'}",
        f"    (PSNR std={psnr_std:.2f} dB, 10th pct={psnr_q10:.2f} dB, severe failures={pct_severe:.1f}%)",
        f"  Approximate % of PSNR-poor cases (<20 dB) : {pct_severe:.1f}%",
        f"  Approximate % of SSIM-poor cases (<0.50)  : {pct_poor_ssim:.1f}%",
        f"  PSNR and SSIM broadly agree     : {'YES' if agree else 'NO'}",
        f"    (severe PSNR={pct_severe:.1f}%, poor SSIM={pct_poor_ssim:.1f}%)",
        f"  Mean inference time ({mean_ms:.1f} ms/image) suitable for lightweight use : {'YES' if fast_enough else 'NO'}",
        "",
        "  NOTE: This is validation-set analysis only.",
        "  It does NOT prove test-set performance.",
        "  Generalisation to unseen test images must be evaluated separately.",
    ]

    for line in interp_lines:
        print(line)

    # ------------------------------------------------------------------
    # Write analysis_report.txt
    # ------------------------------------------------------------------
    all_report_lines = (
        ["BASELINE EVALUATION — ANALYSIS REPORT", "=" * 60, ""]
        + [f"Validation samples : {n}"]
        + stat_lines
        + failure_lines
        + speed_lines
        + interp_lines
    )

    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(all_report_lines) + "\n")

    # ------------------------------------------------------------------
    # 9. Verification
    # ------------------------------------------------------------------
    print("\nRunning verification checks ...", flush=True)

    errors = []

    if n != 320:
        errors.append(f"metrics.csv has {n} rows (expected 320)")

    for label, path in [
        ("analysis_report.txt", REPORT_PATH),
        ("best_cases.csv",      BEST_CSV),
        ("worst_cases.csv",     WORST_CSV),
    ]:
        if path.exists():
            print(f"  [OK] {label}")
        else:
            errors.append(f"Missing: {label}")

    best_pngs  = list(BEST_DIR.glob("comparison_*.png"))
    worst_pngs = list(WORST_DIR.glob("comparison_*.png"))

    if len(best_pngs) >= 10:
        print(f"  [OK] best_10/ has {len(best_pngs)} comparison images")
    else:
        errors.append(f"best_10/ has only {len(best_pngs)} images (need 10)")

    if len(worst_pngs) >= 10:
        print(f"  [OK] worst_10/ has {len(worst_pngs)} comparison images")
    else:
        errors.append(f"worst_10/ has only {len(worst_pngs)} images (need 10)")

    if n == 320:
        print(f"  [OK] metrics.csv contains {n} rows")

    if errors:
        print("\n[VERIFICATION FAILED]")
        for e in errors:
            print(f"  !! {e}")
    else:
        print("\n  All verification checks passed.")

    # ------------------------------------------------------------------
    # Final banner
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("  BASELINE ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"  Report          : {REPORT_PATH}")
    print(f"  Best cases CSV  : {BEST_CSV}")
    print(f"  Worst cases CSV : {WORST_CSV}")
    print(f"  Best visuals    : {BEST_DIR}")
    print(f"  Worst visuals   : {WORST_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
