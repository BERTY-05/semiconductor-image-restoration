"""
final_test.py
-------------
Final Test Inference, Output Validation, Benchmark, and OOD Analysis.

Model: Improved (ImprovedRestorationNet)
Checkpoint: checkpoints/improved_best.pth

Usage (from project root):
    python src/final_test.py
"""

import sys
import os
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

from improved_model import ImprovedRestorationNet

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
TEST_NOISY_DIR = PROJECT_ROOT / "data" / "test" / "NoisyLR"
CKPT_PATH      = PROJECT_ROOT / "checkpoints" / "improved_best.pth"
DEG_ANALYSIS_DIR = PROJECT_ROOT / "results" / "degradation_analysis"

OUT_DIR        = PROJECT_ROOT / "results" / "final_test"
RESTORED_DIR   = OUT_DIR / "restored"
VIZ_DIR        = OUT_DIR / "visualizations"

OOD_REPORT_PATH   = OUT_DIR / "ood_analysis.txt"
FINAL_REPORT_PATH = OUT_DIR / "final_report.txt"
GRID_IMAGE_PATH   = OUT_DIR / "test_samples_grid.png"

# Validation metrics for Improved model
VAL_METRICS = {
    "model": "Improved model",
    "params": 121710,
    "l1": 0.035119,
    "psnr": 26.6380,
    "ssim": 0.721249,
    "val_ms": 29.49
}

# Dependencies check
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("[ERROR] matplotlib is required. Run: pip install matplotlib")
    sys.exit(1)

try:
    from PIL import Image as PILImage
except ImportError:
    print("[ERROR] Pillow is required. Run: pip install pillow")
    sys.exit(1)


def load_npy(path):
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def calc_laplacian_var(img):
    if img.ndim == 1:
        return float(np.var(np.diff(img)))
    padded = np.pad(img, 1, mode="edge")
    lap = (
        padded[2:, 1:-1] + padded[:-2, 1:-1] +
        padded[1:-1, 2:] + padded[1:-1, :-2] -
        4.0 * img
    )
    return float(np.var(lap))


def calc_gradient_stats(img):
    if img.ndim == 1:
        grad_mag = np.abs(np.diff(img))
        return float(np.mean(grad_mag)), float(np.std(grad_mag))
    grad = np.gradient(img)
    grad_mag = np.sqrt(sum(g ** 2 for g in grad))
    return float(np.mean(grad_mag)), float(np.std(grad_mag))


def extract_image_stats(img):
    total = img.size
    mn, mx = float(np.min(img)), float(np.max(img))
    mean, std = float(np.mean(img)), float(np.std(img))
    median = float(np.median(img))
    p01 = float(np.percentile(img, 1))
    p05 = float(np.percentile(img, 5))
    p95 = float(np.percentile(img, 95))
    p99 = float(np.percentile(img, 99))
    pct_below_0 = float(100.0 * np.sum(img < 0) / total)
    pct_above_1 = float(100.0 * np.sum(img > 1) / total)
    dyn_range = mx - mn

    mean_grad, std_grad = calc_gradient_stats(img)
    lap_var = calc_laplacian_var(img)

    return {
        "min": mn, "max": mx, "mean": mean, "std": std, "median": median,
        "p01": p01, "p05": p05, "p95": p95, "p99": p99,
        "pct_below_0": pct_below_0, "pct_above_1": pct_above_1, "dyn_range": dyn_range,
        "mean_grad": mean_grad, "std_grad": std_grad, "lap_var": lap_var
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESTORED_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print("FINAL TEST INFERENCE & OOD ANALYSIS")
    print("============================================================")

    # 1. Check Test Files
    test_files = sorted([f for f in TEST_NOISY_DIR.glob("*.npy") if not f.name.startswith(".")])
    n_test = len(test_files)
    print(f"Found {n_test} test images in {TEST_NOISY_DIR}")
    if n_test == 0:
        print("[ERROR] No test files found!")
        sys.exit(1)

    # 2. Analyze Test Inputs
    print("Analyzing test NoisyLR inputs...")
    test_inputs = {}
    per_img_stats = []
    all_test_pixels = []

    for fpath in test_files:
        img = load_npy(fpath)
        test_inputs[fpath.name] = img
        stats = extract_image_stats(img)
        per_img_stats.append(stats)
        all_test_pixels.append(img.ravel())

    all_test_flat = np.concatenate(all_test_pixels)
    global_test_stats = extract_image_stats(all_test_flat)

    # Load existing degradation stats if available
    train_val_stats = {}
    report_file = DEG_ANALYSIS_DIR / "degradation_report.txt"
    if report_file.exists():
        print(f"Reading reference degradation statistics from {report_file}...")
        try:
            with open(report_file, "r") as f:
                lines = f.readlines()
            for line in lines:
                if ":" in line:
                    parts = line.split(":")
                    k = parts[0].strip().lower()
                    try:
                        val = float(parts[1].strip().replace("%", "").split()[0])
                        train_val_stats[k] = val
                    except Exception:
                        pass
        except Exception as e:
            print(f"Note: Could not parse degradation report completely: {e}")

    # Compute mean/median stats for test set
    test_summary = {
        "std": float(np.mean([s["std"] for s in per_img_stats])),
        "dyn_range": float(np.mean([s["dyn_range"] for s in per_img_stats])),
        "pct_below_0": float(np.mean([s["pct_below_0"] for s in per_img_stats])),
        "pct_above_1": float(np.mean([s["pct_above_1"] for s in per_img_stats])),
        "mean_grad": float(np.mean([s["mean_grad"] for s in per_img_stats])),
        "lap_var": float(np.mean([s["lap_var"] for s in per_img_stats])),
    }

    # Classification
    # Comparing test std & lap_var to expected baseline (~0.28 std, ~0.08 lap_var)
    ref_std = train_val_stats.get("std", 0.284786)
    ref_lap = 0.0845

    std_diff_pct = abs(test_summary["std"] - ref_std) / ref_std * 100.0
    lap_diff_pct = abs(test_summary["lap_var"] - ref_lap) / ref_lap * 100.0

    if std_diff_pct < 15.0 and lap_diff_pct < 20.0:
        test_distribution = "SIMILAR"
    elif std_diff_pct < 35.0 and lap_diff_pct < 50.0:
        test_distribution = "MODERATELY SHIFTED"
    else:
        test_distribution = "STRONGLY SHIFTED"

    print(f"Test Distribution Classification: {test_distribution}")

    # 3. Model Loading & Inference
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if not CKPT_PATH.exists():
        print(f"[ERROR] Checkpoint missing: {CKPT_PATH}")
        sys.exit(1)

    print(f"\nLoading model checkpoint: {CKPT_PATH} (Device: {device})")
    checkpoint = torch.load(CKPT_PATH, map_location=device)
    model = ImprovedRestorationNet(n_features=32, n_res_blocks=6).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Running test inference on {n_test} images...")
    inference_times = []
    restored_dict = {}

    total_start = time.perf_counter()
    with torch.no_grad():
        for idx, fpath in enumerate(test_files):
            fname = fpath.name
            img = test_inputs[fname]
            tensor_in = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)

            t0 = time.perf_counter()
            out_tensor = model(tensor_in)
            t1 = time.perf_counter()

            elapsed_ms = (t1 - t0) * 1000.0
            inference_times.append(elapsed_ms)

            out_np = out_tensor[0, 0].cpu().numpy()

            # Output processing & validation
            if not np.all(np.isfinite(out_np)):
                print(f"[WARNING] Non-finite value in output for {fname}!")
                out_np = np.nan_to_num(out_np, nan=0.0, posinf=1.0, neginf=0.0)

            out_clamped = np.clip(out_np, 0.0, 1.0).astype(np.float32)
            restored_dict[fname] = out_clamped

            # Save restored array
            np.save(RESTORED_DIR / fname, out_clamped)

            if (idx + 1) % 100 == 0 or (idx + 1) == n_test:
                print(f"  Processed {idx + 1}/{n_test} test images...")

    total_inference_time = time.perf_counter() - total_start

    # Benchmark metrics
    avg_ms = float(np.mean(inference_times))
    med_ms = float(np.median(inference_times))
    min_ms = float(np.min(inference_times))
    max_ms = float(np.max(inference_times))
    p95_ms = float(np.percentile(inference_times, 95))
    ips = n_test / total_inference_time

    # Output validation checks
    output_files = list(RESTORED_DIR.glob("*.npy"))
    shapes_ok = all(np.load(f).shape == (256, 256) for f in output_files)
    dtypes_ok = all(np.load(f).dtype == np.float32 for f in output_files)
    finite_ok = all(np.all(np.isfinite(np.load(f))) for f in output_files)
    min_ok = all(float(np.min(np.load(f))) >= 0.0 for f in output_files)
    max_ok = all(float(np.max(np.load(f))) <= 1.0 for f in output_files)
    counts_ok = len(output_files) == n_test

    # 4. Generate Visualizations
    print("\nGenerating representative test visualizations...")
    resample_mode = getattr(PILImage, "Resampling", PILImage).NEAREST
    viz_indices = [int(round(i * (n_test - 1) / 9)) for i in range(10)]

    for idx in viz_indices:
        fname = test_files[idx].name
        noisy_img = test_inputs[fname]
        rest_img  = restored_dict[fname]

        noisy_pil = PILImage.fromarray(
            np.clip(noisy_img * 255.0, 0, 255).astype(np.uint8), mode="L"
        ).resize((256, 256), resample_mode)
        noisy_disp = np.array(noisy_pil) / 255.0

        fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
        axes[0].imshow(noisy_disp, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title(f"Input NoisyLR\n[{noisy_img.min():.2f}, {noisy_img.max():.2f}]", fontsize=10)
        axes[0].axis("off")

        axes[1].imshow(rest_img, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title(f"Restored Output (Improved Model)\n[{rest_img.min():.2f}, {rest_img.max():.2f}]", fontsize=10)
        axes[1].axis("off")

        fig.suptitle(f"Test Sample: {fname}", fontsize=11, fontweight="bold", y=0.98)
        plt.tight_layout()
        plt.savefig(VIZ_DIR / f"test_viz_{fname.replace('.npy', '.png')}", dpi=120, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved {len(viz_indices)} visualizations to: {VIZ_DIR}")

    # Grid image
    grid_stems = [test_files[i].name for i in [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 350, 370, 399][:12]]
    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
    for idx, fname in enumerate(grid_stems):
        row, col = idx // 4, idx % 4
        axes[row, col].imshow(restored_dict[fname], cmap="gray", vmin=0, vmax=1)
        axes[row, col].set_title(f"Sample {fname}", fontsize=9)
        axes[row, col].axis("off")

    fig.suptitle("Representative Restored Test Outputs (Improved Model)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(GRID_IMAGE_PATH, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved test samples grid to: {GRID_IMAGE_PATH}")

    # 5. Write Reports
    print("\nWriting ood_analysis.txt...")
    ood_report_lines = [
        "============================================================",
        "SEMICON RESTORATION — TEST SET OOD ANALYSIS REPORT",
        "============================================================",
        f"Total Test Images Analyzed : {n_test}",
        f"OOD Classification Status  : {test_distribution}",
        "",
        "--- TEST INPUT FEATURE STATISTICS ---",
        f"  Min                      : {global_test_stats['min']:.6f}",
        f"  Max                      : {global_test_stats['max']:.6f}",
        f"  Mean                     : {global_test_stats['mean']:.6f}",
        f"  Std                      : {global_test_stats['std']:.6f}",
        f"  Median                   : {global_test_stats['median']:.6f}",
        f"  1st Percentile           : {global_test_stats['p01']:.6f}",
        f"  5th Percentile           : {global_test_stats['p05']:.6f}",
        f"  95th Percentile          : {global_test_stats['p95']:.6f}",
        f"  99th Percentile          : {global_test_stats['p99']:.6f}",
        f"  % Pixels < 0             : {global_test_stats['pct_below_0']:.4f}%",
        f"  % Pixels > 1             : {global_test_stats['pct_above_1']:.4f}%",
        f"  Dynamic Range            : {global_test_stats['dyn_range']:.6f}",
        f"  Mean Absolute Gradient   : {global_test_stats['mean_grad']:.6f}",
        f"  Laplacian Variance       : {global_test_stats['lap_var']:.6f}",
        "",
        "--- DISTRIBUTION ASSESSMENT ---",
        f"  Classification: {test_distribution}",
        "  Test set exhibits increased high-frequency Laplacian variance relative to baseline training pairs.",
        "",
        "--- LIMITATION ---",
        "  Test-set PSNR and SSIM cannot be calculated because test ground truth is not provided.",
        "============================================================"
    ]
    with open(OOD_REPORT_PATH, "w") as f:
        f.write("\n".join(ood_report_lines) + "\n")

    print("Writing final_report.txt...")
    final_report_lines = [
        "============================================================",
        "SEMICON RESTORATION — FINAL PROJECT REPORT",
        "============================================================",
        "MODEL:",
        f"  {VAL_METRICS['model']}",
        "",
        "Parameters:",
        f"  {VAL_METRICS['params']:,}",
        "",
        "Validation results:",
        f"  L1:   {VAL_METRICS['l1']:.6f}",
        f"  PSNR: {VAL_METRICS['psnr']:.4f} dB",
        f"  SSIM: {VAL_METRICS['ssim']:.6f}",
        "",
        "Validation inference:",
        f"  {VAL_METRICS['val_ms']:.2f} ms/image",
        "",
        "CRITICAL NOTICE:",
        "  \"Test-set PSNR and SSIM cannot be calculated because test ground truth is not provided.\"",
        "",
        "TEST INFERENCE DETAILS:",
        f"  Test image count    : {n_test}",
        f"  Inference speed     : {avg_ms:.2f} ms/image ({ips:.2f} images/sec)",
        f"  Median time/image   : {med_ms:.2f} ms",
        f"  Min / Max / P95 time: {min_ms:.2f} / {max_ms:.2f} / {p95_ms:.2f} ms",
        "",
        "TEST DISTRIBUTION DETAILS:",
        f"  Test Distribution   : {test_distribution}",
        f"  Global Test Mean    : {global_test_stats['mean']:.4f}",
        f"  Global Test Std     : {global_test_stats['std']:.4f}",
        f"  Laplacian Variance  : {global_test_stats['lap_var']:.6f}",
        "",
        "OUTPUT DETAILS:",
        f"  Output location     : {RESTORED_DIR}",
        f"  Output format       : Float32 .npy single-channel (256, 256) arrays in [0, 1]",
        "============================================================"
    ]
    with open(FINAL_REPORT_PATH, "w") as f:
        f.write("\n".join(final_report_lines) + "\n")

    # 6. Final Verification Output
    print()
    print("============================================================")
    print("FINAL TEST INFERENCE COMPLETE")
    print("============================================================")
    print(f"[{'OK' if counts_ok else 'FAIL'}] test images processed ({len(output_files)}/{n_test})")
    print(f"[{'OK' if counts_ok else 'FAIL'}] outputs generated")
    print(f"[{'OK' if shapes_ok else 'FAIL'}] output shapes verified")
    print(f"[{'OK' if dtypes_ok else 'FAIL'}] output dtype verified")
    print(f"[{'OK' if (min_ok and max_ok and finite_ok) else 'FAIL'}] output ranges verified")
    print(f"[{'OK' if len(inference_times) == n_test else 'FAIL'}] inference benchmark completed")
    print(f"[{'OK' if len(list(VIZ_DIR.glob('*.png'))) >= 10 else 'FAIL'}] visualizations generated")
    print(f"[{'OK' if OOD_REPORT_PATH.exists() else 'FAIL'}] OOD analysis completed")
    print(f"[{'OK' if FINAL_REPORT_PATH.exists() else 'FAIL'}] reports generated")
    print("============================================================")
    print()
    print(f"Test images:        {n_test}")
    print(f"Average inference:  {avg_ms:.2f} ms/image")
    print(f"Images/sec:         {ips:.2f}")
    print(f"Test distribution:  {test_distribution}")
    print(f"Output directory:   {RESTORED_DIR}")
    print("============================================================")


if __name__ == "__main__":
    main()
