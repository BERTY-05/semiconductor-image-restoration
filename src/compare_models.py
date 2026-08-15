"""
compare_models.py
-----------------
Performs a comprehensive comparative analysis of three restoration models:
  1. Baseline (BaselineRestorationCNN)
  2. Improved (ImprovedRestorationNet)
  3. Final    (FinalRestorationNet)

Evaluated on EXACTLY the same 320 validation samples.

Outputs:
  results/model_comparison/all_models_metrics.csv
  results/model_comparison/hard_cases.csv
  results/model_comparison/improved_vs_baseline.csv
  results/model_comparison/final_vs_improved.csv
  results/model_comparison/comparison_report.txt
  results/model_comparison/hard_cases/hard_case_*.png (10+ visualizations)

Usage (from project root):
    python src/compare_models.py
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
from baseline_model import BaselineRestorationCNN # noqa: E402
from improved_model import ImprovedRestorationNet # noqa: E402
from final_model import FinalRestorationNet       # noqa: E402
from torch.utils.data import Dataset, DataLoader    # noqa: E402

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
NOISY_DIR       = PROJECT_ROOT / "data" / "train" / "train" / "NoisyLR"
GT_DIR          = PROJECT_ROOT / "data" / "train" / "train" / "GT"
VAL_SPLIT       = PROJECT_ROOT / "data" / "val_split.txt"

CKPT_BASELINE   = PROJECT_ROOT / "checkpoints" / "baseline_best.pth"
CKPT_IMPROVED   = PROJECT_ROOT / "checkpoints" / "improved_best.pth"
CKPT_FINAL      = PROJECT_ROOT / "checkpoints" / "final_best.pth"

OUT_DIR         = PROJECT_ROOT / "results" / "model_comparison"
HARD_CASES_DIR  = OUT_DIR / "hard_cases"

NUM_HARD_VIZ     = 10
NUM_HARD_CASES   = 20
NUM_WIN_SAMPLES  = 10

# ---------------------------------------------------------------------------
# Dependencies check
# ---------------------------------------------------------------------------
try:
    from skimage.metrics import structural_similarity as ssim_fn
except ImportError:
    print("[ERROR] scikit-image required. Run: pip install scikit-image")
    sys.exit(1)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("[ERROR] matplotlib required. Run: pip install matplotlib")
    sys.exit(1)

try:
    from PIL import Image as PILImage
except ImportError:
    print("[ERROR] Pillow required. Run: pip install pillow")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_psnr(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    mse = np.mean((pred - target) ** 2)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def compute_ssim(pred: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    return float(ssim_fn(target, pred, data_range=data_range))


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


def save_hard_case_visualization(noisy_np, gt_np, b_np, i_np, f_np, filename,
                                b_psnr, b_ssim, i_psnr, i_ssim, f_psnr, f_ssim, out_path):
    resample_mode = getattr(PILImage, "Resampling", PILImage).NEAREST
    noisy_pil = PILImage.fromarray(
        np.clip(noisy_np * 255.0, 0, 255).astype(np.uint8), mode="L"
    ).resize((256, 256), resample_mode)
    noisy_disp = np.array(noisy_pil) / 255.0

    gt_disp = np.clip(gt_np, 0.0, 1.0)
    b_disp  = np.clip(b_np,  0.0, 1.0)
    i_disp  = np.clip(i_np,  0.0, 1.0)
    f_disp  = np.clip(f_np,  0.0, 1.0)

    fig, axes = plt.subplots(1, 5, figsize=(19, 4))
    panels = [noisy_disp, gt_disp, b_disp, i_disp, f_disp]
    titles = [
        "NoisyLR Input\n(upscaled for display)",
        "Ground Truth",
        f"Baseline\nPSNR: {b_psnr:.2f}  SSIM: {b_ssim:.4f}",
        f"Improved\nPSNR: {i_psnr:.2f}  SSIM: {i_ssim:.4f}",
        f"Final\nPSNR: {f_psnr:.2f}  SSIM: {f_ssim:.4f}",
    ]
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle(f"Hard Case: {filename}", fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HARD_CASES_DIR.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("============================================================")
    print("STEP 18 — THREE-MODEL COMPARATIVE ANALYSIS")
    print("============================================================")
    print(f"Device: {device}")

    # Load 3 checkpoints & initialize models
    print("\nLoading checkpoints...")
    for path, name in [(CKPT_BASELINE, "Baseline"), (CKPT_IMPROVED, "Improved"), (CKPT_FINAL, "Final")]:
        if not path.exists():
            print(f"[ERROR] Missing checkpoint for {name}: {path}")
            sys.exit(1)

    model_base = BaselineRestorationCNN().to(device)
    model_base.load_state_dict(torch.load(CKPT_BASELINE, map_location=device)["model_state_dict"])
    model_base.eval()

    model_imp = ImprovedRestorationNet(n_features=32, n_res_blocks=6).to(device)
    model_imp.load_state_dict(torch.load(CKPT_IMPROVED, map_location=device)["model_state_dict"])
    model_imp.eval()

    model_final = FinalRestorationNet(n_features=32, n_res_blocks=5).to(device)
    model_final.load_state_dict(torch.load(CKPT_FINAL, map_location=device)["model_state_dict"])
    model_final.eval()

    print("All 3 models loaded successfully.")

    # Load validation set
    val_dataset = SplitDataset(NOISY_DIR, GT_DIR, VAL_SPLIT)
    val_loader  = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
    n_val = len(val_dataset)
    print(f"Validation dataset loaded: {n_val} images.")

    criterion = nn.L1Loss(reduction="mean")

    all_metrics = []

    print("\nEvaluating all 3 models on 320 validation samples...")
    with torch.no_grad():
        for sample_idx, (noisy, gt) in enumerate(val_loader):
            filename = val_dataset.filenames[sample_idx]
            noisy = noisy.to(device)
            gt    = gt.to(device)

            gt_np    = gt[0, 0].cpu().numpy()
            noisy_np = noisy[0, 0].cpu().numpy()
            gt_clamp = np.clip(gt_np, 0.0, 1.0)

            # 1. Baseline
            t0 = time.perf_counter()
            out_b = model_base(noisy)
            t1 = time.perf_counter()
            time_b = (t1 - t0) * 1000.0
            l1_b = criterion(out_b, gt).item()
            pred_b_np = np.clip(out_b[0, 0].cpu().numpy(), 0.0, 1.0)
            psnr_b = compute_psnr(pred_b_np, gt_clamp)
            ssim_b = compute_ssim(pred_b_np, gt_clamp)

            # 2. Improved
            t0 = time.perf_counter()
            out_i = model_imp(noisy)
            t1 = time.perf_counter()
            time_i = (t1 - t0) * 1000.0
            l1_i = criterion(out_i, gt).item()
            pred_i_np = np.clip(out_i[0, 0].cpu().numpy(), 0.0, 1.0)
            psnr_i = compute_psnr(pred_i_np, gt_clamp)
            ssim_i = compute_ssim(pred_i_np, gt_clamp)

            # 3. Final
            t0 = time.perf_counter()
            out_f = model_final(noisy)
            t1 = time.perf_counter()
            time_f = (t1 - t0) * 1000.0
            l1_f = criterion(out_f, gt).item()
            pred_f_np = np.clip(out_f[0, 0].cpu().numpy(), 0.0, 1.0)
            psnr_f = compute_psnr(pred_f_np, gt_clamp)
            ssim_f = compute_ssim(pred_f_np, gt_clamp)

            record = {
                "filename": filename,
                "baseline_l1": l1_b, "baseline_psnr": psnr_b, "baseline_ssim": ssim_b, "baseline_time_ms": time_b,
                "improved_l1": l1_i, "improved_psnr": psnr_i, "improved_ssim": ssim_i, "improved_time_ms": time_i,
                "final_l1": l1_f,    "final_psnr": psnr_f,    "final_ssim": ssim_f,    "final_time_ms": time_f,
                "noisy_np": noisy_np, "gt_np": gt_np,
                "pred_b_np": pred_b_np, "pred_i_np": pred_i_np, "pred_f_np": pred_f_np
            }
            all_metrics.append(record)

            if (sample_idx + 1) % 80 == 0 or (sample_idx + 1) == n_val:
                print(f"  Processed {sample_idx + 1}/{n_val} images...")

    # Write results/model_comparison/all_models_metrics.csv
    all_metrics_csv_path = OUT_DIR / "all_models_metrics.csv"
    fieldnames_all = [
        "filename",
        "baseline_l1", "baseline_psnr", "baseline_ssim", "baseline_time_ms",
        "improved_l1", "improved_psnr", "improved_ssim", "improved_time_ms",
        "final_l1", "final_psnr", "final_ssim", "final_time_ms"
    ]
    with open(all_metrics_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_all)
        writer.writeheader()
        for r in all_metrics:
            writer.writerow({
                "filename": r["filename"],
                "baseline_l1": f"{r['baseline_l1']:.8f}",
                "baseline_psnr": f"{r['baseline_psnr']:.4f}",
                "baseline_ssim": f"{r['baseline_ssim']:.6f}",
                "baseline_time_ms": f"{r['baseline_time_ms']:.4f}",
                "improved_l1": f"{r['improved_l1']:.8f}",
                "improved_psnr": f"{r['improved_psnr']:.4f}",
                "improved_ssim": f"{r['improved_ssim']:.6f}",
                "improved_time_ms": f"{r['improved_time_ms']:.4f}",
                "final_l1": f"{r['final_l1']:.8f}",
                "final_psnr": f"{r['final_psnr']:.4f}",
                "final_ssim": f"{r['final_ssim']:.6f}",
                "final_time_ms": f"{r['final_time_ms']:.4f}",
            })
    print(f"\nSaved all metrics to: {all_metrics_csv_path}")

    # Win Counts Calculation
    psnr_wins = {"Baseline": 0, "Improved": 0, "Final": 0}
    ssim_wins = {"Baseline": 0, "Improved": 0, "Final": 0}
    l1_wins   = {"Baseline": 0, "Improved": 0, "Final": 0}

    for r in all_metrics:
        # PSNR (highest)
        best_psnr_val = max(r["baseline_psnr"], r["improved_psnr"], r["final_psnr"])
        if r["final_psnr"] == best_psnr_val:
            psnr_wins["Final"] += 1
        elif r["improved_psnr"] == best_psnr_val:
            psnr_wins["Improved"] += 1
        else:
            psnr_wins["Baseline"] += 1

        # SSIM (highest)
        best_ssim_val = max(r["baseline_ssim"], r["improved_ssim"], r["final_ssim"])
        if r["final_ssim"] == best_ssim_val:
            ssim_wins["Final"] += 1
        elif r["improved_ssim"] == best_ssim_val:
            ssim_wins["Improved"] += 1
        else:
            ssim_wins["Baseline"] += 1

        # L1 (lowest)
        best_l1_val = min(r["baseline_l1"], r["improved_l1"], r["final_l1"])
        if r["final_l1"] == best_l1_val:
            l1_wins["Final"] += 1
        elif r["improved_l1"] == best_l1_val:
            l1_wins["Improved"] += 1
        else:
            l1_wins["Baseline"] += 1

    print("\n--- WIN COUNTS (Out of 320 images) ---")
    print(f"PSNR Wins -> Baseline: {psnr_wins['Baseline']} | Improved: {psnr_wins['Improved']} | Final: {psnr_wins['Final']}")
    print(f"SSIM Wins -> Baseline: {ssim_wins['Baseline']} | Improved: {ssim_wins['Improved']} | Final: {ssim_wins['Final']}")
    print(f"L1 Wins   -> Baseline: {l1_wins['Baseline']} | Improved: {l1_wins['Improved']} | Final: {l1_wins['Final']}")

    # Average differences
    imp_vs_base_psnr = np.mean([r["improved_psnr"] - r["baseline_psnr"] for r in all_metrics])
    imp_vs_base_ssim = np.mean([r["improved_ssim"] - r["baseline_ssim"] for r in all_metrics])
    imp_vs_base_l1   = np.mean([r["improved_l1"] - r["baseline_l1"] for r in all_metrics])

    final_vs_imp_psnr = np.mean([r["final_psnr"] - r["improved_psnr"] for r in all_metrics])
    final_vs_imp_ssim = np.mean([r["final_ssim"] - r["improved_ssim"] for r in all_metrics])
    final_vs_imp_l1   = np.mean([r["final_l1"] - r["improved_l1"] for r in all_metrics])

    print("\n--- AVERAGE DIFFERENCES ---")
    print("Improved vs Baseline:")
    print(f"  PSNR diff : {imp_vs_base_psnr:+.4f} dB")
    print(f"  SSIM diff : {imp_vs_base_ssim:+.6f}")
    print(f"  L1 diff   : {imp_vs_base_l1:+.6f}")

    print("Final vs Improved:")
    print(f"  PSNR diff : {final_vs_imp_psnr:+.4f} dB")
    print(f"  SSIM diff : {final_vs_imp_ssim:+.6f}")
    print(f"  L1 diff   : {final_vs_imp_l1:+.6f}")

    # Consistent Failure Cases (Hard Cases)
    for r in all_metrics:
        r["avg_psnr"] = (r["baseline_psnr"] + r["improved_psnr"] + r["final_psnr"]) / 3.0

    all_metrics_sorted_hard = sorted(all_metrics, key=lambda x: x["avg_psnr"])
    hard_cases_20 = all_metrics_sorted_hard[:NUM_HARD_CASES]

    hard_cases_csv_path = OUT_DIR / "hard_cases.csv"
    hard_fields = [
        "filename", "baseline_psnr", "improved_psnr", "final_psnr",
        "baseline_ssim", "improved_ssim", "final_ssim"
    ]
    with open(hard_cases_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=hard_fields)
        writer.writeheader()
        for r in hard_cases_20:
            writer.writerow({
                "filename": r["filename"],
                "baseline_psnr": f"{r['baseline_psnr']:.4f}",
                "improved_psnr": f"{r['improved_psnr']:.4f}",
                "final_psnr": f"{r['final_psnr']:.4f}",
                "baseline_ssim": f"{r['baseline_ssim']:.6f}",
                "improved_ssim": f"{r['improved_ssim']:.6f}",
                "final_ssim": f"{r['final_ssim']:.6f}",
            })
    print(f"Saved hard cases to: {hard_cases_csv_path}")

    # Model-Specific Wins CSVs
    # 1. 10 images where Improved beats Baseline by largest PSNR margin
    sorted_imp_vs_base = sorted(all_metrics, key=lambda x: (x["improved_psnr"] - x["baseline_psnr"]), reverse=True)
    top10_imp_vs_base = sorted_imp_vs_base[:NUM_WIN_SAMPLES]

    imp_vs_base_csv_path = OUT_DIR / "improved_vs_baseline.csv"
    with open(imp_vs_base_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "baseline_psnr", "improved_psnr", "psnr_margin", "baseline_ssim", "improved_ssim", "ssim_margin"])
        writer.writeheader()
        for r in top10_imp_vs_base:
            p_margin = r["improved_psnr"] - r["baseline_psnr"]
            s_margin = r["improved_ssim"] - r["baseline_ssim"]
            writer.writerow({
                "filename": r["filename"],
                "baseline_psnr": f"{r['baseline_psnr']:.4f}",
                "improved_psnr": f"{r['improved_psnr']:.4f}",
                "psnr_margin": f"{p_margin:+.4f}",
                "baseline_ssim": f"{r['baseline_ssim']:.6f}",
                "improved_ssim": f"{r['improved_ssim']:.6f}",
                "ssim_margin": f"{s_margin:+.6f}",
            })
    print(f"Saved improved vs baseline wins to: {imp_vs_base_csv_path}")

    # 2. 10 images where Final beats Improved by largest PSNR margin
    sorted_final_vs_imp = sorted(all_metrics, key=lambda x: (x["final_psnr"] - x["improved_psnr"]), reverse=True)
    top10_final_beats_imp = sorted_final_vs_imp[:NUM_WIN_SAMPLES]

    # 3. 10 images where Improved beats Final by largest PSNR margin
    sorted_imp_beats_final = sorted(all_metrics, key=lambda x: (x["improved_psnr"] - x["final_psnr"]), reverse=True)
    top10_imp_beats_final = sorted_imp_beats_final[:NUM_WIN_SAMPLES]

    final_vs_imp_csv_path = OUT_DIR / "final_vs_improved.csv"
    with open(final_vs_imp_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "filename", "improved_psnr", "final_psnr", "psnr_margin", "improved_ssim", "final_ssim", "ssim_margin"])
        writer.writeheader()
        for r in top10_final_beats_imp:
            p_margin = r["final_psnr"] - r["improved_psnr"]
            s_margin = r["final_ssim"] - r["improved_ssim"]
            writer.writerow({
                "category": "Final_Beats_Improved",
                "filename": r["filename"],
                "improved_psnr": f"{r['improved_psnr']:.4f}",
                "final_psnr": f"{r['final_psnr']:.4f}",
                "psnr_margin": f"{p_margin:+.4f}",
                "improved_ssim": f"{r['improved_ssim']:.6f}",
                "final_ssim": f"{r['final_ssim']:.6f}",
                "ssim_margin": f"{s_margin:+.6f}",
            })
        for r in top10_imp_beats_final:
            p_margin = r["improved_psnr"] - r["final_psnr"]
            s_margin = r["improved_ssim"] - r["final_ssim"]
            writer.writerow({
                "category": "Improved_Beats_Final",
                "filename": r["filename"],
                "improved_psnr": f"{r['improved_psnr']:.4f}",
                "final_psnr": f"{r['final_psnr']:.4f}",
                "psnr_margin": f"{-p_margin:+.4f}",
                "improved_ssim": f"{r['improved_ssim']:.6f}",
                "final_ssim": f"{r['final_ssim']:.6f}",
                "ssim_margin": f"{-s_margin:+.6f}",
            })
    print(f"Saved final vs improved wins to: {final_vs_imp_csv_path}")

    # Visualizations of top 10 hardest cases
    print(f"\nGenerating {NUM_HARD_VIZ} hard case visualizations...")
    viz_count = 0
    for r in hard_cases_20[:NUM_HARD_VIZ]:
        out_img_path = HARD_CASES_DIR / f"hard_case_{r['filename']}.png"
        save_hard_case_visualization(
            noisy_np=r["noisy_np"],
            gt_np=r["gt_np"],
            b_np=r["pred_b_np"],
            i_np=r["pred_i_np"],
            f_np=r["pred_f_np"],
            filename=r["filename"],
            b_psnr=r["baseline_psnr"], b_ssim=r["baseline_ssim"],
            i_psnr=r["improved_psnr"], i_ssim=r["improved_ssim"],
            f_psnr=r["final_psnr"],    f_ssim=r["final_ssim"],
            out_path=out_img_path
        )
        viz_count += 1
        print(f"  Saved: {out_img_path.name}")

    # Calculate overall averages
    avg_b_l1 = float(np.mean([r["baseline_l1"] for r in all_metrics]))
    avg_b_psnr = float(np.mean([r["baseline_psnr"] for r in all_metrics]))
    avg_b_ssim = float(np.mean([r["baseline_ssim"] for r in all_metrics]))
    avg_b_time = float(np.mean([r["baseline_time_ms"] for r in all_metrics]))

    avg_i_l1 = float(np.mean([r["improved_l1"] for r in all_metrics]))
    avg_i_psnr = float(np.mean([r["improved_psnr"] for r in all_metrics]))
    avg_i_ssim = float(np.mean([r["improved_ssim"] for r in all_metrics]))
    avg_i_time = float(np.mean([r["improved_time_ms"] for r in all_metrics]))

    avg_f_l1 = float(np.mean([r["final_l1"] for r in all_metrics]))
    avg_f_psnr = float(np.mean([r["final_psnr"] for r in all_metrics]))
    avg_f_ssim = float(np.mean([r["final_ssim"] for r in all_metrics]))
    avg_f_time = float(np.mean([r["final_time_ms"] for r in all_metrics]))

    # Generate comparison_report.txt
    report_path = OUT_DIR / "comparison_report.txt"
    report_lines = [
        "============================================================",
        "SEMICON RESTORATION — THREE-MODEL COMPARATIVE ANALYSIS",
        "============================================================",
        f"Validation dataset evaluated : {n_val} images",
        "",
        "------------------------------------------------------------",
        "1. OVERALL METRICS SUMMARY",
        "------------------------------------------------------------",
        f"Metric                   BASELINE        IMPROVED         FINAL",
        f"L1                     {avg_b_l1:>10.6f}      {avg_i_l1:>10.6f}    {avg_f_l1:>10.6f}",
        f"PSNR (dB)              {avg_b_psnr:>10.4f}      {avg_i_psnr:>10.4f}    {avg_f_psnr:>10.4f}",
        f"SSIM                   {avg_b_ssim:>10.6f}      {avg_i_ssim:>10.6f}    {avg_f_ssim:>10.6f}",
        f"Inference ms/image     {avg_b_time:>10.2f}      {avg_i_time:>10.2f}    {avg_f_time:>10.2f}",
        "",
        "------------------------------------------------------------",
        "2. WIN COUNTS (Out of 320 validation samples)",
        "------------------------------------------------------------",
        f"PSNR Wins -> Baseline: {psnr_wins['Baseline']:<3} | Improved: {psnr_wins['Improved']:<3} | Final: {psnr_wins['Final']:<3}",
        f"SSIM Wins -> Baseline: {ssim_wins['Baseline']:<3} | Improved: {ssim_wins['Improved']:<3} | Final: {ssim_wins['Final']:<3}",
        f"L1 Wins   -> Baseline: {l1_wins['Baseline']:<3} | Improved: {l1_wins['Improved']:<3} | Final: {l1_wins['Final']:<3}",
        "",
        "------------------------------------------------------------",
        "3. MODEL DIFFERENCES",
        "------------------------------------------------------------",
        "Improved vs Baseline:",
        f"  Avg PSNR diff : {imp_vs_base_psnr:+.4f} dB",
        f"  Avg SSIM diff : {imp_vs_base_ssim:+.6f}",
        f"  Avg L1 diff   : {imp_vs_base_l1:+.6f}",
        "",
        "Final vs Improved:",
        f"  Avg PSNR diff : {final_vs_imp_psnr:+.4f} dB",
        f"  Avg SSIM diff : {final_vs_imp_ssim:+.6f}",
        f"  Avg L1 diff   : {final_vs_imp_l1:+.6f}",
        "",
        "------------------------------------------------------------",
        "4. HARD CASES SUMMARY",
        "------------------------------------------------------------",
        f"Lowest Avg PSNR Sample : {hard_cases_20[0]['filename']} (Avg PSNR: {hard_cases_20[0]['avg_psnr']:.2f} dB)",
        f"20th Hardest Sample    : {hard_cases_20[-1]['filename']} (Avg PSNR: {hard_cases_20[-1]['avg_psnr']:.2f} dB)",
        "",
        "------------------------------------------------------------",
        "5. SPEED COMPARISON",
        "------------------------------------------------------------",
        f"Baseline : {avg_b_time:.2f} ms/image ({1000.0/avg_b_time:.1f} img/s)",
        f"Improved : {avg_i_time:.2f} ms/image ({1000.0/avg_i_time:.1f} img/s)",
        f"Final    : {avg_f_time:.2f} ms/image ({1000.0/avg_f_time:.1f} img/s)",
        "",
        "------------------------------------------------------------",
        "6. IMPORTANT OBSERVATION ON GENERALIZATION",
        "------------------------------------------------------------",
        "NOTE: Validation performance evaluates candidate models on held-out validation pairs.",
        "It does NOT prove test-set generalization.",
        "The test set remains completely untouched.",
        "============================================================"
    ]

    with open(report_path, "w") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"Saved comparison report to: {report_path}")

    # Verification Checks
    print("\n------------------------------------------------------------")
    print("VERIFICATION CHECKS")
    print("------------------------------------------------------------")
    c1 = len(all_metrics) == 320
    with open(all_metrics_csv_path) as f:
        c2_rows = sum(1 for _ in f) - 1
    c2 = c2_rows == 320
    c3 = hard_cases_csv_path.exists()
    c4 = report_path.exists()
    c5 = len(list(HARD_CASES_DIR.glob("hard_case_*.png"))) >= 10

    print(f"[{'OK' if c1 else 'FAIL'}] 320 validation images evaluated by all 3 models ({len(all_metrics)})")
    print(f"[{'OK' if c2 else 'FAIL'}] all_models_metrics.csv contains 320 rows ({c2_rows})")
    print(f"[{'OK' if c3 else 'FAIL'}] hard_cases.csv exists")
    print(f"[{'OK' if c4 else 'FAIL'}] comparison report exists")
    print(f"[{'OK' if c5 else 'FAIL'}] visualizations generated ({len(list(HARD_CASES_DIR.glob('hard_case_*.png')))})")

    print("\n============================================================")
    print("THREE-MODEL COMPARATIVE ANALYSIS COMPLETE")
    print("============================================================")


if __name__ == "__main__":
    main()
