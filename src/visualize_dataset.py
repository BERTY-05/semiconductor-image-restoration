import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

from dataset import KLAImageDataset

def find_results_dir():
    """Locate or create results directory in project root."""
    candidates = [
        Path("results"),
        Path("../results"),
        Path("semiconductor-image-restoration/results"),
        Path(__file__).resolve().parent.parent / "results"
    ]
    for c in candidates:
        if c.parent.exists():
            c.mkdir(parents=True, exist_ok=True)
            return c.resolve()
    # Default fallback
    r = Path("results")
    r.mkdir(parents=True, exist_ok=True)
    return r.resolve()

def visualize_dataset():
    print("=" * 65)
    print("      KLA SEMICONDUCTOR DATASET - VISUALIZATION & STATS")
    print("=" * 65)

    # 1. Instantiate dataset
    dataset = KLAImageDataset()
    total_samples = len(dataset)

    # 2. Select 6 representative sample indices spread across the dataset
    indices = [0, 100, 500, 1000, 2000, min(3199, total_samples - 1)]

    # 3. Create matplotlib figure (6 rows x 2 columns)
    fig, axes = plt.subplots(6, 2, figsize=(10, 24))
    fig.suptitle(
        "KLA Semiconductor Dataset - 6 Representative Sample Pairs\n"
        "(Left: NoisyLR [128x128] | Right: Ground Truth [256x256])",
        fontsize=14, fontweight='bold', y=0.995
    )

    print("\nSample Pair Statistics:")
    print("-" * 65)

    for row_idx, sample_idx in enumerate(indices):
        # Retrieve tensors from dataset
        noisy_tensor, gt_tensor = dataset[sample_idx]

        # Extract filename
        noisy_path, _ = dataset.file_pairs[sample_idx]
        filename = noisy_path.name

        # Convert tensors to 2D NumPy arrays for plotting and stats calculation
        noisy_img = noisy_tensor.squeeze(0).numpy()
        gt_img = gt_tensor.squeeze(0).numpy()

        # Compute statistics
        n_min, n_max, n_mean, n_std = noisy_img.min(), noisy_img.max(), noisy_img.mean(), noisy_img.std()
        g_min, g_max, g_mean, g_std = gt_img.min(), gt_img.max(), gt_img.mean(), gt_img.std()

        # Print statistics to console
        print(f"Sample [{sample_idx:4d}] - Filename: {filename}")
        print(f"  NoisyLR Shape: {noisy_img.shape} | Min: {n_min:7.4f} | Max: {n_max:7.4f} | Mean: {n_mean:7.4f} | Std: {n_std:7.4f}")
        print(f"  GT      Shape: {gt_img.shape} | Min: {g_min:7.4f} | Max: {g_max:7.4f} | Mean: {g_mean:7.4f} | Std: {g_std:7.4f}")
        print("-" * 65)

        # Plot NoisyLR (Left column)
        ax_left = axes[row_idx, 0]
        # vmin/vmax set to 0 and 1 for display contrast without altering dataset values
        ax_left.imshow(noisy_img, cmap='gray', vmin=0.0, vmax=1.0)
        ax_left.set_title(
            f"Sample #{sample_idx} ({filename})\nNoisyLR Input [128x128]\nRange: [{n_min:.2f}, {n_max:.2f}]",
            fontsize=10
        )
        ax_left.axis('off')

        # Plot Ground Truth (Right column)
        ax_right = axes[row_idx, 1]
        ax_right.imshow(gt_img, cmap='gray', vmin=0.0, vmax=1.0)
        ax_right.set_title(
            f"Sample #{sample_idx} ({filename})\nGround Truth [256x256]\nRange: [{g_min:.2f}, {g_max:.2f}]",
            fontsize=10
        )
        ax_right.axis('off')

    plt.tight_layout(rect=[0, 0, 1, 0.99])

    # 4. Save visualization to results/dataset_visualization.png
    results_dir = find_results_dir()
    save_path = results_dir / "dataset_visualization.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nVisualization figure successfully saved to:")
    print(f"  {save_path}")
    print("=" * 65)

if __name__ == "__main__":
    visualize_dataset()
