import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class KLAImageDataset(Dataset):
    """
    PyTorch Dataset for KLA Semiconductor Image Restoration.
    
    Pairs degraded low-resolution images (NoisyLR) with ground truth high-resolution images (GT).
    - NoisyLR shape : (1, 128, 128), float32 (values preserve raw range, e.g., -0.28 to 2.16)
    - GT shape      : (1, 256, 256), float32 (values range from 0.0 to 1.0)
    """

    def __init__(self, noisy_dir=None, gt_dir=None):
        """
        Initialize dataset by locating directories and verifying paired image files.
        """
        super().__init__()

        # Resolve directory paths if not provided
        if noisy_dir is None or gt_dir is None:
            data_root = self._find_data_root()
            noisy_dir = noisy_dir or (data_root / "train" / "train" / "NoisyLR")
            gt_dir = gt_dir or (data_root / "train" / "train" / "GT")

        self.noisy_dir = Path(noisy_dir).resolve()
        self.gt_dir = Path(gt_dir).resolve()

        if not self.noisy_dir.exists():
            raise FileNotFoundError(f"NoisyLR directory not found at: {self.noisy_dir}")
        if not self.gt_dir.exists():
            raise FileNotFoundError(f"GT directory not found at: {self.gt_dir}")

        # Scan .npy files in both directories ignoring hidden files
        noisy_files = {f.name: f for f in self.noisy_dir.glob("*.npy") if not f.name.startswith(".")}
        gt_files = {f.name: f for f in self.gt_dir.glob("*.npy") if not f.name.startswith(".")}

        # Match files by filename (stem)
        common_filenames = sorted(list(noisy_files.keys() & gt_files.keys()))

        if len(common_filenames) == 0:
            raise ValueError(f"No matching .npy pairs found between {self.noisy_dir} and {self.gt_dir}")

        missing_in_gt = set(noisy_files.keys()) - set(gt_files.keys())
        missing_in_noisy = set(gt_files.keys()) - set(noisy_files.keys())

        if missing_in_gt:
            print(f"Warning: {len(missing_in_gt)} files in NoisyLR do not have matching GT files.")
        if missing_in_noisy:
            print(f"Warning: {len(missing_in_noisy)} files in GT do not have matching NoisyLR files.")

        self.file_pairs = [(noisy_files[fname], gt_files[fname]) for fname in common_filenames]
        print(f"Successfully loaded KLAImageDataset with {len(self.file_pairs)} paired samples.")

    def _find_data_root(self):
        """Helper method to locate the 'data/' folder robustly."""
        candidates = [
            Path("data"),
            Path("../data"),
            Path("semiconductor-image-restoration/data"),
            Path(__file__).resolve().parent.parent / "data"
        ]
        for c in candidates:
            if c.exists() and c.is_dir():
                return c.resolve()
        raise FileNotFoundError("Could not locate 'data/' directory.")

    def __len__(self):
        return len(self.file_pairs)

    def __getitem__(self, idx):
        noisy_path, gt_path = self.file_pairs[idx]

        try:
            # 1. Load .npy files using NumPy
            noisy_arr = np.load(noisy_path)
            gt_arr = np.load(gt_path)
        except Exception as e:
            raise RuntimeError(f"Error loading corrupted file pair [{noisy_path.name}]: {e}")

        # 2. Check for unexpected data types & convert to float32 if needed
        if noisy_arr.dtype != np.float32:
            noisy_arr = noisy_arr.astype(np.float32)
        if gt_arr.dtype != np.float32:
            gt_arr = gt_arr.astype(np.float32)

        # 3. Verify image array dimensions & add channel dimension -> [1, H, W]
        if noisy_arr.ndim == 2:
            noisy_tensor = torch.from_numpy(noisy_arr).unsqueeze(0)
        elif noisy_arr.ndim == 3 and noisy_arr.shape[0] == 1:
            noisy_tensor = torch.from_numpy(noisy_arr)
        else:
            raise ValueError(f"Unexpected shape for noisy image {noisy_path.name}: {noisy_arr.shape}")

        if gt_arr.ndim == 2:
            gt_tensor = torch.from_numpy(gt_arr).unsqueeze(0)
        elif gt_arr.ndim == 3 and gt_arr.shape[0] == 1:
            gt_tensor = torch.from_numpy(gt_arr)
        else:
            raise ValueError(f"Unexpected shape for GT image {gt_path.name}: {gt_arr.shape}")

        # Note: Original float32 values are preserved (no clipping, no normalization)
        return noisy_tensor, gt_tensor
