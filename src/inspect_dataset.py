import os
import glob
from pathlib import Path
import numpy as np

def find_data_root():
    # Candidates for project root data folder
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

def analyze_directory(dir_path):
    npy_files = sorted([
        f for f in dir_path.glob("*.npy")
        if not f.name.startswith(".") and not f.name.startswith("__")
    ])
    
    if not npy_files:
        return None

    shapes = set()
    dtypes = set()
    mins, maxs = [], []
    means, stds = [], []

    sample_details = []

    for i, file_path in enumerate(npy_files):
        arr = np.load(file_path)
        shapes.add(arr.shape)
        dtypes.add(str(arr.dtype))
        
        arr_min = float(np.min(arr))
        arr_max = float(np.max(arr))
        arr_mean = float(np.mean(arr))
        arr_std = float(np.std(arr))

        mins.append(arr_min)
        maxs.append(arr_max)
        means.append(arr_mean)
        stds.append(arr_std)

        # Store first 3 as representative samples
        if i < 3:
            sample_details.append({
                "filename": file_path.name,
                "shape": arr.shape,
                "dtype": str(arr.dtype),
                "min": arr_min,
                "max": arr_max,
                "mean": arr_mean,
                "std": arr_std
            })

    global_min = min(mins)
    global_max = max(maxs)
    avg_mean = float(np.mean(means))
    avg_std = float(np.mean(stds))

    return {
        "dir_path": dir_path,
        "file_count": len(npy_files),
        "files_dict": {f.name: f for f in npy_files},
        "filenames": set(f.name for f in npy_files),
        "shapes": list(shapes),
        "dtypes": list(dtypes),
        "min": global_min,
        "max": global_max,
        "avg_mean": avg_mean,
        "avg_std": avg_std,
        "sample_details": sample_details
    }

def inspect_dataset():
    data_root = find_data_root()
    print("=" * 65)
    print("      SEMICONDUCTOR IMAGE RESTORATION - DATASET INSPECTION")
    print("=" * 65)
    print(f"Data Root: {data_root}\n")

    train_root = data_root / "train"
    test_root = data_root / "test"

    # Find all subdirectories with .npy files under train and test
    def get_npy_dirs(base_path):
        npy_dirs = []
        for root, dirs, files in os.walk(base_path):
            if any(f.endswith(".npy") and not f.startswith(".") for f in files):
                npy_dirs.append(Path(root))
        return npy_dirs

    train_dirs = get_npy_dirs(train_root)
    test_dirs = get_npy_dirs(test_root)

    print("Found directories containing .npy files:")
    print("Training directories:")
    for d in train_dirs:
        print(f" - {d}")
    print("Test directories:")
    for d in test_dirs:
        print(f" - {d}")
    print("-" * 65)

    # Analyze train directories
    gt_info = None
    degraded_info = None

    for d in train_dirs:
        info = analyze_directory(d)
        dir_name_lower = d.name.lower()
        if "gt" in dir_name_lower or "groundtruth" in dir_name_lower:
            gt_info = info
        else:
            degraded_info = info

    # Analyze test directories
    test_info = None
    if test_dirs:
        test_info = analyze_directory(test_dirs[0])

    # Print Detailed Representative Samples
    for label, info in [("Ground Truth (GT)", gt_info), ("Degraded / Noisy LR", degraded_info), ("Test Noisy LR", test_info)]:
        if info is None:
            continue
        print(f"\n--- Representative Samples for {label} ({info['dir_path'].name}) ---")
        for sample in info["sample_details"]:
            print(f"  Filename: {sample['filename']}")
            print(f"    Shape : {sample['shape']} | Dtype: {sample['dtype']}")
            print(f"    Min   : {sample['min']:.4f} | Max  : {sample['max']:.4f} | Mean: {sample['mean']:.4f} | Std: {sample['std']:.4f}")

    # Check Pairing & Resolution Relationship
    pairing_matched = 0
    missing_gt = 0
    missing_degraded = 0
    resolution_rel = "Unknown"

    if gt_info and degraded_info:
        gt_files = gt_info["filenames"]
        deg_files = degraded_info["filenames"]

        common_files = sorted(list(gt_files.intersection(deg_files)))
        pairing_matched = len(common_files)
        missing_gt = len(deg_files - gt_files)
        missing_degraded = len(gt_files - deg_files)

        if common_files:
            sample_file = common_files[0]
            gt_arr = np.load(gt_info["files_dict"][sample_file])
            deg_arr = np.load(degraded_info["files_dict"][sample_file])

            gt_shape = gt_arr.shape
            deg_shape = deg_arr.shape

            # Check for 2x height and width relationship
            if len(gt_shape) == 2 and len(deg_shape) == 2:
                h_gt, w_gt = gt_shape
                h_deg, w_deg = deg_shape
                if h_gt == 2 * h_deg and w_gt == 2 * w_deg:
                    resolution_rel = f"Exact 2x Super-Resolution (Degraded: {deg_shape} -> GT: {gt_shape})"
                else:
                    resolution_rel = f"Degraded: {deg_shape} vs GT: {gt_shape}"
            elif len(gt_shape) == 3 and len(deg_shape) == 3:
                # Assuming (C, H, W) or (H, W, C)
                if gt_shape[0] == deg_shape[0] and gt_shape[1] == 2 * deg_shape[1] and gt_shape[2] == 2 * deg_shape[2]:
                    resolution_rel = f"Exact 2x Super-Resolution (Degraded: {deg_shape} -> GT: {gt_shape})"
                else:
                    resolution_rel = f"Degraded: {deg_shape} vs GT: {gt_shape}"

    # Print Final Standard Report
    print("\n" + "=" * 65)
    print("TRAINING DATA")
    print("=============")
    if gt_info:
        print("GT:")
        print(f"  Path: {gt_info['dir_path']}")
        print(f"  Number of files: {gt_info['file_count']}")
        print(f"  Shapes: {gt_info['shapes']}")
        print(f"  Dtypes: {gt_info['dtypes']}")
        print(f"  Value range: min {gt_info['min']:.4f} to max {gt_info['max']:.4f} (mean: {gt_info['avg_mean']:.4f}, std: {gt_info['avg_std']:.4f})")
    else:
        print("GT: Not Found")

    print()
    if degraded_info:
        print("Degraded:")
        print(f"  Path: {degraded_info['dir_path']}")
        print(f"  Number of files: {degraded_info['file_count']}")
        print(f"  Shapes: {degraded_info['shapes']}")
        print(f"  Dtypes: {degraded_info['dtypes']}")
        print(f"  Value range: min {degraded_info['min']:.4f} to max {degraded_info['max']:.4f} (mean: {degraded_info['avg_mean']:.4f}, std: {degraded_info['avg_std']:.4f})")
    else:
        print("Degraded: Not Found")

    print("\nPAIRING")
    print("=======")
    print(f"Matched pairs: {pairing_matched}")
    print(f"Missing GT: {missing_gt}")
    print(f"Missing degraded: {missing_degraded}")
    print(f"Resolution relationship: {resolution_rel}")

    print("\nTEST DATA")
    print("=========")
    if test_info:
        print(f"Path: {test_info['dir_path']}")
        print(f"Number of files: {test_info['file_count']}")
        print(f"Shapes: {test_info['shapes']}")
        print(f"Dtypes: {test_info['dtypes']}")
        print(f"Value range: min {test_info['min']:.4f} to max {test_info['max']:.4f} (mean: {test_info['avg_mean']:.4f}, std: {test_info['avg_std']:.4f})")
    else:
        print("Test Data: Not Found")
    print("=" * 65)

if __name__ == "__main__":
    inspect_dataset()
