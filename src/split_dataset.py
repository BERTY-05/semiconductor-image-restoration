from pathlib import Path
import random

BASE_DIR = Path(__file__).resolve().parent.parent

NOISY_DIR = BASE_DIR / "data" / "train" / "train" / "NoisyLR"
GT_DIR = BASE_DIR / "data" / "train" / "train" / "GT"

TRAIN_SPLIT = BASE_DIR / "data" / "train_split.txt"
VAL_SPLIT = BASE_DIR / "data" / "val_split.txt"

SEED = 42

# Find all paired filenames
noisy_files = {f.stem for f in NOISY_DIR.glob("*.npy")}
gt_files = {f.stem for f in GT_DIR.glob("*.npy")}

# Check that every image has a matching pair
missing_noisy = gt_files - noisy_files
missing_gt = noisy_files - gt_files

if missing_noisy or missing_gt:
    raise RuntimeError(
        f"Missing pairs detected.\n"
        f"Missing NoisyLR: {sorted(missing_noisy)[:10]}\n"
        f"Missing GT: {sorted(missing_gt)[:10]}"
    )

all_names = sorted(noisy_files & gt_files)

print("=" * 60)
print("KLA DATASET SPLIT")
print("=" * 60)

print(f"Total paired samples: {len(all_names)}")

# Reproducible shuffle
random.seed(SEED)
random.shuffle(all_names)

# 90% training, 10% validation
train_count = int(len(all_names) * 0.90)

train_names = all_names[:train_count]
val_names = all_names[train_count:]

# Check for overlap
overlap = set(train_names) & set(val_names)

if overlap:
    raise RuntimeError("Train/validation overlap detected!")

# Save training filenames
with open(TRAIN_SPLIT, "w") as f:
    for name in train_names:
        f.write(name + "\n")

# Save validation filenames
with open(VAL_SPLIT, "w") as f:
    for name in val_names:
        f.write(name + "\n")

print(f"Training pairs   : {len(train_names)}")
print(f"Validation pairs : {len(val_names)}")
print(f"Overlap          : {len(overlap)}")
print(f"Missing NoisyLR  : {len(missing_noisy)}")
print(f"Missing GT       : {len(missing_gt)}")
print(f"Random seed      : {SEED}")

print()
print("Created:")
print(f"  {TRAIN_SPLIT}")
print(f"  {VAL_SPLIT}")

print("=" * 60)
print("DATASET SPLIT SUCCESSFUL!")
print("=" * 60)