import torch
from dataset import KLAImageDataset

def test_dataset():
    print("=" * 60)
    print("      KLA DATASET RESTORATION - DATASET TEST")
    print("=" * 60)

    # 1. Instantiate Dataset
    dataset = KLAImageDataset()

    # 2. Print Dataset Length
    dataset_length = len(dataset)
    print(f"\nDataset Length: {dataset_length} paired samples")

    # 3. Load First Sample (index 0)
    degraded_0, gt_0 = dataset[0]

    print("\n--- First Sample (Index 0) Details ---")
    print(f"Input Shape  : {degraded_0.shape}")
    print(f"Target Shape : {gt_0.shape}")
    print(f"Input Dtype  : {degraded_0.dtype}")
    print(f"Target Dtype : {gt_0.dtype}")
    print(f"Input Min/Max: {degraded_0.min().item():.4f} / {degraded_0.max().item():.4f}")
    print(f"Target Min/Max: {gt_0.min().item():.4f} / {gt_0.max().item():.4f}")
    print(f"Input Mean/Std: {degraded_0.mean().item():.4f} / {degraded_0.std().item():.4f}")
    print(f"Target Mean/Std: {gt_0.mean().item():.4f} / {gt_0.std().item():.4f}")

    # 4. Verify Additional Samples Across the Dataset
    sample_indices = [1, 100, 500, 1000, 3199]
    print(f"\n--- Verifying Additional Sample Indices {sample_indices} ---")
    
    all_passed = True
    for idx in sample_indices:
        if idx < dataset_length:
            deg, gt = dataset[idx]
            deg_ok = (deg.shape == torch.Size([1, 128, 128]))
            gt_ok = (gt.shape == torch.Size([1, 256, 256]))
            status = "PASS" if (deg_ok and gt_ok) else "FAIL"
            if not (deg_ok and gt_ok):
                all_passed = False
            print(f"Sample Index {idx:4d} | Input: {list(deg.shape)} | Target: {list(gt.shape)} | Status: {status}")

    print("\n" + "=" * 60)
    if all_passed:
        print("ALL DATASET VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    else:
        print("SOME DATASET CHECKS FAILED!")
    print("=" * 60)

if __name__ == "__main__":
    test_dataset()
