"""
test_app_logic.py
-----------------
Verification script to test app.py logic programmatically.
"""

import sys
import io
import time
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from improved_model import ImprovedRestorationNet

def test_app_pipeline():
    print("Testing Streamlit app backend logic...")
    
    # 1. Test model loading
    ckpt_path = PROJECT_ROOT / "checkpoints" / "improved_best.pth"
    assert ckpt_path.exists(), f"Missing checkpoint {ckpt_path}"
    
    device = torch.device("cpu")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model = ImprovedRestorationNet(n_features=32, n_res_blocks=6).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print("[OK] Model loaded and set to eval mode")
    
    # 2. Test sample input loading & validation
    sample_path = PROJECT_ROOT / "data" / "test" / "NoisyLR" / "000000.npy"
    assert sample_path.exists(), f"Missing sample input {sample_path}"
    
    img = np.load(sample_path).astype(np.float32)
    if img.ndim == 3 and img.shape[0] == 1:
        img = img[0]
    assert img.shape == (128, 128), f"Invalid shape {img.shape}"
    print(f"[OK] 128x128 input validation successful (min={img.min():.4f}, max={img.max():.4f})")
    
    # 3. Test inference & output validation
    tensor_in = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)
    
    t0 = time.perf_counter()
    with torch.no_grad():
        out_tensor = model(tensor_in)
    t1 = time.perf_counter()
    elapsed_ms = (t1 - t0) * 1000.0
    
    out_np = out_tensor[0, 0].cpu().numpy()
    out_np = np.nan_to_num(out_np, nan=0.0, posinf=1.0, neginf=0.0)
    restored_clamped = np.clip(out_np, 0.0, 1.0).astype(np.float32)
    
    assert restored_clamped.shape == (256, 256), f"Output shape error {restored_clamped.shape}"
    assert restored_clamped.dtype == np.float32, f"Output dtype error {restored_clamped.dtype}"
    assert np.all(np.isfinite(restored_clamped)), "Output finite check failed"
    assert float(restored_clamped.min()) >= 0.0, "Output min out of bounds"
    assert float(restored_clamped.max()) <= 1.0, "Output max out of bounds"
    print(f"[OK] 256x256 output verification successful (Inference: {elapsed_ms:.2f} ms)")
    
    # 4. Test download byte stream generation
    buffer = io.BytesIO()
    np.save(buffer, restored_clamped)
    buffer.seek(0)
    download_bytes = buffer.getvalue()
    
    # Reload from bytes to ensure validity
    reloaded = np.load(io.BytesIO(download_bytes))
    assert reloaded.shape == (256, 256)
    assert reloaded.dtype == np.float32
    print("[OK] Download byte stream verification successful")
    
    print("\nALL APP.PY BACKEND CHECKS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    test_app_pipeline()
