import numpy as np
import torch

print("NumPy: OK")
print(f"NumPy version: {np.__version__}")
print("PyTorch: OK")
print(f"PyTorch version: {torch.__version__}")

cuda_available = torch.cuda.is_available()
print(f"CUDA available: {cuda_available}")

device = "cuda" if cuda_available else "cpu"
print(f"Device: {device}")
