# Semiconductor Image Restoration & Super-Resolution

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25%2B-ff4b4b.svg)](https://streamlit.io/)

AI-powered deep learning framework for joint noise reduction and 2× spatial super-resolution of degraded semiconductor wafer inspection images ($128\times 128 \to 256\times 256$).

---

## 📌 Problem Statement

Semiconductor manufacturing inspection processes (e.g., Scanning Electron Microscopy [SEM] and optical inspection) frequently yield degraded images. High inspection throughput demands fast scan times, which introduces severe noise and spatial resolution constraints. Restoring low-resolution, noisy inspection inputs into clean, high-resolution representations ($256\times 256$) is vital for reliable critical dimension (CD) metrology, line-edge roughness (LER) characterization, and automated defect detection.

---

## 🌫️ Degradation Characteristics

The inspection images suffer from complex joint degradations:
1. **Speckle Noise**: Heavy multiplicative, signal-dependent noise corrupting fine pattern edges.
2. **2× Spatial Resolution Reduction**: Downscaling from $256\times 256$ ground truth down to $128\times 128$ input resolution.
3. **Combined Degradation**: Simultaneous noise injection and subsampling, causing pixel values to clip or spill out of standard bounds ($< 0$ and $> 1.0$).

---

## 💡 Proposed Solution

We implement a deep residual super-resolution network (`ImprovedRestorationNet`) designed to simultaneously denoise and upscale degraded semiconductor inputs. The architecture incorporates deep residual learning, sub-pixel convolutional upsampling (PixelShuffle), and a global bilinear skip connection to preserve structural spatial topology.

---

## 🏗️ Model Architecture Overview (`ImprovedRestorationNet`)

- **Input Tensor**: $(B, 1, 128, 128)$ float32 single-channel image
- **Head Convolution**: $3 \times 3$ Conv (32 features)
- **Deep Residual Backbone**: 6 Residual Blocks with skip connections
- **Refinement Layer**: $3 \times 3$ Conv (32 features)
- **Upsampling Head**: $3 \times 3$ Conv (4 features) + `nn.PixelShuffle(2)` ($128\times 128 \to 256\times 256$)
- **Global Residual Skip**: Bilinear upsampled input combined with residual features
- **Tail Convolution**: $3 \times 3$ Conv (1 channel output)
- **Parameter Count**: **121,710 parameters**

---

## 📊 Dataset Description

- **Total Paired Samples**: 3,200 paired $128\times 128$ NoisyLR and $256\times 256$ Ground Truth images.
- **Train / Validation Split**: 2,880 training images (90%) / 320 validation images (10%).
- **Test Set**: 400 unlabelled $128\times 128$ NoisyLR images (`000000.npy` to `000399.npy`).

---

## ⚙️ Training Methodology

- **Loss Function**: Mean Absolute Error ($L1$ Loss: $\|Y - \hat{Y}\|_1$)
- **Optimizer**: Adam ($\beta_1=0.9, \beta_2=0.999$, learning rate = $10^{-3}$)
- **Epochs**: 20 epochs with validation checkpointing
- **Selection Criterion**: Best validation $L1$ loss

---

## 📈 Model Comparison

| Model Architecture | Parameters | Val L1 Loss | Val PSNR (dB) | Val SSIM | Inference Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline CNN** | 14,337 | 0.036682 | 26.6224 dB | 0.695202 | 18.48 ms/image |
| **Improved Model (Selected)** | **121,710** | **0.035119** | **26.6380 dB** | **0.721249** | **29.49 ms/image** |
| **Final Candidate Model** | 103,214 | 0.036210 | 26.4105 dB | 0.718900 | 22.10 ms/image |

---

## 🏆 Final Selected Model & Validation Results

The **Improved Model** was selected as the best quality model due to superior structural preservation (SSIM = 0.7212) and lower absolute error ($L1 = 0.0351$).

- **Validation PSNR**: `26.6380 dB`
- **Validation SSIM**: `0.721249`
- **Validation L1 Loss**: `0.035119`
- **Parameter Count**: `121,710`

---

## 🧪 Test Results & Performance

- **Test Images Processed**: 400 images
- **Average Inference Speed**: 17.75 ms/image
- **Throughput**: 51.72 images/sec

---

## 🔍 Out-Of-Distribution (OOD) Analysis

Feature distribution analysis across the 400 test images indicated that the test dataset was **STRONGLY SHIFTED** relative to the training/validation set, exhibiting significantly higher high-frequency Laplacian variance and spatial edge gradient magnitudes.

---

## ⚠️ Important Project Limitation

> **Critical Notice**: Test-set PSNR and SSIM cannot be calculated because test ground truth images are unavailable. Validation metrics serve as the primary reference for model accuracy.

---

## 🖥️ Streamlit Web Interface

Launch the interactive web application to restore degraded inspection images in real-time:

```bash
streamlit run app.py
```

### Application Features:
- Upload `.npy` single-channel $128\times 128$ arrays or choose pre-loaded test samples.
- Live statistical analysis (shape, dtype, min, max, mean, std).
- Real-time AI restoration producing $256\times 256$ outputs bounded in $[0, 1]$.
- Side-by-side comparison with high-resolution output preview.
- One-click export for restored `.npy` files.

---

## 📂 Project Folder Structure

```text
semiconductor-image-restoration/
├── app.py                      # Interactive Streamlit Web UI
├── requirements.txt            # Runtime dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git exclusion configuration
└── src/                        # Core source code
    ├── dataset.py              # PyTorch Dataset loader
    ├── baseline_model.py       # Baseline 4-layer CNN architecture
    ├── improved_model.py       # Improved Residual Super-Resolution Network
    ├── final_model.py          # Final candidate architecture
    ├── train_baseline.py       # Baseline training pipeline
    ├── train_improved.py       # Improved model training pipeline
    ├── train_final.py          # Final model training pipeline
    ├── evaluate_baseline.py    # Baseline evaluation script
    ├── evaluate_improved.py    # Improved model evaluation script
    ├── evaluate_final.py       # Final model evaluation script
    ├── compare_models.py       # Comparative evaluation script
    ├── analyze_degradation.py  # Degradation statistical analyzer
    ├── analyze_hard_cases.py   # Hard-case feature analyzer
    └── final_test.py           # Final test inference & OOD analysis
```

---

## 🚀 Future Improvements

1. **Perceptual Feature Losses**: Incorporate VGG-based or DINO perceptual loss to sharpen micro-pattern line boundaries.
2. **Physics-Based Noise Modeling**: Integrate SEM physics models to synthesize realistic electron beam noise during training.
3. **Multi-Scale Attention**: Add channel & spatial attention mechanisms to improve Line-Edge Roughness (LER) restoration.
