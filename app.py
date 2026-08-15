"""
app.py
------
Streamlit Web Application for Semiconductor Image Restoration.

Uses ImprovedRestorationNet loaded from checkpoints/improved_best.pth.
Input shape: (128, 128) float32 single-channel array
Output shape: (256, 256) float32 restored array in [0, 1] range

Usage:
    streamlit run app.py
"""

import sys
import io
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import streamlit as st

# ---------------------------------------------------------------------------
# Resolve project root & imports using Path(__file__)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from improved_model import ImprovedRestorationNet

# Sample directory for deployment
SAMPLE_DIR = PROJECT_ROOT / "app" / "sample_data"

# ---------------------------------------------------------------------------
# Streamlit Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Semiconductor Image Restoration",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling for premium look
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.8rem;
    }
    .stButton>button {
        border-radius: 6px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model Caching
# ---------------------------------------------------------------------------
@st.cache_resource
def load_cached_model():
    """Loads and caches the ImprovedRestorationNet model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = PROJECT_ROOT / "checkpoints" / "improved_best.pth"

    if not ckpt_path.exists():
        st.error(f"Checkpoint file not found at: `{ckpt_path}`")
        return None, device

    try:
        checkpoint = torch.load(ckpt_path, map_location=device)
        model = ImprovedRestorationNet(n_features=32, n_res_blocks=6).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model, device
    except Exception as e:
        st.error(f"Error loading model checkpoint: {e}")
        return None, device


# Load model
model, device = load_cached_model()

# ---------------------------------------------------------------------------
# Sidebar — About the Model
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🔬 About the Model")
    
    st.markdown("""
    **Model Architecture:**  
    `Improved CNN Super-Resolution + Restoration`

    **Parameters:** `121,710`

    ---
    #### 📊 Validation Benchmark
    - **PSNR:** `26.6380 dB`
    - **SSIM:** `0.721249`
    - **L1 Loss:** `0.035119`
    - **Validation Inference:** `29.49 ms/image`

    ---
    #### 🚀 Test Benchmark
    - **Test Images Processed:** `400`
    - **Test Inference:** `17.75 ms/image`

    ---
    > ⚠️ **Important Note:**  
    > *Test-set PSNR and SSIM are not reported because test ground truth is unavailable.*
    """)

# ---------------------------------------------------------------------------
# Main UI Header
# ---------------------------------------------------------------------------
st.markdown('<div class="main-header">AI-Based Semiconductor Image Restoration</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-powered restoration of degraded semiconductor inspection images (128×128 → 256×256 Super-Resolution & Denoising)</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 1: Upload or Select Sample
# ---------------------------------------------------------------------------
st.markdown("### 1. Select or Upload Degraded Image (.npy)")

input_method = st.radio(
    "Choose Input Method:",
    options=["Select Sample Test Image", "Upload .npy File"],
    horizontal=True
)

input_array = None
filename_label = "sample.npy"

if input_method == "Upload .npy File":
    uploaded_file = st.file_uploader(
        "Upload a single-channel 128×128 NumPy array (.npy)",
        type=["npy"],
        help="Expected format: .npy file containing a 128x128 float32 array"
    )

    if uploaded_file is not None:
        filename_label = uploaded_file.name
        if not uploaded_file.name.endswith(".npy"):
            st.error("Invalid file format. Please upload a .npy file.")
            st.stop()
        try:
            input_array = np.load(uploaded_file)
        except Exception as e:
            st.error(f"Failed to load .npy file: {e}")
            st.stop()

else:  # Pre-loaded Sample from app/sample_data/
    sample_files = sorted(list(SAMPLE_DIR.glob("*.npy"))) if SAMPLE_DIR.exists() else []

    if sample_files:
        sample_options = [f.name for f in sample_files]
        selected_sample_name = st.selectbox("Choose a pre-loaded sample image:", sample_options)
        filename_label = selected_sample_name
        sample_path = SAMPLE_DIR / selected_sample_name
        try:
            input_array = np.load(sample_path)
        except Exception as e:
            st.error(f"Error loading sample file: {e}")
            st.stop()
    else:
        st.warning("Pre-loaded sample directory not found. Please upload a file manually.")

# ---------------------------------------------------------------------------
# Section 2: Input Validation & Preview
# ---------------------------------------------------------------------------
if input_array is not None:
    # Ensure float32
    if input_array.dtype != np.float32:
        input_array = input_array.astype(np.float32)

    # Handle shape adjustments if needed (e.g. (1, 128, 128) -> (128, 128))
    if input_array.ndim == 3 and input_array.shape[0] == 1:
        input_array = input_array[0]

    # Validate shape
    if input_array.shape != (128, 128):
        st.error("Expected a 128×128 degraded semiconductor image.")
        st.stop()

    st.markdown("---")
    st.markdown("### 2. Input Preview & Statistics")

    col_stats, col_preview = st.columns([1, 1])

    with col_stats:
        st.markdown("#### 📐 Input Statistics")
        c1, c2 = st.columns(2)
        c1.metric("Input Shape", f"{input_array.shape[0]} × {input_array.shape[1]}")
        c2.metric("Data Type", str(input_array.dtype))

        c3, c4 = st.columns(2)
        c3.metric("Minimum", f"{float(input_array.min()):.4f}")
        c4.metric("Maximum", f"{float(input_array.max()):.4f}")

        c5, c6 = st.columns(2)
        c5.metric("Mean", f"{float(input_array.mean()):.4f}")
        c6.metric("Std Dev", f"{float(input_array.std()):.4f}")

    with col_preview:
        st.markdown("#### 🖼️ Input Preview (Grayscale)")
        # Normalize input strictly for visualization display only
        in_min, in_max = input_array.min(), input_array.max()
        disp_input = (input_array - in_min) / (in_max - in_min + 1e-8) if in_max > in_min else input_array
        disp_input = np.clip(disp_input, 0.0, 1.0)
        
        st.image(
            disp_input,
            caption=f"Degraded Input ({filename_label}) — Display Normalized",
            use_container_width=True,
            clamp=True
        )

    # ---------------------------------------------------------------------------
    # Section 3: Restoration Action
    # ---------------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 3. RESTORE IMAGE")

    if model is None:
        st.error("Model is not loaded. Cannot run inference.")
        st.stop()

    if st.button("✨ RESTORE IMAGE", type="primary", use_container_width=True):
        tensor_in = torch.from_numpy(input_array).unsqueeze(0).unsqueeze(0).to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            output_tensor = model(tensor_in)
        t1 = time.perf_counter()

        elapsed_ms = (t1 - t0) * 1000.0
        ips_equiv = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0

        out_np = output_tensor[0, 0].cpu().numpy()
        out_np = np.nan_to_num(out_np, nan=0.0, posinf=1.0, neginf=0.0)
        restored_clamped = np.clip(out_np, 0.0, 1.0).astype(np.float32)

        # Store results in session state
        st.session_state["restored_array"] = restored_clamped
        st.session_state["inference_ms"] = elapsed_ms
        st.session_state["ips_equiv"] = ips_equiv
        st.session_state["filename"] = filename_label

    # Display results if present in session state
    if "restored_array" in st.session_state:
        restored_array = st.session_state["restored_array"]
        elapsed_ms = st.session_state["inference_ms"]
        ips_equiv = st.session_state["ips_equiv"]
        saved_fn = st.session_state["filename"]

        st.markdown("---")
        st.markdown("### 4. Results & Side-by-Side Comparison")
        
        r_col1, r_col2 = st.columns(2)

        with r_col1:
            st.markdown("#### Degraded Input (128 × 128)")
            in_min, in_max = input_array.min(), input_array.max()
            disp_in = (input_array - in_min) / (in_max - in_min + 1e-8) if in_max > in_min else input_array
            st.image(np.clip(disp_in, 0, 1), caption="Degraded Input (upscaled for display)", use_container_width=True, clamp=True)

        with r_col2:
            st.markdown("#### AI Restored Output (256 × 256)")
            st.image(restored_array, caption="AI Restored Output [0.0, 1.0]", use_container_width=True, clamp=True)

        # ---------------------------------------------------------------------------
        # Section 5: Restoration Statistics
        # ---------------------------------------------------------------------------
        st.markdown("---")
        st.markdown("### 5. Restoration Statistics")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Output Shape", f"{restored_array.shape[0]} × {restored_array.shape[1]}")
        m2.metric("Output Data Type", str(restored_array.dtype))
        m3.metric("Output Min", f"{float(restored_array.min()):.4f}")
        m4.metric("Output Max", f"{float(restored_array.max()):.4f}")

        m5, m6, m7 = st.columns(3)
        m5.metric("Output Mean", f"{float(restored_array.mean()):.4f}")
        m6.metric("Inference Time", f"{elapsed_ms:.2f} ms")
        m7.metric("Images / sec Equivalent", f"{ips_equiv:.1f} img/s")

        # ---------------------------------------------------------------------------
        # Section 6: Download Restored Output
        # ---------------------------------------------------------------------------
        st.markdown("---")
        st.markdown("### 6. Download Restored Image")

        buffer = io.BytesIO()
        np.save(buffer, restored_array)
        buffer.seek(0)

        dl_filename = f"restored_{saved_fn}" if saved_fn.endswith(".npy") else f"restored_{saved_fn}.npy"

        st.download_button(
            label="Download Restored .npy",
            data=buffer.getvalue(),
            file_name=dl_filename,
            mime="application/octet-stream",
            use_container_width=True
        )

else:
    st.info("👋 Please upload a .npy file or select a sample image above to begin restoration.")
