"""
==============================================================================
DEEPFAKE FACE DETECTOR — AI FORENSIC SYSTEM
1-Page Human Face Authenticity Detection Web Application
==============================================================================
"""

import warnings
warnings.filterwarnings('ignore')

import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image

# Core Subsystems
from core.detector import VeriFaceDetector

# Page Configuration (Clean 1-Page Layout)
st.set_page_config(
    page_title="AI Deepfake Face Detector",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Clean, Modern Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Main Container */
    .block-container {
        max-width: 800px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Header Banner */
    .app-card {
        background: linear-gradient(145deg, #131C2E 0%, #0B0F19 100%);
        border: 1px solid #1F2B3E;
        border-radius: 16px;
        padding: 28px;
        text-align: center;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }
    .app-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FFFFFF 30%, #00FFC2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .app-subtitle {
        color: #94A3B8;
        font-size: 1rem;
        margin-top: 8px;
    }

    /* Result Verdict Cards */
    .result-box-real {
        background: rgba(0, 255, 194, 0.08);
        border: 2px solid #00FFC2;
        border-radius: 14px;
        padding: 24px;
        text-align: center;
        margin: 20px 0;
    }
    .result-box-fake {
        background: rgba(255, 59, 48, 0.08);
        border: 2px solid #FF3B30;
        border-radius: 14px;
        padding: 24px;
        text-align: center;
        margin: 20px 0;
    }
    .verdict-title {
        font-size: 2.4rem;
        font-weight: 900;
        letter-spacing: 1px;
        margin: 0;
    }
    .confidence-text {
        font-size: 1.2rem;
        font-weight: 700;
        margin-top: 6px;
    }

    /* Non-Human Warning Box */
    .error-box {
        background: rgba(255, 149, 0, 0.1);
        border: 2px solid #FF9500;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: #FFB340;
        font-weight: 600;
        font-size: 1.05rem;
        margin: 20px 0;
    }

    /* Forensic Telemetry Card */
    .telemetry-card {
        background: linear-gradient(145deg, #131C2E 0%, #0D1422 100%);
        border: 1px solid #1F2B3E;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .telemetry-label {
        color: #94A3B8;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 4px;
    }
    .telemetry-value {
        color: #F8FAFC;
        font-size: 1.35rem;
        font-weight: 700;
    }
    .telemetry-note {
        color: #CBD5E1;
        font-size: 0.88rem;
        line-height: 1.45;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_detector_model():
    """Loads and caches the CNN deepfake detector model."""
    model_path = "models/veriface_efficientnet.keras"
    return VeriFaceDetector(model_path=model_path if os.path.exists(model_path) else None)


def main():
    detector = load_detector_model()

    # Header
    st.markdown("""
    <div class="app-card">
        <h1 class="app-title">🛡️ AI Deepfake Face Detector</h1>
        <div class="app-subtitle">Upload any human photo to check if it is Real or AI-Generated (Deepfake)</div>
    </div>
    """, unsafe_allow_html=True)

    # Image Input Section
    uploaded_file = st.file_uploader(
        "📁 Upload a photo:",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload a portrait or selfie to analyze."
    )

    # Determine image to analyze
    target_image = None
    image_name = "uploaded_photo.jpg"

    if uploaded_file is not None:
        target_image = Image.open(uploaded_file).convert("RGB")
        image_name = uploaded_file.name

    # Analysis Pipeline
    if target_image is not None:
        img_np = np.array(target_image)

        with st.spinner("🔍 Detecting human face and running CNN model analysis..."):
            diag = detector.analyze_image(img_np, file_name=image_name)

        faces_count = diag['faces_detected']

        # CASE 1: NO HUMAN FACE FOUND (or Non-Human Object uploaded)
        if faces_count == 0:
            st.markdown("""
            <div class="error-box">
                ⚠️ <strong>No human face found in this image!</strong><br/>
                Please upload a proper photo containing a clear human face.
            </div>
            """, unsafe_allow_html=True)
            st.image(img_np, caption="Uploaded Image (No human face detected)", use_container_width=True)

        # CASE 2: VALID HUMAN FACE FOUND -> SHOW REAL / FAKE PREDICTION
        else:
            face_res = diag['per_face_results'][0]
            is_fake = face_res['is_fake']
            confidence_pct = face_res['confidence'] * 100.0

            # Verdict Display Box
            if is_fake:
                st.markdown(f"""
                <div class="result-box-fake">
                    <div class="verdict-title" style="color: #FF3B30;">🔴 FAKE / DEEPFAKE</div>
                    <div class="confidence-text" style="color: #FFA39E;">Confidence: {confidence_pct:.1f}%</div>
                    <p style="color: #D1D5DB; margin-top: 8px; font-size: 0.95rem;">
                        This photo shows synthetic manipulation, GAN smoothing, or blending boundary artifacts.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-box-real">
                    <div class="verdict-title" style="color: #00FFC2;">🟢 REAL / AUTHENTIC</div>
                    <div class="confidence-text" style="color: #85FFE0;">Confidence: {confidence_pct:.1f}%</div>
                    <p style="color: #D1D5DB; margin-top: 8px; font-size: 0.95rem;">
                        This photo contains genuine facial skin texture and natural biological features.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            # Clean 2-Column Inspection View: Uploaded Photo + Forensic Telemetry
            st.markdown("### 📸 Inspection & Forensic Summary")
            col_img, col_info = st.columns([1, 1], gap="large")

            with col_img:
                st.image(img_np, caption="Uploaded Photo", use_container_width=True)

            with col_info:
                score_color = "#FF3B30" if is_fake else "#00FFC2"
                st.markdown(f"""
                <div class="telemetry-card">
                    <div class="telemetry-label">Overall Authenticity Index</div>
                    <div class="telemetry-value" style="color: {score_color};">{diag['authenticity_score']:.1f}%</div>
                    <div class="telemetry-note">Risk Level: <strong>{diag['risk_level']}</strong> &bull; Faces Detected: <strong>{faces_count}</strong></div>
                </div>
                <div class="telemetry-card">
                    <div class="telemetry-label">Biometric &amp; Texture Signals</div>
                    <div class="telemetry-note">
                        &bull; <strong>Skin Micro-Texture:</strong> {face_res['texture_forensics']['explanation']}<br/>
                        &bull; <strong>Eye &amp; Landmark Symmetry:</strong> {face_res['landmark_forensics']['explanation']}
                    </div>
                </div>
                <div class="telemetry-card">
                    <div class="telemetry-label">Digital Provenance &amp; Metadata</div>
                    <div class="telemetry-note">
                        &bull; <strong>Resolution:</strong> <code>{diag['resolution']}</code><br/>
                        &bull; <strong>SHA-256:</strong> <code>{diag['sha256'][:18]}...</code>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Metrics Breakdown
            st.markdown("### 📊 Forensic Details")
            col_m1, col_m2 = st.columns(2)

            with col_m1:
                st.write("**Deep Learning Neural Score:**")
                st.progress(float(np.clip(face_res['fake_prob'], 0.0, 1.0)))
                st.caption(f"Neural Synthetic Probability: {face_res['fake_prob']*100:.1f}%")

            with col_m2:
                st.write("**Frequency Spectrum Anomaly:**")
                fft_score = float(diag['global_fft']['anomaly_score'])
                st.progress(float(np.clip(fft_score, 0.0, 1.0)))
                st.caption(f"Fourier Frequency Anomaly: {fft_score*100:.1f}%")

            # Reset Button
            st.write("")
            if st.button("🔄 Analyze Another Photo"):
                st.rerun()


if __name__ == "__main__":
    main()
