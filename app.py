"""
==============================================================================
DEEPFAKE FACE DETECTOR — AI FORENSIC SYSTEM
1-Page Human Face Authenticity Detection Web Application
==============================================================================
"""

import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import streamlit as st
from PIL import Image

# Core Subsystems
from core.detector import VeriFaceDetector

# Page Configuration (Clean 1-Page Layout)
st.set_page_config(
    page_title="VeriFace — AI Deepfake Face Detector",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Modern Dark-Forensic SaaS Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Hide default Streamlit chrome for clean app presentation */
    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0;
    }

    /* Ambient dark backdrop */
    .stApp {
        background:
            radial-gradient(800px 380px at 50% -60px, rgba(0, 255, 194, 0.09), transparent 70%),
            radial-gradient(600px 320px at 90% 10%, rgba(56, 189, 248, 0.06), transparent 70%),
            #070B14;
    }

    /* Main Container */
    .block-container {
        max-width: 860px;
        padding-top: 2.2rem;
        padding-bottom: 3.5rem;
    }

    /* Hero Header */
    .hero-card {
        background: linear-gradient(160deg, rgba(19, 28, 46, 0.92) 0%, rgba(10, 15, 28, 0.96) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 20px;
        padding: 34px 28px 28px;
        text-align: center;
        margin-bottom: 26px;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    }
    .hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 5px 14px;
        border-radius: 999px;
        background: rgba(0, 255, 194, 0.08);
        border: 1px solid rgba(0, 255, 194, 0.28);
        color: #5EEAD4;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 14px;
    }
    .hero-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #00FFC2;
        box-shadow: 0 0 8px #00FFC2;
        display: inline-block;
    }
    .app-title {
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(100deg, #FFFFFF 20%, #A7F3D0 65%, #00FFC2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.15;
    }
    .app-subtitle {
        color: #94A3B8;
        font-size: 1rem;
        margin-top: 10px;
        font-weight: 400;
    }
    .pill-row {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 18px;
    }
    .feature-pill {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.15);
        color: #CBD5E1;
        font-size: 0.78rem;
        font-weight: 500;
        padding: 5px 12px;
        border-radius: 999px;
    }

    /* Styled File Uploader Dropzone */
    [data-testid="stFileUploader"] {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 16px;
        padding: 14px 18px 18px;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(11, 16, 29, 0.85) !important;
        border: 1.5px dashed rgba(0, 255, 194, 0.35) !important;
        border-radius: 12px !important;
        transition: border-color 0.2s ease, background 0.2s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #00FFC2 !important;
        background: rgba(0, 255, 194, 0.04) !important;
    }

    /* Result Verdict Cards */
    .verdict-card {
        border-radius: 18px;
        padding: 26px 28px;
        text-align: center;
        margin: 22px 0 24px;
        backdrop-filter: blur(10px);
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.35);
    }
    .verdict-real {
        background: linear-gradient(155deg, rgba(0, 255, 194, 0.10) 0%, rgba(13, 25, 36, 0.92) 100%);
        border: 1.5px solid rgba(0, 255, 194, 0.55);
    }
    .verdict-fake {
        background: linear-gradient(155deg, rgba(255, 59, 48, 0.12) 0%, rgba(28, 15, 24, 0.92) 100%);
        border: 1.5px solid rgba(255, 59, 48, 0.58);
    }
    .verdict-tag {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        padding: 4px 12px;
        border-radius: 999px;
        margin-bottom: 10px;
    }
    .verdict-tag-real {
        background: rgba(0, 255, 194, 0.14);
        color: #6EE7B7;
        border: 1px solid rgba(0, 255, 194, 0.35);
    }
    .verdict-tag-fake {
        background: rgba(255, 59, 48, 0.16);
        color: #FCA5A5;
        border: 1px solid rgba(255, 59, 48, 0.38);
    }
    .verdict-title {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        margin: 0;
        line-height: 1.15;
    }
    .confidence-pill {
        display: inline-block;
        margin-top: 10px;
        padding: 5px 14px;
        border-radius: 999px;
        font-size: 0.95rem;
        font-weight: 700;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .verdict-desc {
        color: #CBD5E1;
        margin: 12px auto 0;
        max-width: 560px;
        font-size: 0.94rem;
        line-height: 1.5;
    }

    /* Non-Human Warning Box */
    .error-box {
        background: linear-gradient(155deg, rgba(255, 149, 0, 0.12) 0%, rgba(28, 22, 14, 0.92) 100%);
        border: 1.5px solid rgba(255, 149, 0, 0.55);
        border-radius: 16px;
        padding: 22px;
        text-align: center;
        color: #FCD34D;
        font-weight: 600;
        font-size: 1rem;
        margin: 20px 0;
    }

    /* Framed Uploaded Image */
    [data-testid="stImage"] img {
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.2);
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.4);
    }

    /* Overall Authenticity Index Card */
    .index-card {
        background: linear-gradient(155deg, rgba(19, 28, 46, 0.95) 0%, rgba(11, 16, 29, 0.98) 100%);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 16px;
        padding: 26px 24px;
        box-shadow: 0 14px 36px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    }
    .index-label {
        color: #94A3B8;
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 8px;
    }
    .index-value {
        font-size: 2.7rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        line-height: 1.05;
        margin-bottom: 14px;
    }
    .meter-track {
        width: 100%;
        height: 9px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.15);
        overflow: hidden;
        margin-bottom: 16px;
    }
    .meter-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.4s ease;
    }
    .index-meta {
        color: #CBD5E1;
        font-size: 0.92rem;
        padding-top: 12px;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
    }
    .risk-badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }

    /* Action Button */
    div.stButton > button {
        background: linear-gradient(135deg, #131C2E 0%, #1E293B 100%);
        color: #F8FAFC;
        border: 1px solid rgba(0, 255, 194, 0.35);
        border-radius: 10px;
        padding: 0.55rem 1.4rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        border-color: #00FFC2;
        color: #00FFC2;
        box-shadow: 0 0 18px rgba(0, 255, 194, 0.18);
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

    # Hero Header
    st.markdown("""
    <div class="hero-card">
        <div class="hero-badge"><span class="hero-dot"></span> VeriFace AI Forensic Engine</div>
        <h1 class="app-title">AI Deepfake Face Detector</h1>
        <div class="app-subtitle">Upload any human portrait or selfie to verify whether it is genuine or AI-generated</div>
        <div class="pill-row">
            <span class="feature-pill">✓ Human Face Verification</span>
            <span class="feature-pill">✓ StyleGAN &amp; Deepfake Detection</span>
            <span class="feature-pill">✓ Instant Authenticity Index</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Image Input Section
    uploaded_file = st.file_uploader(
        "Upload a portrait photo (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload a clear human portrait or selfie to analyze."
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

        with st.spinner("Analyzing facial authenticity..."):
            diag = detector.analyze_image(img_np, file_name=image_name)

        faces_count = diag['faces_detected']

        # CASE 1: NO HUMAN FACE FOUND (or Non-Human Object uploaded)
        if faces_count == 0:
            st.markdown("""
            <div class="error-box">
                ⚠️ <strong>No human face found in this image.</strong><br/>
                Please upload a clear portrait containing a human face.
            </div>
            """, unsafe_allow_html=True)
            st.image(img_np, caption="Uploaded Photo", use_container_width=True)

        # CASE 2: VALID HUMAN FACE FOUND -> SHOW REAL / FAKE PREDICTION
        else:
            face_res = diag['per_face_results'][0]
            is_fake = face_res['is_fake']
            confidence_pct = face_res['confidence'] * 100.0
            auth_score = float(np.clip(diag['authenticity_score'], 0.0, 100.0))

            # Verdict Display Box
            if is_fake:
                st.markdown(f"""
                <div class="verdict-card verdict-fake">
                    <div class="verdict-tag verdict-tag-fake">Synthetic Media Alert</div>
                    <div class="verdict-title" style="color: #FF453A;">FAKE / DEEPFAKE</div>
                    <div class="confidence-pill" style="color: #FCA5A5;">Confidence: {confidence_pct:.1f}%</div>
                    <p class="verdict-desc">
                        This image exhibits synthetic generation patterns or facial manipulation artifacts.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="verdict-card verdict-real">
                    <div class="verdict-tag verdict-tag-real">Verified Authentic</div>
                    <div class="verdict-title" style="color: #00FFC2;">REAL / AUTHENTIC</div>
                    <div class="confidence-pill" style="color: #6EE7B7;">Confidence: {confidence_pct:.1f}%</div>
                    <p class="verdict-desc">
                        This image aligns with natural human facial structure and genuine camera capture characteristics.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            # Clean 2-Column Inspection View: Uploaded Photo + Overall Authenticity Index
            col_img, col_info = st.columns([1, 1], gap="large")

            with col_img:
                st.image(img_np, caption="Uploaded Photo", use_container_width=True)

            with col_info:
                score_color = "#FF453A" if is_fake else "#00FFC2"
                badge_bg = "rgba(255, 69, 58, 0.16)" if is_fake else "rgba(0, 255, 194, 0.14)"
                st.markdown(f"""
                <div class="index-card">
                    <div class="index-label">Overall Authenticity Index</div>
                    <div class="index-value" style="color: {score_color};">{auth_score:.1f}%</div>
                    <div class="meter-track">
                        <div class="meter-fill" style="width: {auth_score:.1f}%; background: {score_color};"></div>
                    </div>
                    <div class="index-meta">
                        Risk Level: <span class="risk-badge" style="color: {score_color}; background: {badge_bg};">{diag['risk_level']}</span>
                        &nbsp;&bull;&nbsp; Faces Detected: <strong>{faces_count}</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Reset Button
            st.write("")
            if st.button("🔄 Analyze Another Photo"):
                st.rerun()


if __name__ == "__main__":
    main()
