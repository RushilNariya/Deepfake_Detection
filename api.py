"""
==============================================================================
VERIFACE AI — REST API & SWAGGER SERVER
FastAPI Microservice for Deepfake & Digital Forensics Inspection
==============================================================================
"""

import os
import io
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from core.detector import VeriFaceDetector
from core.audio_forensics import AudioForensics

app = FastAPI(
    title="VeriFace Forensic Intelligence API",
    description="Enterprise REST API for Synthetic Media, Deepfake Detection, and Digital Provenance.",
    version="2.0.0"
)

# Enable CORS for external integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize subsystems
model_path = "models/veriface_efficientnet.keras"
detector = VeriFaceDetector(model_path=model_path if os.path.exists(model_path) else None)
audio_detector = AudioForensics()


@app.get("/")
def root():
    return {
        "service": "VeriFace Forensic Intelligence API",
        "version": "2.0.0",
        "status": "OPERATIONAL",
        "docs_url": "/docs"
    }


@app.post("/api/v1/detect/image")
async def detect_image(file: UploadFile = File(...)):
    """
    Submits an image for multi-tier forensic inspection (Deep Learning, 2D FFT, ELA, Skin Texture).
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be a valid image format.")

    contents = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        img_np = np.array(pil_img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to decode image: {str(e)}")

    diag = detector.analyze_image(img_np, file_name=file.filename)

    # Sanitize results for clean JSON output
    clean_faces = []
    for f in diag['per_face_results']:
        clean_faces.append({
            "face_id": f["face_id"],
            "box": f["box"],
            "label": f["label"],
            "fused_risk_score": round(f["fused_risk_score"] * 100, 1),
            "confidence": round(f["confidence"] * 100, 1),
            "is_fake": f["is_fake"]
        })

    return {
        "status": "SUCCESS",
        "file_name": diag["file_name"],
        "sha256": diag["sha256"],
        "resolution": diag["resolution"],
        "faces_detected": diag["faces_detected"],
        "authenticity_score": diag["authenticity_score"],
        "manipulation_risk": diag["manipulation_risk"],
        "verdict": diag["verdict"],
        "risk_level": diag["risk_level"],
        "fft_spectral_anomaly": round(diag["global_fft"]["anomaly_score"], 3),
        "ela_discontinuity_score": round(diag["global_ela"]["anomaly_score"], 3),
        "faces": clean_faces
    }


@app.post("/api/v1/detect/audio")
async def detect_audio(file: UploadFile = File(...)):
    """
    Submits an audio file for AI voice cloning and speech deepfake inspection.
    """
    contents = await file.read()
    try:
        a_diag = audio_detector.analyze(contents, file_name=file.filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process audio: {str(e)}")

    return {
        "status": "SUCCESS",
        "file_name": a_diag["file_name"],
        "duration_sec": a_diag["duration_sec"],
        "authenticity_score": a_diag["authenticity_score"],
        "manipulation_risk": a_diag["manipulation_risk"],
        "verdict": a_diag["verdict"],
        "risk_level": a_diag["risk_level"],
        "vocoder_anomaly": a_diag["vocoder_anomaly_score"],
        "monotone_index": a_diag["monotone_index"],
        "explanation": a_diag["explanation"]
    }
