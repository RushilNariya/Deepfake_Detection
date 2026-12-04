"""
Main Forensic Pipeline Orchestrator (VeriFace Forensics Engine)
Fuses Deep Learning, Explainable AI (Grad-CAM), 2D FFT Frequency Analysis, ELA, and Skin Texture checks.
"""

import os
import hashlib
import numpy as np
from typing import Dict, List, Optional, Tuple

from core.face_extractor import FaceExtractor
from core.model_loader import DeepfakeModel
from core.vit_detector import ViTForensicClassifier
from core.xai_gradcam import GradCAM
from core.frequency_forensics import FrequencyForensics
from core.ela_analyzer import ELAAnalyzer
from core.texture_analyzer import TextureAnalyzer
from core.landmark_analyzer import LandmarkAnalyzer


class VeriFaceDetector:
    """
    Enterprise-Grade Deepfake Detection and Forensic Analysis Engine.
    """

    def __init__(self, model_path: Optional[str] = None):
        print("[VeriFace] Initializing Forensic Intelligence Engine...")
        
        # Subsystems
        self.face_extractor = FaceExtractor()
        self.frequency_analyzer = FrequencyForensics()
        self.ela_analyzer = ELAAnalyzer()
        self.texture_analyzer = TextureAnalyzer()
        self.landmark_analyzer = LandmarkAnalyzer()
        
        # Deep Learning Classifiers (StyleGAN-trained EfficientNetB0 + CommunityForensics ViT) & Grad-CAM
        self.model_wrapper = DeepfakeModel(model_path=model_path)
        self.vit_detector = ViTForensicClassifier()
        self.gradcam = GradCAM(self.model_wrapper.model)
        
        print("[VeriFace] All forensic subsystems initialized successfully.")

    def compute_sha256(self, image_rgb: np.ndarray) -> str:
        """Computes cryptographic SHA-256 hash of image data for forensic provenance."""
        return hashlib.sha256(image_rgb.tobytes()).hexdigest()

    def analyze_image(self, image_rgb: np.ndarray, file_name: str = "media.jpg") -> Dict:
        """
        Executes complete multi-tier forensic inspection on an input image.

        Args:
            image_rgb: RGB image numpy array
            file_name: Optional file name for forensic logs

        Returns:
            Dict containing comprehensive forensic diagnostics, per-face evaluations, and XAI maps.
        """
        h, w = image_rgb.shape[:2]
        sha256_hash = self.compute_sha256(image_rgb)

        # 1. Global Forensics (FFT & ELA across whole frame)
        fft_result = self.frequency_analyzer.analyze(image_rgb)
        ela_result = self.ela_analyzer.analyze(image_rgb)

        # 2. Extract all faces
        faces = self.face_extractor.extract_faces(image_rgb)
        vit_full_prob = self.vit_detector.predict_prob(image_rgb) if faces else None
        
        per_face_results = []
        overall_fake_probs = []

        for face in faces:
            crop = face['crop_rgb']
            
            # Deep Learning Prediction (Ensemble: CommunityForensics ViT + StyleGAN EfficientNetB0)
            tensor = self.model_wrapper.preprocess_face(crop)
            eff_prob, _, _ = self.model_wrapper.predict(crop)
            vit_crop_prob = self.vit_detector.predict_prob(crop)

            if vit_crop_prob is not None:
                if len(faces) == 1 and vit_full_prob is not None:
                    vit_prob = 0.65 * vit_crop_prob + 0.35 * vit_full_prob
                else:
                    vit_prob = vit_crop_prob
                fake_prob = float(np.clip(0.75 * vit_prob + 0.25 * eff_prob, 0.0, 1.0))
            else:
                vit_prob = eff_prob
                fake_prob = eff_prob
            
            # Grad-CAM Heatmap
            raw_hm = self.gradcam.generate_heatmap(tensor)
            overlay_rgb, heatmap_rgb = self.gradcam.overlay_heatmap(raw_hm, crop)

            # Localized Texture & Skin Forensics
            texture_result = self.texture_analyzer.analyze(crop)

            # Localized Geometric & Corneal Reflection Symmetry
            landmark_result = self.landmark_analyzer.analyze(crop)

            # Localized FFT for face ROI
            face_fft = self.frequency_analyzer.analyze(crop)

            # Fused Face Risk Score
            # Weighting: 85% Neural Ensemble (ViT + StyleGAN EfficientNet), 6% FFT, 3% ELA, 3% Texture, 3% Landmarks
            fused_score = (
                fake_prob * 0.85 +
                face_fft['anomaly_score'] * 0.06 +
                ela_result['anomaly_score'] * 0.03 +
                texture_result['anomaly_score'] * 0.03 +
                landmark_result['eye_anomaly_score'] * 0.03
            )
            fused_score = float(np.clip(fused_score, 0.0, 1.0))

            face_diag = {
                'face_id': face['id'],
                'box': face['box'],
                'expanded_box': face['expanded_box'],
                'crop_rgb': crop,
                'is_fallback': face.get('is_fallback', False),
                'fake_prob': fake_prob,
                'effnet_prob': eff_prob,
                'vit_prob': vit_prob,
                'fused_risk_score': fused_score,
                'is_fake': fused_score >= 0.50,
                'label': "MANIPULATED / FAKE" if fused_score >= 0.50 else "AUTHENTIC",
                'confidence': fused_score if fused_score >= 0.50 else (1.0 - fused_score),
                'gradcam_overlay': overlay_rgb,
                'gradcam_heatmap': heatmap_rgb,
                'texture_forensics': texture_result,
                'landmark_forensics': landmark_result,
                'face_fft': face_fft
            }
            per_face_results.append(face_diag)
            overall_fake_probs.append(fused_score)

        # Calculate Overall Image Authenticity Score (0-100%)
        if overall_fake_probs:
            max_fake_risk = max(overall_fake_probs)
        else:
            max_fake_risk = (fft_result['anomaly_score'] + ela_result['anomaly_score']) / 2.0

        authenticity_score = (1.0 - max_fake_risk) * 100.0

        # Risk Classification
        if max_fake_risk >= 0.70:
            verdict = "SYNTHETIC / DEEPFAKE DETECTED"
            risk_level = "HIGH RISK"
            badge_color = "#FF3B30"  # Red
        elif max_fake_risk >= 0.45:
            verdict = "SUSPICIOUS / INCONSISTENT ARTIFACTS"
            risk_level = "MODERATE RISK"
            badge_color = "#FF9500"  # Orange
        else:
            verdict = "GENUINE / AUTHENTIC MEDIA"
            risk_level = "LOW RISK"
            badge_color = "#00FFC2"  # Cyan/Green

        # Draw HUD detection bounding boxes on full image
        annotated_image = self.face_extractor.draw_detections(image_rgb, faces, per_face_results)

        return {
            'file_name': file_name,
            'sha256': sha256_hash,
            'resolution': f"{w}x{h} px",
            'faces_detected': len(faces),
            'per_face_results': per_face_results,
            'authenticity_score': round(authenticity_score, 1),
            'manipulation_risk': round(max_fake_risk * 100.0, 1),
            'verdict': verdict,
            'risk_level': risk_level,
            'badge_color': badge_color,
            'annotated_image': annotated_image,
            'global_fft': fft_result,
            'global_ela': ela_result
        }
