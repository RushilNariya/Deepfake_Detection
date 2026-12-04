"""
Texture and Facial Boundary Consistency Subsystem
Evaluates skin pore detail, Laplacian blur/smoothing variance, and chromatic aberration halos.
"""

import cv2
import numpy as np
from typing import Dict, Tuple


class TextureAnalyzer:
    """
    Analyzes skin micro-texture, edge gradients, and chromatic aberration artifacts.
    """

    def analyze_skin_texture(self, face_rgb: np.ndarray) -> Tuple[float, float, str]:
        """
        Measures Laplacian variance (sharpness/texture) and high-frequency edge entropy.
        Deepfakes frequently suffer from unnatural plastic over-smoothing or synthetic high-frequency noise.

        Returns:
            (laplacian_var, texture_entropy, status_description)
        """
        gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
        
        # Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = float(np.var(laplacian))

        # Texture entropy (distribution of pixel intensities)
        hist, _ = np.histogram(gray, bins=32, range=(0, 256), density=True)
        hist = hist[hist > 0]
        entropy = float(-np.sum(hist * np.log2(hist)))

        if lap_var < 80.0:
            status = "Unnatural skin over-smoothing detected (typical of FaceSwap/GAN skin generation)."
        elif lap_var > 1500.0:
            status = "Abnormal high-frequency synthetic grain or checkerboard noise detected."
        else:
            status = "Natural skin micro-texture and edge sharpness profile."

        return lap_var, entropy, status

    def analyze_chroma_inconsistency(self, face_rgb: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Deepfake blending often introduces color bleeding or chromatic distortion along blending boundaries.
        Analyzes YCbCr color channel variance and boundary gradients.
        """
        ycbcr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2YCrCb)
        _, cr, cb = cv2.split(ycbcr)

        # Sobel gradients on chroma channels
        grad_cr = cv2.Sobel(cr, cv2.CV_64F, 1, 1, ksize=3)
        grad_cb = cv2.Sobel(cb, cv2.CV_64F, 1, 1, ksize=3)
        chroma_grad_mag = np.sqrt(grad_cr**2 + grad_cb**2)
        chroma_score = float(np.mean(chroma_grad_mag))

        # Normalize visual heatmap
        norm_chroma = cv2.normalize(chroma_grad_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        chroma_heatmap = cv2.applyColorMap(norm_chroma, cv2.COLORMAP_JET)
        chroma_heatmap_rgb = cv2.cvtColor(chroma_heatmap, cv2.COLOR_BGR2RGB)

        return chroma_score, chroma_heatmap_rgb

    def analyze(self, face_rgb: np.ndarray) -> Dict:
        """
        Runs comprehensive skin texture and chromatic consistency checks.
        """
        lap_var, entropy, texture_desc = self.analyze_skin_texture(face_rgb)
        chroma_score, chroma_heatmap = self.analyze_chroma_inconsistency(face_rgb)

        # Calculate synthetic texture anomaly score (0.0 to 1.0)
        # Low laplacian or excessively high chroma gradients increase fake likelihood
        smooth_penalty = max(0.0, (150.0 - lap_var) / 150.0) if lap_var < 150.0 else 0.0
        chroma_penalty = min(1.0, chroma_score / 35.0)
        texture_anomaly = float(np.clip((smooth_penalty * 0.55 + chroma_penalty * 0.45), 0.05, 0.95))

        return {
            'laplacian_variance': lap_var,
            'texture_entropy': entropy,
            'chroma_gradient_score': chroma_score,
            'chroma_heatmap': chroma_heatmap,
            'anomaly_score': texture_anomaly,
            'explanation': texture_desc
        }
