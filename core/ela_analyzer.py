"""
Error Level Analysis (ELA) Subsystem
Identifies image manipulation and synthetic splicing by measuring compression artifact differentials.
"""

import io
# pyrefly: ignore [missing-import]
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
from typing import Dict, Tuple


class ELAAnalyzer:
    """
    Error Level Analysis forensic detector.
    """

    def __init__(self, quality: int = 90, scale: float = 15.0):
        self.quality = quality
        self.scale = scale

    def compute_ela(self, image_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Computes the Error Level Analysis image and statistical discontinuity metrics.

        Args:
            image_rgb: RGB image as numpy array

        Returns:
            (ela_image_rgb, ela_heatmap_rgb, ela_mean_error)
        """
        # Convert numpy array to PIL Image
        pil_img = Image.fromarray(image_rgb)

        # Save to in-memory buffer at specified JPEG compression quality
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=self.quality)
        buffer.seek(0)
        resaved_img = Image.open(buffer)

        # Calculate absolute pixel difference between original and re-compressed
        ela_img = ImageChops.difference(pil_img, resaved_img)

        # Calculate extrema to find maximum error range
        extrema = ela_img.getextrema()
        max_diff = max([ex[1] for ex in extrema]) if extrema else 1
        scale_val = 255.0 / max_diff if max_diff > 0 else 1.0

        # Enhance difference for visual inspection
        enhanced_ela = ImageEnhance.Brightness(ela_img).enhance(min(scale_val, self.scale))
        ela_rgb = np.array(enhanced_ela)

        # Calculate grayscale error map for metrics & thermal heatmap
        ela_gray = cv2.cvtColor(ela_rgb, cv2.COLOR_RGB2GRAY)
        mean_error = float(np.mean(ela_gray))
        std_error = float(np.std(ela_gray))

        # Generate thermal color heatmap
        norm_ela = cv2.normalize(ela_gray, None, 0, 255, cv2.NORM_MINMAX)
        thermal_ela = cv2.applyColorMap(norm_ela, cv2.COLORMAP_INFERNO)
        thermal_ela_rgb = cv2.cvtColor(thermal_ela, cv2.COLOR_BGR2RGB)

        return ela_rgb, thermal_ela_rgb, mean_error

    def analyze(self, image_rgb: np.ndarray) -> Dict:
        """
        Runs comprehensive ELA diagnostics.
        """
        ela_rgb, thermal_rgb, mean_error = self.compute_ela(image_rgb)

        # Evaluate variance across quadrants/regions to detect localized splicing
        h, w = image_rgb.shape[:2]
        gray = cv2.cvtColor(ela_rgb, cv2.COLOR_RGB2GRAY)
        
        # Quadrant variance
        q1 = np.mean(gray[:h//2, :w//2])
        q2 = np.mean(gray[:h//2, w//2:])
        q3 = np.mean(gray[h//2:, :w//2])
        q4 = np.mean(gray[h//2:, w//2:])
        quad_std = float(np.std([q1, q2, q3, q4]))

        # Anomaly score calculation
        anomaly_score = float(np.clip((quad_std * 0.08 + (mean_error / 255.0) * 1.5), 0.05, 0.95))

        if anomaly_score > 0.60:
            status = "Strong localized compression differentials detected (potential face splice / generative insertion)."
        elif anomaly_score > 0.35:
            status = "Moderate compression variance across image boundaries."
        else:
            status = "Uniform compression error level; consistent with single-source capture."

        return {
            'ela_image': ela_rgb,
            'thermal_heatmap': thermal_rgb,
            'mean_error': mean_error,
            'regional_variance': quad_std,
            'anomaly_score': anomaly_score,
            'status': status
        }
