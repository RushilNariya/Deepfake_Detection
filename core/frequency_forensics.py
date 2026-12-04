"""
Frequency Domain Forensic Analysis Subsystem (2D FFT & Spectral Power Distribution)
Detects synthetic periodic artifacts, upsampling checkerboard patterns, and generative frequency fingerprints.
"""

import cv2
import numpy as np
from typing import Dict, Tuple


class FrequencyForensics:
    """
    Analyzes 2D Discrete Fourier Transform (FFT) magnitude spectrum
    and high-frequency radial profiles for generative AI artifacts.
    """

    def __init__(self, target_size: Tuple[int, int] = (256, 256)):
        self.target_size = target_size

    def compute_fft_spectrum(self, image_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes the centered 2D FFT magnitude spectrum of the grayscale image.

        Returns:
            (magnitude_spectrum, log_spectrum_normalized)
        """
        if len(image_rgb.shape) == 3:
            gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_rgb.copy()

        # Resize to standard size for consistent frequency resolution
        gray_resized = cv2.resize(gray, self.target_size)

        # Apply Hanning window to reduce spectral boundary leakage
        h, w = gray_resized.shape
        window_y = np.hanning(h)
        window_x = np.hanning(w)
        window = np.outer(window_y, window_x)
        windowed = gray_resized.astype(np.float32) * window

        # Compute 2D FFT and shift zero-frequency component to center
        f_transform = np.fft.fft2(windowed)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)

        # Log transform for visual dynamic range
        log_spectrum = np.log1p(magnitude)
        norm_spectrum = cv2.normalize(log_spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Colorize for forensic display (Inferno / Jet colormap)
        colorized_spectrum = cv2.applyColorMap(norm_spectrum, cv2.COLORMAP_MAGMA)
        colorized_spectrum_rgb = cv2.cvtColor(colorized_spectrum, cv2.COLOR_BGR2RGB)

        return magnitude, colorized_spectrum_rgb

    def compute_radial_profile(self, magnitude: np.ndarray) -> np.ndarray:
        """
        Computes the azimuthally averaged 1D radial power spectrum profile from center outwards.
        """
        h, w = magnitude.shape
        cy, cx = h // 2, w // 2
        y, x = np.indices((h, w))
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)

        max_r = int(min(cx, cy))
        radial_profile = np.zeros(max_r)

        for radius in range(max_r):
            mask = (r == radius)
            if np.any(mask):
                radial_profile[radius] = np.mean(magnitude[mask])

        # Normalize profile
        if np.max(radial_profile) > 0:
            radial_profile = radial_profile / np.max(radial_profile)

        return radial_profile

    def analyze(self, image_rgb: np.ndarray) -> Dict:
        """
        Performs full frequency domain forensic inspection.
        """
        magnitude, spectrum_img = self.compute_fft_spectrum(image_rgb)
        radial_profile = self.compute_radial_profile(magnitude)

        # Calculate high-frequency energy proportion
        mid_pt = len(radial_profile) // 2
        low_energy = np.sum(radial_profile[:mid_pt])
        high_energy = np.sum(radial_profile[mid_pt:])
        total_energy = low_energy + high_energy + 1e-8
        high_freq_ratio = float(high_energy / total_energy)

        # Measure high-frequency spectral roughness (spikes caused by convolutional upsampling)
        diffs = np.diff(radial_profile[mid_pt:])
        roughness = float(np.std(diffs) if len(diffs) > 0 else 0.0)

        # Synthetic score formulation based on spectral decay rate and periodic spikes
        tail_mean = float(np.mean(radial_profile[int(len(radial_profile) * 0.75):]))
        anomaly_score = float(np.clip((tail_mean * 2.5 + roughness * 12.0), 0.05, 0.95))

        if anomaly_score > 0.65:
            reason = "High periodic frequency spikes & abnormal high-frequency spectral power detected (GAN/Diffusion fingerprint)."
        elif anomaly_score > 0.40:
            reason = "Mild high-frequency spectral irregularities observed."
        else:
            reason = "Natural 1/f spatial frequency decay; no periodic upsampling artifacts detected."

        return {
            'spectrum_image': spectrum_img,
            'radial_profile': radial_profile,
            'high_freq_ratio': high_freq_ratio,
            'spectral_roughness': roughness,
            'anomaly_score': anomaly_score,
            'explanation': reason
        }
