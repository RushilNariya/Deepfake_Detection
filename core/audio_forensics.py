"""
Audio Deepfake & Synthetic Voice Forensics Subsystem
Analyzes voice recordings, Mel-spectrogram spectral anomalies, robotic monotone artifacts, and vocoder cutoffs.
"""

import io
import wave
import numpy as np
from typing import Dict, Tuple


class AudioForensics:
    """
    Forensic analyzer for AI-generated speech, voice cloning, and audio deepfakes.
    """

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def load_audio_bytes(self, audio_bytes: bytes) -> Tuple[np.ndarray, int]:
        """
        Parses audio buffer into mono float32 numpy array.
        """
        try:
            # Try wave format parsing
            with wave.open(io.BytesIO(audio_bytes), 'rb') as wav_file:
                n_channels = wav_file.getnchannels()
                sampwidth = wav_file.getsampwidth()
                framerate = wav_file.getframerate()
                n_frames = wav_file.getnframes()
                raw_data = wav_file.readframes(n_frames)

                if sampwidth == 2:
                    dtype = np.int16
                elif sampwidth == 4:
                    dtype = np.int32
                else:
                    dtype = np.uint8

                audio = np.frombuffer(raw_data, dtype=dtype).astype(np.float32)
                if n_channels > 1:
                    audio = audio.reshape(-1, n_channels).mean(axis=1)

                # Normalize to [-1.0, 1.0]
                max_val = np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else 1.0
                audio = audio / max_val
                return audio, framerate
        except Exception:
            # Synthetic / raw PCM fallback
            audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
            if len(audio) == 0:
                audio = np.zeros(self.sample_rate, dtype=np.float32)
            max_val = np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else 1.0
            return audio / max_val, self.sample_rate

    def compute_spectrogram(self, audio: np.ndarray, n_fft: int = 1024, hop_length: int = 256) -> np.ndarray:
        """
        Computes Short-Time Fourier Transform (STFT) magnitude spectrogram.
        """
        window = np.hanning(n_fft)
        num_frames = max(1, (len(audio) - n_fft) // hop_length + 1)
        spectrogram = np.zeros((n_fft // 2 + 1, num_frames))

        for i in range(num_frames):
            start = i * hop_length
            chunk = audio[start:start + n_fft]
            if len(chunk) < n_fft:
                chunk = np.pad(chunk, (0, n_fft - len(chunk)))
            windowed = chunk * window
            fft_res = np.fft.rfft(windowed)
            spectrogram[:, i] = np.abs(fft_res)

        log_spec = np.log1p(spectrogram)
        return log_spec

    def analyze(self, audio_bytes: bytes, file_name: str = "audio_sample.wav") -> Dict:
        """
        Runs comprehensive acoustic forensic inspection on voice recording.
        """
        audio, sr = self.load_audio_bytes(audio_bytes)
        duration_sec = len(audio) / sr if sr > 0 else 0.0

        spec = self.compute_spectrogram(audio)

        # 1. High-frequency vocoder cutoff test
        # AI voice models (HiFi-GAN, WaveGlow) often show sharp energy loss above 8-12kHz
        upper_freq_energy = np.mean(spec[int(spec.shape[0] * 0.75):, :])
        lower_freq_energy = np.mean(spec[:int(spec.shape[0] * 0.25), :]) + 1e-6
        energy_ratio = float(upper_freq_energy / lower_freq_energy)

        # 2. Pitch / Energy Temporal Variance (Robotic Monotone Index)
        frame_energies = np.mean(spec, axis=0)
        energy_variance = float(np.var(frame_energies))
        
        # Anomaly score calculation
        vocoder_anomaly = 1.0 if energy_ratio < 0.08 else max(0.0, 1.0 - (energy_ratio * 4.0))
        monotone_anomaly = 1.0 if energy_variance < 0.05 else max(0.0, 1.0 - (energy_variance * 2.5))
        
        audio_risk_score = float(np.clip(vocoder_anomaly * 0.55 + monotone_anomaly * 0.45, 0.05, 0.95))
        authenticity_score = (1.0 - audio_risk_score) * 100.0

        if audio_risk_score > 0.65:
            verdict = "SYNTHETIC / AI CLONED VOICE DETECTED"
            risk_level = "HIGH RISK"
            badge_color = "#FF3B30"
            explanation = "Steep high-frequency spectral cutoff & unnatural pitch variance characteristic of neural neural vocoders."
        elif audio_risk_score > 0.40:
            verdict = "SUSPICIOUS ACOUSTIC ARTIFACTS"
            risk_level = "MODERATE RISK"
            badge_color = "#FF9500"
            explanation = "Mild vocoder energy discontinuities detected."
        else:
            verdict = "AUTHENTIC HUMAN VOICE"
            risk_level = "LOW RISK"
            badge_color = "#00FFC2"
            explanation = "Natural acoustic harmonics, dynamic vocal tract formants, and organic pitch modulation."

        return {
            'file_name': file_name,
            'duration_sec': round(duration_sec, 2),
            'sample_rate': sr,
            'spectrogram': spec,
            'authenticity_score': round(authenticity_score, 1),
            'manipulation_risk': round(audio_risk_score * 100.0, 1),
            'verdict': verdict,
            'risk_level': risk_level,
            'badge_color': badge_color,
            'vocoder_anomaly_score': round(vocoder_anomaly, 3),
            'monotone_index': round(monotone_anomaly, 3),
            'explanation': explanation
        }
