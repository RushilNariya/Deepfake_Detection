"""
Generates synthetic and authentic voice wave samples for instant UI testing.
"""

import os
import wave
import struct
import numpy as np


def generate_audio_samples(output_dir: str = "assets/sample_audio"):
    os.makedirs(output_dir, exist_ok=True)
    sample_rate = 16000
    duration = 3.0  # 3 seconds
    num_samples = int(sample_rate * duration)

    # 1. Authentic Voice: Natural speech harmonics with pitch modulation & breathing noise
    t = np.linspace(0, duration, num_samples, endpoint=False)
    # Pitch modulation (fundamental frequency ~140Hz modulated gently)
    f0 = 140.0 + 15.0 * np.sin(2 * np.pi * 1.2 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sample_rate

    # Harmonics (Formants F1, F2, F3)
    signal_real = (
        0.5 * np.sin(phase) +
        0.3 * np.sin(2 * phase) +
        0.15 * np.sin(3 * phase) +
        0.08 * np.sin(4 * phase) +
        0.04 * np.random.normal(0, 0.05, num_samples)  # Natural breath turbulence
    )
    # Normalize to int16
    signal_real = np.clip(signal_real / np.max(np.abs(signal_real)), -1.0, 1.0)
    int_real = (signal_real * 32767).astype(np.int16)

    path_real = os.path.join(output_dir, "sample_authentic_voice.wav")
    with wave.open(path_real, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int_real.tobytes())

    # 2. Synthetic Cloned Voice: Flat robotic monotone with sharp 4kHz vocoder cutoff
    f_synth = 140.0  # Monotone flat frequency
    phase_synth = 2 * np.pi * f_synth * t
    signal_synth = (
        0.6 * np.sin(phase_synth) +
        0.35 * np.sin(2 * phase_synth) +
        0.05 * np.sin(3 * phase_synth)
    )
    # Normalize to int16
    signal_synth = np.clip(signal_synth / np.max(np.abs(signal_synth)), -1.0, 1.0)
    int_synth = (signal_synth * 32767).astype(np.int16)

    path_synth = os.path.join(output_dir, "sample_ai_cloned_voice.wav")
    with wave.open(path_synth, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int_synth.tobytes())

    print(f"[VeriFace Audio] Sample voice files generated in: {output_dir}")


if __name__ == "__main__":
    generate_audio_samples()
