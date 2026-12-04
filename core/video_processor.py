"""
Video Forensic Analysis Subsystem
Performs frame-by-frame deepfake inspection, temporal consistency tracking, and anomalous frame timeline mapping.
"""

import os
import cv2
import tempfile
import numpy as np
from typing import Dict, List, Callable, Optional


class VideoProcessor:
    """
    Analyzes video media for temporal flickering, synthetic face swaps, and manipulation timelines.
    """

    def __init__(self, detector):
        self.detector = detector

    def process_video(
        self,
        video_bytes: bytes,
        sample_fps: float = 1.0,
        max_frames: int = 30,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> Dict:
        """
        Extracts frames from video buffer and executes temporal forensic analysis.

        Args:
            video_bytes: Raw binary bytes of uploaded video
            sample_fps: Target frame sampling rate per second
            max_frames: Upper limit of frames to analyze for fast interactive response
            progress_callback: Optional callback for UI progress bar

        Returns:
            Dict containing video metrics, temporal timeline, and suspicious frames.
        """
        # Write to temporary file for OpenCV VideoCapture
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(video_bytes)
            tmp_path = tmp_file.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise ValueError("Unable to decode video format.")

        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / orig_fps if orig_fps > 0 else 0.0

        # Calculate frame sampling step
        step = max(1, int(orig_fps / sample_fps))
        
        frame_idx = 0
        analyzed_records = []
        sampled_count = 0

        while cap.isOpened() and sampled_count < max_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                sampled_count += 1
                timestamp = frame_idx / orig_fps
                
                if progress_callback:
                    pct = min(1.0, sampled_count / max_frames)
                    progress_callback(pct, f"Analyzing frame {sampled_count}/{max_frames} at {timestamp:.1f}s...")

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                
                # Run detector on this frame
                diag = self.detector.analyze_image(frame_rgb, file_name=f"frame_{frame_idx:04d}.jpg")
                
                record = {
                    'frame_index': frame_idx,
                    'timestamp_sec': round(timestamp, 2),
                    'timestamp_str': f"{int(timestamp//60):02d}:{int(timestamp%60):02d}.{int((timestamp%1)*10):01d}",
                    'faces_detected': diag['faces_detected'],
                    'manipulation_risk': diag['manipulation_risk'],
                    'authenticity_score': diag['authenticity_score'],
                    'is_fake': diag['manipulation_risk'] >= 50.0,
                    'annotated_frame': diag['annotated_image'],
                    'per_face_results': diag['per_face_results']
                }
                analyzed_records.append(record)

            frame_idx += 1

        cap.release()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

        if not analyzed_records:
            raise ValueError("No valid frames could be extracted from video.")

        # Aggregate video statistics
        risks = [r['manipulation_risk'] for r in analyzed_records]
        avg_risk = float(np.mean(risks))
        peak_risk = float(np.max(risks))
        fake_frame_ratio = float(np.mean([1.0 if r['is_fake'] else 0.0 for r in analyzed_records]))

        # Find top 3 most suspicious frames
        sorted_records = sorted(analyzed_records, key=lambda x: x['manipulation_risk'], reverse=True)
        suspicious_frames = sorted_records[:3]

        if fake_frame_ratio >= 0.35 or peak_risk >= 75.0:
            overall_verdict = "DEEPFAKE / SYNTHETIC VIDEO DETECTED"
            risk_level = "HIGH RISK"
            badge_color = "#FF3B30"
        elif fake_frame_ratio >= 0.15 or peak_risk >= 50.0:
            overall_verdict = "SUSPICIOUS VIDEO (TEMPORAL ANOMALIES)"
            risk_level = "MODERATE RISK"
            badge_color = "#FF9500"
        else:
            overall_verdict = "AUTHENTIC VIDEO STREAM"
            risk_level = "LOW RISK"
            badge_color = "#00FFC2"

        return {
            'duration_sec': round(duration_sec, 2),
            'total_video_frames': total_frames,
            'sampled_frames_count': len(analyzed_records),
            'timeline': analyzed_records,
            'avg_manipulation_risk': round(avg_risk, 1),
            'peak_manipulation_risk': round(peak_risk, 1),
            'fake_frame_ratio': round(fake_frame_ratio * 100.0, 1),
            'verdict': overall_verdict,
            'risk_level': risk_level,
            'badge_color': badge_color,
            'suspicious_frames': suspicious_frames
        }
