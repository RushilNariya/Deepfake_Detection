"""
Forensic Audit Report Generator Subsystem
Builds exportable, printable HTML forensic intelligence audit certificates.
"""

import base64
import io
import datetime
from PIL import Image
import numpy as np
from typing import Dict


class ReportGenerator:
    """
    Generates structured HTML / PDF-ready forensic investigation certificates.
    """

    @staticmethod
    def _numpy_to_base64(img_array: np.ndarray) -> str:
        """Converts RGB numpy array to base64 data URI."""
        pil_img = Image.fromarray(img_array)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG', quality=85)
        b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        return f"data:image/jpeg;base64,{b64}"

    @classmethod
    def generate_html_report(cls, diagnostic: Dict) -> str:
        """
        Produces a cyber-forensic audit report document.
        """
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
        report_id = f"VF-{diagnostic['sha256'][:8].upper()}-{int(datetime.datetime.now().timestamp()) % 10000}"

        annotated_b64 = cls._numpy_to_base64(diagnostic['annotated_image'])
        
        # Face XAI evidence
        face_evidence_html = ""
        for face in diagnostic['per_face_results']:
            face_id = face['face_id']
            face_status = face['label']
            face_prob = face['fused_risk_score'] * 100
            gradcam_b64 = cls._numpy_to_base64(face['gradcam_overlay'])
            crop_b64 = cls._numpy_to_base64(face['crop_rgb'])

            face_evidence_html += f"""
            <div class="evidence-card">
                <h3>Face ROI #{face_id} &mdash; <span style="color: {'#ff3b30' if face['is_fake'] else '#00ffc2'};">{face_status} ({face_prob:.1f}% Risk)</span></h3>
                <div class="img-row">
                    <div>
                        <p>Cropped ROI</p>
                        <img src="{crop_b64}" alt="Face Crop" />
                    </div>
                    <div>
                        <p>Grad-CAM XAI Attention</p>
                        <img src="{gradcam_b64}" alt="GradCAM Overlay" />
                    </div>
                </div>
            </div>
            """

        fft_b64 = cls._numpy_to_base64(diagnostic['global_fft']['spectrum_image'])
        ela_b64 = cls._numpy_to_base64(diagnostic['global_ela']['thermal_heatmap'])

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>VeriFace Forensic Audit Report - {report_id}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background-color: #0b0f19;
            color: #f0f4f8;
            margin: 0;
            padding: 40px;
        }}
        .report-box {{
            max-width: 900px;
            margin: 0 auto;
            background-color: #131c2e;
            border-radius: 12px;
            padding: 30px;
            border: 1px solid #24344d;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 2px solid #00ffc2;
            padding-bottom: 20px;
        }}
        .logo {{
            font-size: 24px;
            font-weight: 800;
            color: #00ffc2;
            letter-spacing: 1px;
        }}
        .meta-table {{
            width: 100%;
            margin: 20px 0;
            border-collapse: collapse;
        }}
        .meta-table td {{
            padding: 8px 12px;
            border-bottom: 1px solid #1f2b3e;
            font-size: 14px;
        }}
        .verdict-banner {{
            background: rgba(255, 255, 255, 0.05);
            border-left: 6px solid {diagnostic['badge_color']};
            padding: 20px;
            border-radius: 6px;
            margin: 25px 0;
        }}
        .score {{
            font-size: 36px;
            font-weight: 900;
            color: {diagnostic['badge_color']};
        }}
        .evidence-card {{
            background: #0d1424;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
            border: 1px solid #1c2738;
        }}
        .img-row {{
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
        }}
        .img-row div {{
            flex: 1;
            text-align: center;
        }}
        .img-row img {{
            max-width: 100%;
            height: auto;
            border-radius: 6px;
            border: 1px solid #2b394f;
        }}
        .footer {{
            margin-top: 40px;
            text-align: center;
            font-size: 12px;
            color: #718096;
            border-top: 1px solid #1f2b3e;
            padding-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="report-box">
        <div class="header">
            <div>
                <div class="logo">VERIFACE FORENSIC INTELLIGENCE</div>
                <div style="font-size: 13px; color: #a0aec0;">Digital Media Authenticity & Deepfake Audit Report</div>
            </div>
            <div style="text-align: right; font-size: 13px;">
                <div><strong>Certificate:</strong> {report_id}</div>
                <div><strong>Date:</strong> {timestamp}</div>
            </div>
        </div>

        <div class="verdict-banner">
            <div style="font-size: 13px; text-transform: uppercase; color: #a0aec0; letter-spacing: 1px;">Overall Forensic Assessment</div>
            <div class="score">{diagnostic['verdict']}</div>
            <p>Authenticity Confidence: <strong>{diagnostic['authenticity_score']}%</strong> | Manipulation Risk: <strong>{diagnostic['manipulation_risk']}%</strong> ({diagnostic['risk_level']})</p>
        </div>

        <table class="meta-table">
            <tr>
                <td><strong>File Name:</strong> {diagnostic['file_name']}</td>
                <td><strong>Resolution:</strong> {diagnostic['resolution']}</td>
            </tr>
            <tr>
                <td><strong>Faces Detected:</strong> {diagnostic['faces_detected']}</td>
                <td><strong>SHA-256 Hash:</strong> <code>{diagnostic['sha256'][:32]}...</code></td>
            </tr>
        </table>

        <h2>Annotated Localization</h2>
        <div style="text-align: center; margin-bottom: 25px;">
            <img src="{annotated_b64}" style="max-width: 100%; border-radius: 8px; border: 1px solid #24344d;" />
        </div>

        <h2>Explainable AI (XAI) & Facial Artifacts</h2>
        {face_evidence_html}

        <h2>Frequency & Compression Forensics</h2>
        <div class="img-row">
            <div>
                <p><strong>2D FFT Spectral Distribution</strong></p>
                <img src="{fft_b64}" />
                <p style="font-size: 12px; color: #a0aec0;">{diagnostic['global_fft']['explanation']}</p>
            </div>
            <div>
                <p><strong>Error Level Analysis (ELA)</strong></p>
                <img src="{ela_b64}" />
                <p style="font-size: 12px; color: #a0aec0;">{diagnostic['global_ela']['status']}</p>
            </div>
        </div>

        <div class="footer">
            <p>Generated automatically by VeriFace AI Forensic Engine. This report provides scientific visual & algorithmic provenance analysis.</p>
        </div>
    </div>
</body>
</html>
        """
        return html
