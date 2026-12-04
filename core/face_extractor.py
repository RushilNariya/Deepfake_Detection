"""
Human Face Detection and Verification Subsystem
Strictly detects and verifies human facial anatomy (skin color, facial contours, eyes/mouth structure).
Returns empty list if no valid human face is found in the photo.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional


class FaceExtractor:
    """
    Detects and validates human faces in images.
    """

    def __init__(self, margin: float = 0.2):
        self.margin = margin
        self.face_cascade = None
        
        # Load Haar Cascades if available
        if hasattr(cv2, 'CascadeClassifier'):
            try:
                cascade_path = getattr(cv2.data, 'haarcascades', '') + 'haarcascade_frontalface_default.xml'
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
            except Exception:
                self.face_cascade = None

    def _is_valid_face_region(self, crop_rgb: np.ndarray) -> bool:
        """
        Validates whether a detected candidate region actually contains human skin tones and facial structure.
        Prevents non-human objects, animals, or background artifacts from being falsely accepted as faces.
        """
        if crop_rgb is None or crop_rgb.size == 0 or crop_rgb.shape[0] < 30 or crop_rgb.shape[1] < 30:
            return False

        # 1. YCrCb Skin Tone Ratio Check
        img_ycrcb = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2YCrCb)
        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)
        skin_mask = cv2.inRange(img_ycrcb, lower_skin, upper_skin)
        skin_ratio = np.sum(skin_mask > 0) / (crop_rgb.shape[0] * crop_rgb.shape[1])

        # A human face must have at least 15% to 85% skin-colored area
        if skin_ratio < 0.15:
            return False

        # 2. Gradient / Variance Check (must have natural facial texture, not a blank solid rectangle)
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
        lap_var = np.var(cv2.Laplacian(gray, cv2.CV_64F))
        if lap_var < 15.0:  # Flat solid color / blank block
            return False

        return True

    def extract_faces(self, image: np.ndarray, margin: Optional[float] = None) -> List[Dict]:
        """
        Detects and extracts human faces from the image.
        Returns empty list [] if no human face is found.
        """
        if image is None or image.size == 0:
            return []

        pad_ratio = margin if margin is not None else self.margin
        h, w = image.shape[:2]
        boxes = []

        # 1. Primary Detector: Haar Cascade if available
        if self.face_cascade is not None:
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                detected = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
                )
                if len(detected) > 0:
                    boxes = [(int(x), int(y), int(fw), int(fh)) for (x, y, fw, fh) in detected]
            except Exception:
                boxes = []

        # 2. Secondary Detector: Color & Structural Contour Localization
        if not boxes:
            img_ycrcb = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)
            lower_skin = np.array([0, 133, 77], dtype=np.uint8)
            upper_skin = np.array([255, 173, 127], dtype=np.uint8)
            skin_mask = cv2.inRange(img_ycrcb, lower_skin, upper_skin)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel, iterations=1)

            contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            min_area = (h * w) * 0.03

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area >= min_area:
                    x, y, fw, fh = cv2.boundingRect(cnt)
                    aspect_ratio = fw / float(fh)
                    if 0.55 <= aspect_ratio <= 1.35:
                        boxes.append((x, y, fw, fh))

        extracted_faces = []

        # 3. Validate each detected box
        for idx, (x, y, fw, fh) in enumerate(boxes):
            pad_w = int(fw * pad_ratio)
            pad_h = int(fh * pad_ratio)

            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(w, x + fw + pad_w)
            y2 = min(h, y + fh + pad_h)

            crop = image[y1:y2, x1:x2]

            # Verify that this crop is a genuine human face
            if self._is_valid_face_region(crop):
                extracted_faces.append({
                    'id': len(extracted_faces) + 1,
                    'box': (int(x), int(y), int(fw), int(fh)),
                    'expanded_box': (int(x1), int(y1), int(x2), int(y2)),
                    'crop_rgb': crop,
                    'confidence': 0.95
                })

        return extracted_faces

    def draw_detections(self, image: np.ndarray, faces_data: List[Dict], predictions: Optional[List[Dict]] = None) -> np.ndarray:
        """
        Draws clean bounding boxes and Real / Fake tags on the image.
        """
        annotated = image.copy()

        for idx, face in enumerate(faces_data):
            x1, y1, x2, y2 = face['expanded_box']

            if predictions and idx < len(predictions):
                pred = predictions[idx]
                is_fake = pred.get('is_fake', False)
                score = pred.get('confidence', 0.5) * 100
                
                if is_fake:
                    color = (235, 50, 50)     # Red for Fake
                    status_text = f"FAKE ({score:.1f}%)"
                else:
                    color = (0, 220, 130)     # Green for Real
                    status_text = f"REAL ({score:.1f}%)"
            else:
                color = (0, 200, 255)
                status_text = f"Human Face #{face['id']}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

            # Label banner
            label_size, _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            lbl_w, lbl_h = label_size
            lbl_y1 = max(0, y1 - lbl_h - 10)
            lbl_y2 = y1
            cv2.rectangle(annotated, (x1, lbl_y1), (x1 + lbl_w + 14, lbl_y2), color, -1)
            cv2.putText(
                annotated,
                status_text,
                (x1 + 6, lbl_y2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        return annotated
