"""
Pretrained Vision Transformer (ViT) Forensic Classifier Subsystem
Integrates CommunityForensics-DeepfakeDet-ViT (CVPR 2025, trained on 2.7M samples
across 4,803 generators including StyleGAN1/2/3 and Diffusion) for high-accuracy inference.
"""

from typing import Optional
import numpy as np
from PIL import Image


class ViTForensicClassifier:
    """
    Wrapper around HuggingFace Vision Transformer deepfake detector.
    Falls back gracefully if torch/transformers are unavailable.
    """

    MODEL_ID = "buildborderless/CommunityForensics-DeepfakeDet-ViT"

    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.available = False
        self._load()

    def _load(self):
        try:
            import torch
            from transformers import ViTForImageClassification, ViTImageProcessor

            self._torch = torch
            try:
                self.processor = ViTImageProcessor.from_pretrained(self.model_id, local_files_only=True)
                self.model = ViTForImageClassification.from_pretrained(self.model_id, local_files_only=True)
            except Exception:
                self.processor = ViTImageProcessor.from_pretrained(self.model_id)
                self.model = ViTForImageClassification.from_pretrained(self.model_id)

            self.model.eval()
            self.available = True
            print(f"[VeriFace] Loaded ViT forensic backbone: {self.model_id}")
        except Exception as exc:
            print(f"[VeriFace] Warning: ViT forensic backbone unavailable ({exc}). Using EfficientNet only.")
            self.available = False

    def predict_prob(self, image_rgb: np.ndarray) -> Optional[float]:
        """
        Returns synthetic/deepfake probability in [0.0, 1.0], or None if unavailable.
        """
        if not self.available or image_rgb is None or image_rgb.size == 0:
            return None

        pil_img = Image.fromarray(image_rgb.astype(np.uint8)).convert("RGB")
        inputs = self.processor(pil_img, return_tensors="pt")
        with self._torch.no_grad():
            logits = self.model(**inputs).logits
        return float(self._torch.sigmoid(logits).item())
