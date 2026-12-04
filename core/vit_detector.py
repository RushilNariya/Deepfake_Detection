"""
Pretrained Vision Transformer (ViT) Forensic Classifier Subsystem
Integrates CommunityForensics-DeepfakeDet-ViT (CVPR 2025, trained on 2.7M samples
across 4,803 generators including StyleGAN1/2/3 and Diffusion) for high-accuracy inference.

Uses lightweight ONNX Runtime (83 MB FP32 model, no PyTorch required at runtime)
with automatic fallback to HuggingFace Transformers + PyTorch if ONNX Runtime is absent.
"""

from typing import Optional
import numpy as np
from PIL import Image


class ViTForensicClassifier:
    """
    Lightweight deepfake classifier backed by CommunityForensics-DeepfakeDet-ViT.
    """

    MODEL_ID = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
    ONNX_FILE = "onnx/model.onnx"
    _MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    _STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        self.backend = None
        self.session = None
        self.input_name = None
        self.model = None
        self.processor = None
        self.available = False
        self._load()

    def _load(self):
        # 1. Preferred lightweight ONNX Runtime path (ideal for Streamlit Cloud / CPU)
        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            try:
                onnx_path = hf_hub_download(self.model_id, self.ONNX_FILE, local_files_only=True)
            except Exception:
                onnx_path = hf_hub_download(self.model_id, self.ONNX_FILE)

            self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self.input_name = self.session.get_inputs()[0].name
            self.backend = "onnx"
            self.available = True
            print(f"[VeriFace] Loaded ViT forensic backbone (ONNX): {self.model_id}")
            return
        except Exception:
            pass

        # 2. Fallback to PyTorch + Transformers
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
            self.backend = "torch"
            self.available = True
            print(f"[VeriFace] Loaded ViT forensic backbone (PyTorch): {self.model_id}")
        except Exception as exc:
            print(f"[VeriFace] Warning: ViT forensic backbone unavailable ({exc}). Using EfficientNet only.")
            self.available = False

    def _preprocess_onnx(self, pil_img: Image.Image) -> np.ndarray:
        """Matches CLIPImageProcessor: bicubic shortest_edge=440, center_crop=384, normalize."""
        w, h = pil_img.size
        if w <= h:
            new_w = 440
            new_h = int(round(h * (440 / w)))
        else:
            new_h = 440
            new_w = int(round(w * (440 / h)))

        resized = pil_img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        left = (new_w - 384) // 2
        top = (new_h - 384) // 2
        cropped = resized.crop((left, top, left + 384, top + 384))

        arr = np.asarray(cropped, dtype=np.float32) / 255.0
        arr = (arr - self._MEAN) / self._STD
        return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    def predict_prob(self, image_rgb: np.ndarray) -> Optional[float]:
        """
        Returns synthetic/deepfake probability in [0.0, 1.0], or None if unavailable.
        """
        if not self.available or image_rgb is None or image_rgb.size == 0:
            return None

        pil_img = Image.fromarray(image_rgb.astype(np.uint8)).convert("RGB")
        if self.backend == "onnx":
            tensor = self._preprocess_onnx(pil_img)
            logits = self.session.run(None, {self.input_name: tensor})[0]
            logit = float(logits.reshape(-1)[0])
            return float(1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0))))

        inputs = self.processor(pil_img, return_tensors="pt")
        with self._torch.no_grad():
            logits = self.model(**inputs).logits
        return float(self._torch.sigmoid(logits).item())
