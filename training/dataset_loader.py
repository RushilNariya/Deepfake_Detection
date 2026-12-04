"""
Dataset Loader & Preprocessor Subsystem
Handles custom dataset ingestion, real/fake folder loading, and dynamic synthetic artifact augmentation.
"""

import os
import io
import cv2
import glob
import numpy as np
import tensorflow as tf
from PIL import Image
from typing import Tuple, List, Optional


class DatasetLoader:
    """
    Loads and preprocesses real vs fake facial image datasets.
    """

    def __init__(self, target_size: Tuple[int, int] = (224, 224), batch_size: int = 32):
        self.target_size = target_size
        self.batch_size = batch_size

    def create_synthetic_toy_dataset(self, num_samples: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates synthetic benchmark dataset for quick local verification and pipeline testing.
        """
        print(f"[VeriFace Dataset] Synthesizing {num_samples} local calibration test samples...")
        images = []
        labels = []

        for i in range(num_samples):
            # Base face canvas
            canvas = np.ones((self.target_size[0], self.target_size[1], 3), dtype=np.uint8) * 180
            
            # Draw facial structure
            cv2.ellipse(canvas, (112, 120), (70, 90), 0, 0, 360, (210, 180, 140), -1)
            # Eyes
            cv2.circle(canvas, (85, 100), 12, (255, 255, 255), -1)
            cv2.circle(canvas, (85, 100), 6, (40, 20, 10), -1)
            cv2.circle(canvas, (140, 100), 12, (255, 255, 255), -1)
            cv2.circle(canvas, (140, 100), 6, (40, 20, 10), -1)
            # Mouth
            cv2.ellipse(canvas, (112, 160), (25, 10), 0, 0, 180, (180, 60, 60), -1)

            if i % 2 == 0:
                # Real sample: add natural noise & texture
                noise = np.random.normal(0, 8, canvas.shape).astype(np.int16)
                real_face = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                images.append(real_face)
                labels.append(0)  # Real
            else:
                # Fake sample: add boundary blur / synthetic seam & color shift
                fake_face = canvas.copy()
                # Synthetic blur zone around mouth/eyes
                fake_face[140:180, 80:150] = cv2.GaussianBlur(fake_face[140:180, 80:150], (15, 15), 0)
                fake_face = cv2.addWeighted(fake_face, 0.9, np.roll(fake_face, 2, axis=2), 0.1, 0)
                images.append(fake_face)
                labels.append(1)  # Fake

        return np.array(images, dtype=np.float32), np.array(labels, dtype=np.float32)

    def load_from_directory(self, data_dir: str, val_split: float = 0.2):
        """
        Loads dataset from standard directory structure:
        data_dir/
          ├── real/
          └── fake/
        """
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

        # Ensure deterministic label mapping: real -> 0, fake -> 1
        has_real_fake = (
            os.path.isdir(os.path.join(data_dir, "real"))
            and os.path.isdir(os.path.join(data_dir, "fake"))
        )
        class_names = ["real", "fake"] if has_real_fake else None

        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            class_names=class_names,
            validation_split=val_split,
            subset="training",
            seed=42,
            image_size=self.target_size,
            batch_size=self.batch_size,
            label_mode='binary'
        )

        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            class_names=class_names,
            validation_split=val_split,
            subset="validation",
            seed=42,
            image_size=self.target_size,
            batch_size=self.batch_size,
            label_mode='binary'
        )

        return train_ds, val_ds

    def load_stylegan_hf_parquet(
        self,
        repo_id: str = "TheKernel01/140k-Real-and-Fake-Faces",
        filename: str = "data/validation-00000-of-00002.parquet",
        max_samples: Optional[int] = 6000,
        crop_faces: bool = True,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Loads balanced Real (FFHQ, label=0) vs StyleGAN Fake (label=1) face images
        from a HuggingFace Parquet shard. Optionally applies FaceExtractor so
        training crops match the inference pipeline.
        """
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        from core.face_extractor import FaceExtractor

        parquet_path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        table = pq.ParquetFile(parquet_path).read(columns=["image", "label"])
        df = table.to_pandas()

        if max_samples is not None and max_samples < len(df):
            import pandas as pd
            per_class = max_samples // 2
            real_df = df[df["label"] == 0].sample(n=min(per_class, (df["label"] == 0).sum()), random_state=seed)
            fake_df = df[df["label"] == 1].sample(n=min(per_class, (df["label"] == 1).sum()), random_state=seed)
            df = pd.concat([real_df, fake_df], ignore_index=True)
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

        extractor = FaceExtractor() if crop_faces else None
        images: List[np.ndarray] = []
        labels: List[float] = []
        target_wh = (self.target_size[1], self.target_size[0])

        for _, row in df.iterrows():
            raw_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
            img_rgb = np.array(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
            if extractor is not None:
                faces = extractor.extract_faces(img_rgb)
                if faces:
                    img_rgb = faces[0]["crop_rgb"]
            resized = cv2.resize(img_rgb, target_wh, interpolation=cv2.INTER_AREA)
            images.append(resized)
            labels.append(float(row["label"]))

        return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.float32)
