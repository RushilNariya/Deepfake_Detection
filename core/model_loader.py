"""
Model Loader & Neural Architecture Subsystem
Constructs and loads EfficientNet / MobileNetV2 deepfake detection architectures.
Supports modern Keras 3 / TensorFlow 2.x formats (.keras and .h5).
"""

import os
import numpy as np
import tensorflow as tf
from typing import Tuple, Optional


class DeepfakeModel:
    """
    Deep Learning Vision Classifier for Synthetic Facial Artifact Detection.
    """

    def __init__(self, model_path: Optional[str] = None, input_shape: Tuple[int, int, int] = (224, 224, 3)):
        self.input_shape = input_shape
        self.model_path = model_path
        self.model = self._load_or_build_model()

    def _build_architecture(self) -> tf.keras.Model:
        """
        Builds an EfficientNetB0 transfer learning architecture
        with Spatial Attention & Dense Classification head.
        """
        # Load pre-trained EfficientNetB0 backbone (ImageNet weights)
        base_model = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights='imagenet',
            input_shape=self.input_shape
        )
        base_model.trainable = False  # Freeze for transfer learning

        inputs = tf.keras.Input(shape=self.input_shape, name="face_input")
        
        # Preprocessing layer for EfficientNet
        x = tf.keras.applications.efficientnet.preprocess_input(inputs)
        features = base_model(x, training=False)

        # Spatial feature pooling & dense classification head
        gap = tf.keras.layers.GlobalAveragePooling2D(name="gap")(features)
        gmp = tf.keras.layers.GlobalMaxPooling2D(name="gmp")(features)
        merged = tf.keras.layers.Concatenate(name="concat_pools")([gap, gmp])
        
        dense1 = tf.keras.layers.Dense(256, activation='relu', name="dense_features")(merged)
        drop1 = tf.keras.layers.Dropout(0.4, name="dropout_1")(dense1)
        dense2 = tf.keras.layers.Dense(64, activation='relu', name="dense_refined")(drop1)
        drop2 = tf.keras.layers.Dropout(0.2, name="dropout_2")(dense2)
        
        # Binary output: 0.0 = Real / Authentic, 1.0 = Deepfake / Synthetic
        outputs = tf.keras.layers.Dense(1, activation='sigmoid', name="fake_probability")(drop2)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="VeriFace_EfficientNet")
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        return model

    def unfreeze_top_layers(self, num_layers: int = 40, learning_rate: float = 2e-5):
        """
        Unfreezes the top convolutional layers of the EfficientNetB0 backbone
        (keeping BatchNormalization layers frozen for stability) for fine-tuning.
        """
        backbone = next((l for l in self.model.layers if isinstance(l, tf.keras.Model)), None)
        if backbone is None:
            return
        backbone.trainable = True
        cutoff = max(0, len(backbone.layers) - num_layers)
        for idx, layer in enumerate(backbone.layers):
            if idx < cutoff or isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = True

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )

    def _load_or_build_model(self) -> tf.keras.Model:
        """
        Loads saved model from disk or initializes a pre-trained architecture.
        """
        if self.model_path and os.path.exists(self.model_path):
            try:
                print(f"[VeriFace] Loading saved model weights from: {self.model_path}")
                return tf.keras.models.load_model(self.model_path, compile=False)
            except Exception as e:
                print(f"[VeriFace] Warning: Could not load saved model ({e}). Initializing fresh architecture...")
        
        # Initialize architecture
        model = self._build_architecture()
        return model

    def preprocess_face(self, face_rgb: np.ndarray) -> np.ndarray:
        """
        Resizes and normalizes face crop for model inference.
        """
        resized = cv2_resize(face_rgb, (self.input_shape[1], self.input_shape[0]))
        # Keep RGB float32 in [0, 255] for EfficientNet's internal preprocess_input
        expanded = np.expand_dims(resized.astype(np.float32), axis=0)
        return expanded

    def predict(self, face_rgb: np.ndarray) -> Tuple[float, str, float]:
        """
        Predicts whether a cropped face is Real or Fake.

        Returns:
            (fake_probability, label, confidence)
        """
        tensor = self.preprocess_face(face_rgb)
        raw_pred = self.model.predict(tensor, verbose=0)
        fake_prob = float(raw_pred[0][0])
        
        # Classification threshold
        if fake_prob >= 0.50:
            label = "DEEPFAKE"
            confidence = fake_prob
        else:
            label = "AUTHENTIC"
            confidence = 1.0 - fake_prob

        return fake_prob, label, confidence

    def save(self, target_path: str):
        """
        Saves model weights and architecture to disk.
        """
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        self.model.save(target_path)
        print(f"[VeriFace] Model saved successfully to: {target_path}")


def cv2_resize(img: np.ndarray, dsize: Tuple[int, int]) -> np.ndarray:
    """Helper to resize numpy array safely"""
    import cv2
    return cv2.resize(img, dsize, interpolation=cv2.INTER_AREA)
