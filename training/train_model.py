"""
Model Training & Transfer Learning Pipeline
Fine-tunes EfficientNetB0 architecture on Real (FFHQ) vs StyleGAN Synthetic Faces
with Forensic Data Augmentation, Two-Stage Fine-Tuning, and Learning Rate Scheduling.
"""

import os
import sys
import json
import datetime
import argparse
import numpy as np

# Ensure project root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tensorflow as tf
from core.model_loader import DeepfakeModel
from training.dataset_loader import DatasetLoader


def augment_training_image(image: tf.Tensor, label: tf.Tensor):
    """
    Applies forensic-safe augmentations so the CNN learns StyleGAN facial artifacts
    rather than overfitting to resolution or JPEG compression headers.
    """
    img = tf.cast(image, tf.uint8)
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_jpeg_quality(img, min_jpeg_quality=72, max_jpeg_quality=98)
    img = tf.cast(img, tf.float32)
    img = tf.image.random_brightness(img, max_delta=12.0)
    img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, label


def build_tf_dataset(X: np.ndarray, y: np.ndarray, batch_size: int, training: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(buffer_size=min(len(X), 4096), seed=42, reshuffle_each_iteration=True)
        ds = ds.map(augment_training_image, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda img, lbl: (tf.cast(img, tf.float32), lbl), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train(
    data_dir: str = None,
    dataset_mode: str = "stylegan",
    max_samples: int = 10000,
    epochs: int = 4,
    fine_tune_epochs: int = 6,
    batch_size: int = 32,
    output_model_path: str = "models/veriface_efficientnet.keras",
):
    print("=" * 70)
    print("VeriFace AI - StyleGAN Deepfake Model Training & Fine-Tuning Pipeline")
    print("=" * 70)

    loader = DatasetLoader(target_size=(224, 224), batch_size=batch_size)

    if data_dir and os.path.exists(data_dir):
        print(f"[Training] Loading dataset from directory: {data_dir}")
        train_ds, val_ds = loader.load_from_directory(data_dir)
        dataset_source = f"directory:{data_dir}"
    elif dataset_mode == "stylegan":
        print(f"[Training] Loading Real (FFHQ) vs StyleGAN dataset (max_samples={max_samples})...")
        X, y = loader.load_stylegan_hf_parquet(
            repo_id="TheKernel01/140k-Real-and-Fake-Faces",
            filename="data/validation-00000-of-00002.parquet",
            max_samples=max_samples,
            crop_faces=True,
        )
        split = int(len(X) * 0.85)
        X_train, y_train = X[:split], y[:split]
        X_val, y_val = X[split:], y[split:]
        print(f"[Training] Train samples: {len(X_train)}, Val samples: {len(X_val)}")
        train_ds = build_tf_dataset(X_train, y_train, batch_size=batch_size, training=True)
        val_ds = build_tf_dataset(X_val, y_val, batch_size=batch_size, training=False)
        dataset_source = "TheKernel01/140k-Real-and-Fake-Faces (FFHQ vs StyleGAN)"
    else:
        print("[Training] Using synthetic calibration toy dataset...")
        X, y = loader.create_synthetic_toy_dataset(num_samples=200)
        split = int(len(X) * 0.8)
        train_ds = build_tf_dataset(X[:split], y[:split], batch_size=batch_size, training=True)
        val_ds = build_tf_dataset(X[split:], y[split:], batch_size=batch_size, training=False)
        dataset_source = "synthetic_toy"

    # Initialize fresh EfficientNetB0 architecture
    model_wrapper = DeepfakeModel(input_shape=(224, 224, 3))
    model = model_wrapper.model

    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(filepath=output_model_path, monitor='val_loss', save_best_only=True),
    ]

    print(f"\n[Training - Stage 1] Training classification head for {epochs} epochs (backbone frozen)...")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    history2 = None
    if fine_tune_epochs > 0:
        print(f"\n[Training - Stage 2] Fine-tuning top 40 EfficientNetB0 layers for {fine_tune_epochs} epochs...")
        model_wrapper.unfreeze_top_layers(num_layers=40, learning_rate=2e-5)
        model = model_wrapper.model
        best_stage1_val = float(min(history1.history['val_loss']))
        ft_callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, min_lr=1e-6),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=output_model_path,
                monitor='val_loss',
                save_best_only=True,
                initial_value_threshold=best_stage1_val,
            ),
        ]
        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=fine_tune_epochs,
            callbacks=ft_callbacks,
        )

    # Load best checkpoint saved by ModelCheckpoint if available, then persist clean final weights
    if os.path.exists(output_model_path):
        model = tf.keras.models.load_model(output_model_path, compile=True)
    else:
        model.save(output_model_path)
    print(f"\n[Training] Best model weights saved to: {output_model_path}")

    final_hist = history2.history if history2 is not None else history1.history
    total_epochs = len(history1.history['loss']) + (len(history2.history['loss']) if history2 else 0)
    best_idx = int(np.argmin(final_hist['val_loss']))

    meta = {
        'model_name': 'VeriFace EfficientNetB0 StyleGAN Forensic Classifier',
        'dataset_source': dataset_source,
        'training_timestamp': datetime.datetime.now().isoformat(),
        'input_shape': [224, 224, 3],
        'epochs_completed': total_epochs,
        'final_train_loss': float(final_hist['loss'][best_idx]),
        'final_val_loss': float(final_hist['val_loss'][best_idx]),
        'final_train_accuracy': float(final_hist.get('accuracy', [0.0])[best_idx]),
        'final_val_accuracy': float(final_hist.get('val_accuracy', [0.0])[best_idx]),
        'final_val_auc': float(final_hist.get('val_auc', [0.0])[best_idx]),
    }

    meta_path = os.path.join(os.path.dirname(output_model_path), "model_metadata.json")
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=4)
    print(f"[Training] Model metadata saved to: {meta_path}")
    print(f"[Training] Best Val Accuracy: {meta['final_val_accuracy']:.4f}, Val AUC: {meta['final_val_auc']:.4f}")

    return history1, history2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VeriFace StyleGAN Deepfake Classifier")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to custom real/fake dataset folder")
    parser.add_argument("--dataset", type=str, default="stylegan", choices=["stylegan", "toy"], help="Dataset mode when --data_dir is omitted")
    parser.add_argument("--max_samples", type=int, default=10000, help="Max balanced samples from StyleGAN dataset")
    parser.add_argument("--epochs", type=int, default=4, help="Stage 1 head warmup epochs")
    parser.add_argument("--fine_tune_epochs", type=int, default=6, help="Stage 2 backbone fine-tuning epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--output", type=str, default="models/veriface_efficientnet.keras", help="Target model path")
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        dataset_mode=args.dataset,
        max_samples=args.max_samples,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        batch_size=args.batch_size,
        output_model_path=args.output,
    )
