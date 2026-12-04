"""
Model Evaluation and Benchmark Reporting Subsystem
Computes Confusion Matrices, ROC-AUC Curves, Precision, Recall, and F1-Scores.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# Ensure project root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.model_loader import DeepfakeModel
from training.dataset_loader import DatasetLoader


def evaluate(
    model_path: str = "models/veriface_efficientnet.keras",
    data_dir: str = None,
    dataset_mode: str = "stylegan",
    max_samples: int = 2000,
    output_dir: str = "models"
):
    print("=" * 70)
    print("VeriFace AI - Model Evaluation & Performance Benchmark")
    print("=" * 70)

    model_wrapper = DeepfakeModel(model_path=model_path)
    loader = DatasetLoader(target_size=(224, 224), batch_size=32)

    if data_dir and os.path.exists(data_dir):
        _, test_ds = loader.load_from_directory(data_dir)
        y_true = []
        y_pred_probs = []
        for images, labels in test_ds:
            preds = model_wrapper.model.predict(images, verbose=0)
            y_true.extend(labels.numpy().flatten())
            y_pred_probs.extend(preds.flatten())
    elif dataset_mode == "stylegan":
        print(f"[Evaluation] Evaluating on unseen StyleGAN test split ({max_samples} balanced samples)...")
        X, y = loader.load_stylegan_hf_parquet(
            repo_id="TheKernel01/140k-Real-and-Fake-Faces",
            filename="data/test-00000-of-00002.parquet",
            max_samples=max_samples,
            crop_faces=True,
        )
        y_true = y
        y_pred_probs = model_wrapper.model.predict(X.astype(np.float32), batch_size=32, verbose=0).flatten()
    else:
        print("[Evaluation] Using synthetic benchmark test split...")
        X, y = loader.create_synthetic_toy_dataset(num_samples=100)
        y_true = y
        y_pred_probs = model_wrapper.model.predict(X, verbose=0).flatten()

    y_true = np.array(y_true)
    y_pred_probs = np.array(y_pred_probs)
    y_pred_binary = (y_pred_probs >= 0.5).astype(int)

    # Classification Metrics
    report = classification_report(y_true, y_pred_binary, target_names=["Authentic", "Deepfake"], output_dict=True)
    print("\n[Evaluation] Classification Report:")
    print(classification_report(y_true, y_pred_binary, target_names=["Authentic", "Deepfake"]))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred_binary)
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    roc_auc = auc(fpr, tpr)

    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 1. Confusion Matrix Plot
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Authentic', 'Deepfake'], yticklabels=['Authentic', 'Deepfake'])
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    # 2. ROC Curve Plot
    axes[1].plot(fpr, tpr, color='#00FFC2', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[1].plot([0, 1], [0, 1], color='#FF3B30', lw=1.5, linestyle='--')
    axes[1].set_xlim([0.0, 1.0])
    axes[1].set_ylim([0.0, 1.05])
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('Receiver Operating Characteristic (ROC)')
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, "evaluation_benchmark.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n[Evaluation] Performance plots saved to: {plot_path}")

    return report, roc_auc


if __name__ == "__main__":
    evaluate()
