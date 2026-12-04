# 🛡️ AI Deepfake Face Detector

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-orange.svg)](https://tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-3.x-red.svg)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0-green.svg)](https://opencv.org/)

> **A Clean, Fast, Single-Page Human Face Authenticity Detector powered by Convolutional Neural Networks (EfficientNet Transfer Learning) & Explainable AI (Grad-CAM).**

---

## 🌟 How It Works

1. **Upload Any Photo:**
   - Upload any photo, selfie, or portrait (JPG, PNG, WEBP).
2. **Strict Human Face Verification:**
   - If the photo is non-human (e.g. car, landscape, animal, text) or does not contain a clear human face, the system informs you:
     > ⚠️ **"No human face found in this image! Please upload a proper photo containing a clear human face."**
3. **CNN Deepfake Classification:**
   - If a valid human face is found, the system isolates the face, runs the **EfficientNet CNN model**, and outputs:
     - 🟢 **REAL / AUTHENTIC** or 🔴 **FAKE / DEEPFAKE**
     - **Confidence Percentage (%)**
     - Side-by-side **Original Detected Face**, **Cropped Face**, and **Grad-CAM Attention Heatmap**.

---

## 🚀 Quickstart

### 1. Launch the Application:
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

### 2. Run Pipeline Tests:
```bash
python test_pipeline.py
```

---

## 🛠️ Project Structure

```
F:/SGP-2/
│
├── app.py                        # Clean 1-Page Streamlit Web Application
├── test_pipeline.py              # End-to-end verification script
├── requirements.txt              # Dependency specifications
│
├── core/
│   ├── detector.py               # Main pipeline orchestrator
│   ├── model_loader.py           # EfficientNet CNN model loader & inference
│   ├── face_extractor.py         # Human face detector & non-human validator
│   ├── xai_gradcam.py            # Grad-CAM heatmap visualization
│   └── frequency_forensics.py    # Fourier frequency spectral analyzer
│
├── models/
│   ├── veriface_efficientnet.keras # Trained CNN model weights
│   └── model_metadata.json       # Model training hyperparameters
│
└── assets/
    └── sample_images/            # Demo samples (Real Face, Fake Face, Non-Human Car)
```
