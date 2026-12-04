FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# System dependencies required for OpenCV & image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (uses tensorflow-cpu + onnxruntime, no heavy CUDA wheels)
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Pre-cache HuggingFace ONNX ViT deepfake detector weights so container starts fast
RUN python -c "from huggingface_hub import hf_hub_download; hf_hub_download('buildborderless/CommunityForensics-DeepfakeDet-ViT', 'onnx/model.onnx')"

COPY . .

EXPOSE 8501

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
