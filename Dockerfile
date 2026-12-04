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

# Install CPU-only PyTorch first to avoid ~2.5GB CUDA wheel download, then remaining deps
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1.0" \
    && grep -v "^torch" requirements.txt > /tmp/reqs.txt \
    && pip install -r /tmp/reqs.txt \
    && rm -f /tmp/reqs.txt

# Pre-cache HuggingFace ViT deepfake detector weights so container starts fast
RUN python -c "from transformers import ViTForImageClassification, ViTImageProcessor; m='buildborderless/CommunityForensics-DeepfakeDet-ViT'; ViTImageProcessor.from_pretrained(m); ViTForImageClassification.from_pretrained(m)"

COPY . .

EXPOSE 8501

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
