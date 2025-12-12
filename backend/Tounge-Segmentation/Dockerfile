# JiloAI - Tongue Segmentation Service
# =====================================
# YOLOv8 based tongue segmentation model

FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir fastapi uvicorn[standard] python-multipart

# Copy application code
COPY . .

# Create directory for model weights
RUN mkdir -p /app/weights

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/app/weights/best.pt
ENV CONF_THRESHOLD=0.25
ENV IOU_THRESHOLD=0.7

# Expose port
EXPOSE 8004

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8004/health || exit 1

# Run the server
CMD ["python", "serve.py", "--host", "0.0.0.0", "--port", "8004", "--model", "/app/weights/best.pt"]

