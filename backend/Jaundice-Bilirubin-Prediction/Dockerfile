# JiloAI - Jaundice/Bilirubin Detection Service
# ==============================================
# Dual-Branch 1D CNN for bilirubin level estimation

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

# Copy requirements first for better caching
COPY requirements.txt* ./
RUN if [ -f requirements.txt ]; then pip install --no-cache-dir -r requirements.txt; fi && \
    pip install --no-cache-dir \
    torch>=2.0.0 \
    torchvision>=0.15.0 \
    numpy>=1.24.0 \
    opencv-python>=4.8.0 \
    Pillow>=10.0.0 \
    scipy>=1.10.0 \
    fastapi>=0.104.0 \
    uvicorn[standard]>=0.24.0 \
    python-multipart>=0.0.6

# Copy application code
COPY . .

# Create directory for model weights
RUN mkdir -p /app/models

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV MODEL_PATH=/app/models/best_model.pth

# Expose port
EXPOSE 8006

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8006/health || exit 1

# Run the server
CMD ["python", "serve.py", "--host", "0.0.0.0", "--port", "8006"]

