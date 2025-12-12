"""
FastAPI server for Palm Disease Detection Model
Hosts the trained model and provides REST API endpoints
"""
import os
import io
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from typing import Dict, Optional
import logging

import config
from model import create_model
from dataset import get_transforms

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Palm Disease Detection API",
    description="REST API for palm disease detection from palm images using deep learning",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model
model = None
transform = None
device = None
class_names = ['Healthy', 'Diseased']


def load_model(model_path: str = None):
    """Load the trained model"""
    global model, transform, device
    
    if model_path is None:
        model_path = os.path.join(config.MODEL_DIR, 'best_model.pth')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load model
    logger.info(f"Loading model from: {model_path}")
    model = create_model(
        device=device,
        use_xception=config.USE_XCEPTION,
        architecture=getattr(config, 'ARCHITECTURE', 'mobilenetv2_100'),
        freeze_layers=False,
        use_attention=getattr(config, 'USE_ATTENTION', True),
        use_residual=getattr(config, 'USE_RESIDUAL', True),
        use_enhanced_classifier=getattr(config, 'USE_ENHANCED_CLASSIFIER', True)
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load transforms
    transform = get_transforms(augment=False)
    
    logger.info("Model loaded successfully")


def predict_image(image: Image.Image) -> Dict:
    """
    Make prediction on a single image
    
    Args:
        image: PIL Image
        
    Returns:
        Dictionary with prediction results
    """
    global model, transform, device
    
    if model is None:
        raise RuntimeError("Model not loaded")
    
    # Preprocess image
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, 1)
    
    # Convert to Python types
    prediction = prediction.item()
    confidence = confidence.item() * 100
    
    # Prepare result
    result = {
        'prediction': int(prediction),
        'class_name': class_names[prediction],
        'confidence': float(confidence),
        'probabilities': {
            class_names[i]: float(probabilities[0, i].item() * 100)
            for i in range(len(class_names))
        }
    }
    
    return result


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    try:
        load_model()
        logger.info("Server started successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Palm Disease Detection API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "info": "/info"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device) if device else None
    }


@app.get("/info")
async def model_info():
    """Get model information"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "architecture": config.ARCHITECTURE,
        "image_size": config.IMAGE_SIZE,
        "num_classes": config.NUM_CLASSES,
        "class_names": class_names,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "device": str(device)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict palm disease from uploaded image
    
    Args:
        file: Uploaded image file
        
    Returns:
        JSON with prediction results
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload an image."
        )
    
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Make prediction
        result = predict_image(image)
        
        # Add metadata
        result['filename'] = file.filename
        result['image_size'] = f"{image.width}x{image.height}"
        
        logger.info(f"Prediction: {result['class_name']} ({result['confidence']:.2f}%) for {file.filename}")
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict_batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    Predict palm disease from multiple uploaded images
    
    Args:
        files: List of uploaded image files
        
    Returns:
        JSON with prediction results for all images
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    results = []
    
    for file in files:
        # Validate file type
        if not file.content_type.startswith('image/'):
            results.append({
                'filename': file.filename,
                'error': f"Invalid file type: {file.content_type}"
            })
            continue
        
        try:
            # Read image
            contents = await file.read()
            image = Image.open(io.BytesIO(contents)).convert('RGB')
            
            # Make prediction
            result = predict_image(image)
            result['filename'] = file.filename
            result['image_size'] = f"{image.width}x{image.height}"
            
            results.append(result)
            
        except Exception as e:
            logger.error(f"Error processing {file.filename}: {str(e)}")
            results.append({
                'filename': file.filename,
                'error': str(e)
            })
    
    return JSONResponse(content={'results': results, 'total': len(files)})


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Serve Palm Disease Detection Model')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8003,
                       help='Port to bind to (default: 8003)')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model checkpoint (default: best_model.pth)')
    parser.add_argument('--reload', action='store_true',
                       help='Enable auto-reload for development')
    
    args = parser.parse_args()
    
    # Load model before starting server
    if args.model:
        config.MODEL_DIR = os.path.dirname(args.model)
    
    print(f"\n{'='*60}")
    print("Starting Palm Disease Detection API Server")
    print(f"{'='*60}")
    print(f"Host: {args.host}")
    print(f"Port: {args.port}")
    print(f"Model: {args.model or 'best_model.pth'}")
    print(f"{'='*60}\n")
    
    # Start server
    uvicorn.run(
        "serve:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )

