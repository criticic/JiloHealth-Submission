"""
FastAPI server for Jaundice/Bilirubin Detection Model
Hosts the trained Dual-Branch 1DCNN model and provides REST API endpoints
"""
import os
import io
import cv2
import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from typing import Dict, Optional, Tuple
import logging

import config
from model import build_model
from preprocessing import color_balance_with_card, extract_skin_roi, _flatten_normalize

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Jaundice/Bilirubin Detection API",
    description="REST API for jaundice detection and bilirubin level estimation using Dual-Branch 1DCNN",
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
device = None
sequence_length = None

# Bilirubin level interpretation thresholds (mg/dL)
BILIRUBIN_THRESHOLDS = {
    'normal': (0, 1.2),
    'mild': (1.2, 3.0),
    'moderate': (3.0, 10.0),
    'severe': (10.0, float('inf'))
}


def get_device() -> torch.device:
    """Get the best available device"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() and config.PREFER_MPS:
        return torch.device('mps')
    return torch.device('cpu')


def load_model(model_path: str = None):
    """Load the trained model"""
    global model, device, sequence_length
    
    if model_path is None:
        model_path = str(config.BEST_MODEL_PATH)
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")
    
    # Setup device
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Calculate sequence length based on ROI
    roi_w, roi_h = config.ROI["w"], config.ROI["h"]
    sequence_length = roi_w * roi_h
    
    # Load model
    logger.info(f"Loading model from: {model_path}")
    model = build_model(sequence_length=sequence_length).to(device)
    
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    
    logger.info("Model loaded successfully")


def preprocess_image_from_array(bgr_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocess image from numpy array.
    Returns:
        rgb_seq: (length, 3)
        hsv_seq: (length, 3)
    """
    balanced = color_balance_with_card(bgr_img)
    skin_roi = extract_skin_roi(balanced)
    
    rgb_roi = cv2.cvtColor(skin_roi, cv2.COLOR_BGR2RGB)
    hsv_roi = cv2.cvtColor(skin_roi, cv2.COLOR_BGR2HSV)
    
    rgb_seq = _flatten_normalize(rgb_roi)
    hsv_seq = _flatten_normalize(hsv_roi)
    return rgb_seq, hsv_seq


def interpret_bilirubin(tsb: float) -> Dict:
    """Interpret bilirubin level and provide risk assessment"""
    for level, (low, high) in BILIRUBIN_THRESHOLDS.items():
        if low <= tsb < high:
            return {
                'level': level,
                'risk': 'low' if level == 'normal' else ('medium' if level == 'mild' else 'high'),
                'recommendation': get_recommendation(level)
            }
    return {'level': 'unknown', 'risk': 'unknown', 'recommendation': 'Consult a healthcare provider'}


def get_recommendation(level: str) -> str:
    """Get recommendation based on bilirubin level"""
    recommendations = {
        'normal': 'Bilirubin levels are within normal range. No immediate action required.',
        'mild': 'Slightly elevated bilirubin. Monitor for any yellowing of skin or eyes. Consider follow-up if symptoms persist.',
        'moderate': 'Moderately elevated bilirubin indicating possible jaundice. Medical consultation recommended.',
        'severe': 'Significantly elevated bilirubin. Immediate medical attention recommended.'
    }
    return recommendations.get(level, 'Consult a healthcare provider for proper diagnosis.')


def predict_image(image: np.ndarray) -> Dict:
    """
    Make prediction on a single image
    
    Args:
        image: numpy array (BGR format)
        
    Returns:
        Dictionary with prediction results
    """
    global model, device
    
    if model is None:
        raise RuntimeError("Model not loaded")
    
    # Preprocess image
    rgb_seq, hsv_seq = preprocess_image_from_array(image)
    
    # Convert to tensors and add batch dimension
    rgb_t = torch.from_numpy(rgb_seq).permute(1, 0).unsqueeze(0).float().to(device)  # (1, 3, length)
    hsv_t = torch.from_numpy(hsv_seq).permute(1, 0).unsqueeze(0).float().to(device)  # (1, 3, length)
    
    # Make prediction
    with torch.no_grad():
        tsb_prediction = model(rgb_t, hsv_t).cpu().item()
    
    # Ensure non-negative
    tsb_prediction = max(0, tsb_prediction)
    
    # Interpret results
    interpretation = interpret_bilirubin(tsb_prediction)
    
    # Prepare result
    result = {
        'prediction': float(tsb_prediction),
        'unit': 'mg/dL',
        'bilirubin_level': tsb_prediction,
        'interpretation': interpretation,
        'class_name': f"Bilirubin: {interpretation['level'].capitalize()}",
        'confidence': 85.0,  # Placeholder - could be improved with uncertainty estimation
        'is_jaundice': tsb_prediction > BILIRUBIN_THRESHOLDS['normal'][1]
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
        "message": "Jaundice/Bilirubin Detection API",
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
        "architecture": "Dual-Branch 1DCNN (RGB + HSV)",
        "task": "Bilirubin Level Estimation",
        "roi_size": f"{config.ROI['w']}x{config.ROI['h']}",
        "sequence_length": sequence_length,
        "output_unit": "mg/dL",
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "device": str(device),
        "thresholds": BILIRUBIN_THRESHOLDS
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict bilirubin level from uploaded image
    
    Args:
        file: Uploaded image file
        
    Returns:
        JSON with prediction results including bilirubin level and interpretation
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
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Failed to decode image")
        
        # Make prediction
        result = predict_image(image)
        
        # Add metadata
        result['filename'] = file.filename
        result['image_size'] = f"{image.shape[1]}x{image.shape[0]}"
        
        logger.info(f"Prediction: TSB={result['bilirubin_level']:.2f} mg/dL ({result['interpretation']['level']}) for {file.filename}")
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict_batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    Predict bilirubin levels from multiple uploaded images
    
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
            nparr = np.frombuffer(contents, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                raise ValueError("Failed to decode image")
            
            # Make prediction
            result = predict_image(image)
            result['filename'] = file.filename
            result['image_size'] = f"{image.shape[1]}x{image.shape[0]}"
            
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
    
    parser = argparse.ArgumentParser(description='Serve Jaundice/Bilirubin Detection Model')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8006,
                       help='Port to bind to (default: 8006)')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model checkpoint (default: best_1dcnn.pt)')
    parser.add_argument('--reload', action='store_true',
                       help='Enable auto-reload for development')
    
    args = parser.parse_args()
    
    # Load model before starting server
    if args.model:
        config.BEST_MODEL_PATH = args.model
    
    print(f"\n{'='*60}")
    print("Starting Jaundice/Bilirubin Detection API Server")
    print(f"{'='*60}")
    print(f"Host: {args.host}")
    print(f"Port: {args.port}")
    print(f"Model: {args.model or 'best_1dcnn.pt'}")
    print(f"{'='*60}\n")
    
    # Start server
    uvicorn.run(
        "serve:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )

