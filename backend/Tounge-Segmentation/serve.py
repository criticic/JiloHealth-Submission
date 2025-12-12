"""
FastAPI server for Tongue Segmentation Model
Hosts the trained YOLO model and provides REST API endpoints
"""
import os
import io
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from typing import Dict, Optional
from contextlib import asynccontextmanager
import logging
import base64
from ultralytics import YOLO
import tempfile

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables for model and configuration
model = None
device = None
conf_threshold = 0.25
iou_threshold = 0.7
imgsz = 640
model_path_global = None  # Store model path from command line


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    # Startup
    try:
        load_model()
        logger.info("Server started successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise
    yield
    # Shutdown (cleanup if needed)
    logger.info("Server shutting down")


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="Tongue Segmentation API",
    description="REST API for tongue segmentation using YOLO",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def load_model(model_path: str = None):
    """Load the trained YOLO model"""
    global model, device, model_path_global
    
    # Use global model path if provided
    if model_path is None and model_path_global is not None:
        model_path = model_path_global
    
    if model_path is None:
        # Try common model paths
        possible_paths = [
            'runs/segment/train/weights/best.pt',
            'weights/best.pt',
            'best.pt'
        ]
        for path in possible_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        if model_path is None:
            raise FileNotFoundError("Model weights not found. Please specify --model path")
    
    # Convert to absolute path and check existence
    if not os.path.isabs(model_path):
        model_path = os.path.abspath(model_path)
    
    logger.info(f"Checking for model at: {model_path}")
    
    if not os.path.exists(model_path):
        # Try to find the model using glob pattern if it contains wildcards
        import glob
        if '*' in str(model_path_global or model_path):
            pattern = str(model_path_global) if model_path_global else str(model_path)
            matches = glob.glob(pattern)
            if matches:
                model_path = matches[0]
                logger.info(f"Found model using glob pattern: {model_path}")
            else:
                raise FileNotFoundError(f"No model found matching pattern: {pattern}")
        else:
            raise FileNotFoundError(f"Model not found at: {model_path}")
    
    # Setup device
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Load model
    logger.info(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    
    logger.info("Model loaded successfully")


def predict_image(image: np.ndarray) -> Dict:
    """
    Make prediction on a single image
    
    Args:
        image: numpy array (BGR format)
        
    Returns:
        Dictionary with prediction results including masks
    """
    global model, device, conf_threshold, iou_threshold, imgsz
    
    if model is None:
        raise RuntimeError("Model not loaded")
    
    img_height, img_width = image.shape[:2]
    
    # Run prediction
    results = model.predict(
        source=image,
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=imgsz,
        device=device,
        verbose=False
    )
    
    result = results[0]
    
    # Extract masks and polygons
    masks_data = []
    binary_mask = np.zeros((img_height, img_width), dtype=np.uint8)
    
    if result.masks is not None:
        masks = result.masks.data.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        
        for i, (mask, box, conf) in enumerate(zip(masks, boxes, confidences)):
            # Resize mask to original image size
            mask_resized = cv2.resize(mask, (img_width, img_height))
            mask_binary = (mask_resized > 0.5).astype(np.uint8)
            
            # Add to combined binary mask
            binary_mask = cv2.bitwise_or(binary_mask, mask_binary * 255)
            
            # Extract polygon from mask
            contours, _ = cv2.findContours(
                mask_binary, 
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            for contour in contours:
                if cv2.contourArea(contour) < 50:
                    continue
                    
                # Approximate polygon
                epsilon = 0.001 * cv2.arcLength(contour, True)
                polygon = cv2.approxPolyDP(contour, epsilon, True)
                
                masks_data.append({
                    'confidence': float(conf),
                    'bbox': box.tolist(),
                    'polygon': polygon.squeeze().tolist() if len(polygon) > 0 else [],
                    'area': float(cv2.contourArea(contour))
                })
    
    # Create visualization
    vis_image = result.plot() if len(masks_data) > 0 else image.copy()
    
    # Encode images to base64
    _, buffer = cv2.imencode('.png', binary_mask)
    mask_base64 = base64.b64encode(buffer).decode('utf-8')
    
    _, buffer = cv2.imencode('.png', vis_image)
    vis_base64 = base64.b64encode(buffer).decode('utf-8')
    
    # Prepare result
    result_dict = {
        'num_detections': len(masks_data),
        'masks': masks_data,
        'mask_image': mask_base64,
        'visualization': vis_base64,
        'image_size': [img_width, img_height]
    }
    
    return result_dict


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Tongue Segmentation API",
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
        "device": str(device) if device else None,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold
    }


@app.get("/info")
async def model_info():
    """Get model information"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": "YOLOv8 Segmentation",
        "task": "Tongue Segmentation",
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "image_size": imgsz,
        "device": str(device)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict tongue segmentation from uploaded image
    
    Args:
        file: Uploaded image file
        
    Returns:
        JSON with prediction results including masks and visualization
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
        
        logger.info(f"Prediction: {result['num_detections']} detections for {file.filename}")
        
        return JSONResponse(content=result)
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict_batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    """
    Predict tongue segmentation from multiple uploaded images
    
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
            
            results.append(result)
            
        except Exception as e:
            logger.error(f"Error processing {file.filename}: {str(e)}")
            results.append({
                'filename': file.filename,
                'error': str(e)
            })
    
    return JSONResponse(content={'results': results, 'total': len(files)})


@app.post("/set_thresholds")
async def set_thresholds(conf: Optional[float] = 0.25, iou: Optional[float] = 0.7):
    """
    Update confidence and IoU thresholds
    
    Args:
        conf: Confidence threshold (0-1)
        iou: IoU threshold (0-1)
        
    Returns:
        Updated threshold values
    """
    global conf_threshold, iou_threshold
    
    if not 0 <= conf <= 1:
        raise HTTPException(status_code=400, detail="Confidence threshold must be between 0 and 1")
    
    if not 0 <= iou <= 1:
        raise HTTPException(status_code=400, detail="IoU threshold must be between 0 and 1")
    
    conf_threshold = conf
    iou_threshold = iou
    
    return {
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "message": "Thresholds updated successfully"
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Serve Tongue Segmentation Model')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8004,
                       help='Port to bind to (default: 8004)')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model weights (.pt file)')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (default: 0.25)')
    parser.add_argument('--iou', type=float, default=0.7,
                       help='IoU threshold (default: 0.7)')
    parser.add_argument('--reload', action='store_true',
                       help='Enable auto-reload for development')
    
    args = parser.parse_args()
    
    # Update module-level variables using globals()
    globals()['model_path_global'] = args.model
    globals()['conf_threshold'] = args.conf
    globals()['iou_threshold'] = args.iou
    
    print(f"\n{'='*60}")
    print("Starting Tongue Segmentation API Server")
    print(f"{'='*60}")
    print(f"Host: {args.host}")
    print(f"Port: {args.port}")
    print(f"Model: {args.model or 'auto-detect'}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"IoU threshold: {iou_threshold}")
    print(f"{'='*60}\n")
    
    # Start server
    uvicorn.run(
        "serve:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )

