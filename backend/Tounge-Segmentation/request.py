"""
Client script to send requests to Tongue Segmentation API
Usage: python request.py --image path/to/image.jpg
"""
import requests
import argparse
import json
import os
from pathlib import Path
from typing import List, Dict
import time
import base64
import cv2
import numpy as np


class TongueSegmentationClient:
    """Client for Tongue Segmentation API"""
    
    def __init__(self, base_url: str = "http://localhost:8004"):
        """
        Initialize the client
        
        Args:
            base_url: Base URL of the API server
        """
        self.base_url = base_url.rstrip('/')
        
    def check_health(self) -> Dict:
        """Check if the API server is healthy"""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"❌ Health check failed: {e}")
            return None
    
    def get_info(self) -> Dict:
        """Get model information"""
        try:
            response = requests.get(f"{self.base_url}/info", timeout=5)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"❌ Failed to get info: {e}")
            return None
    
    def set_thresholds(self, conf: float = 0.25, iou: float = 0.7) -> Dict:
        """Update confidence and IoU thresholds"""
        try:
            response = requests.post(
                f"{self.base_url}/set_thresholds",
                params={'conf': conf, 'iou': iou},
                timeout=5
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"❌ Failed to set thresholds: {e}")
            return None
    
    def predict_single(self, image_path: str, save_dir: str = None) -> Dict:
        """
        Predict tongue segmentation for a single image
        
        Args:
            image_path: Path to the image file
            save_dir: Directory to save results (optional)
            
        Returns:
            Dictionary with prediction results
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        try:
            with open(image_path, 'rb') as f:
                files = {'file': (os.path.basename(image_path), f, 'image/jpeg')}
                response = requests.post(
                    f"{self.base_url}/predict",
                    files=files,
                    timeout=30
                )
            
            response.raise_for_status()
            result = response.json()
            
            # Save results if save_dir specified
            if save_dir:
                self._save_results(result, image_path, save_dir)
            
            return result
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Prediction failed: {e}")
            return None
    
    def predict_batch(self, image_paths: List[str], save_dir: str = None) -> Dict:
        """
        Predict tongue segmentation for multiple images
        
        Args:
            image_paths: List of paths to image files
            save_dir: Directory to save results (optional)
            
        Returns:
            Dictionary with prediction results for all images
        """
        files = []
        for image_path in image_paths:
            if not os.path.exists(image_path):
                print(f"⚠️  Skipping {image_path}: File not found")
                continue
            
            files.append(
                ('files', (os.path.basename(image_path), 
                          open(image_path, 'rb'), 'image/jpeg'))
            )
        
        if not files:
            raise ValueError("No valid images to process")
        
        try:
            response = requests.post(
                f"{self.base_url}/predict_batch",
                files=files,
                timeout=120
            )
            
            # Close file handles
            for _, (_, file_obj, _) in files:
                file_obj.close()
            
            response.raise_for_status()
            results = response.json()
            
            # Save results if save_dir specified
            if save_dir:
                for result in results.get('results', []):
                    if 'error' not in result:
                        # Find original image path
                        img_path = next((p for p in image_paths 
                                       if os.path.basename(p) == result['filename']), None)
                        if img_path:
                            self._save_results(result, img_path, save_dir)
            
            return results
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Batch prediction failed: {e}")
            return None
    
    def _save_results(self, result: Dict, image_path: str, save_dir: str):
        """Save prediction results to disk"""
        os.makedirs(save_dir, exist_ok=True)
        
        basename = Path(image_path).stem
        
        # Save mask
        if 'mask_image' in result:
            mask_data = base64.b64decode(result['mask_image'])
            mask_array = np.frombuffer(mask_data, np.uint8)
            mask = cv2.imdecode(mask_array, cv2.IMREAD_GRAYSCALE)
            
            mask_path = os.path.join(save_dir, f"{basename}_mask.png")
            cv2.imwrite(mask_path, mask)
            print(f"  ✓ Saved mask: {mask_path}")
        
        # Save visualization
        if 'visualization' in result:
            vis_data = base64.b64decode(result['visualization'])
            vis_array = np.frombuffer(vis_data, np.uint8)
            vis = cv2.imdecode(vis_array, cv2.IMREAD_COLOR)
            
            vis_path = os.path.join(save_dir, f"{basename}_prediction.png")
            cv2.imwrite(vis_path, vis)
            print(f"  ✓ Saved visualization: {vis_path}")
        
        # Save JSON
        json_path = os.path.join(save_dir, f"{basename}_results.json")
        # Remove base64 images from JSON to reduce file size
        result_copy = result.copy()
        result_copy.pop('mask_image', None)
        result_copy.pop('visualization', None)
        
        with open(json_path, 'w') as f:
            json.dump(result_copy, f, indent=2)
        print(f"  ✓ Saved results: {json_path}")


def print_prediction(result: Dict):
    """Print prediction results in a nice format"""
    if result is None:
        return
    
    print("\n" + "="*60)
    print("🔍 SEGMENTATION RESULTS")
    print("="*60)
    
    if 'filename' in result:
        print(f"📁 File: {result['filename']}")
    
    if 'image_size' in result:
        print(f"📐 Image Size: {result['image_size'][0]}x{result['image_size'][1]}")
    
    print(f"\n🏷️  Detections: {result['num_detections']}")
    
    if result['num_detections'] > 0:
        print(f"\n📊 Mask Details:")
        for i, mask in enumerate(result['masks'], 1):
            print(f"  {i}. Confidence: {mask['confidence']:.2f}, Area: {mask['area']:.0f} px²")
    
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Tongue Segmentation API Client')
    parser.add_argument('--url', type=str, default='http://localhost:8004',
                       help='API server URL (default: http://localhost:8004)')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to a single image')
    parser.add_argument('--images', type=str, nargs='+', default=None,
                       help='Paths to multiple images')
    parser.add_argument('--dir', type=str, default=None,
                       help='Directory containing images')
    parser.add_argument('--health', action='store_true',
                       help='Check API health')
    parser.add_argument('--info', action='store_true',
                       help='Get model information')
    parser.add_argument('--output', type=str, default=None,
                       help='Directory to save results')
    parser.add_argument('--conf', type=float, default=None,
                       help='Set confidence threshold')
    parser.add_argument('--iou', type=float, default=None,
                       help='Set IoU threshold')
    
    args = parser.parse_args()
    
    # Initialize client
    client = TongueSegmentationClient(base_url=args.url)
    
    print(f"\n🌐 Connecting to: {args.url}")
    
    # Set thresholds if specified
    if args.conf is not None or args.iou is not None:
        conf = args.conf if args.conf is not None else 0.25
        iou = args.iou if args.iou is not None else 0.7
        print(f"\n⚙️  Setting thresholds...")
        result = client.set_thresholds(conf, iou)
        if result:
            print(f"✅ {result['message']}")
    
    # Health check
    if args.health or (not args.image and not args.images and not args.dir and not args.info):
        print("\n🏥 Performing health check...")
        health = client.check_health()
        if health:
            print(f"✅ Status: {health.get('status', 'unknown')}")
            print(f"✅ Model loaded: {health.get('model_loaded', False)}")
            print(f"✅ Device: {health.get('device', 'unknown')}")
            print(f"✅ Conf threshold: {health.get('conf_threshold', 'unknown')}")
            print(f"✅ IoU threshold: {health.get('iou_threshold', 'unknown')}")
        return
    
    # Get info
    if args.info:
        print("\n📋 Getting model information...")
        info = client.get_info()
        if info:
            print(f"\n{'='*60}")
            print("MODEL INFORMATION")
            print("="*60)
            print(f"Model Type: {info.get('model_type', 'unknown')}")
            print(f"Task: {info.get('task', 'unknown')}")
            print(f"Image Size: {info.get('image_size', 'unknown')}")
            print(f"Confidence Threshold: {info.get('conf_threshold', 'unknown')}")
            print(f"IoU Threshold: {info.get('iou_threshold', 'unknown')}")
            print(f"Device: {info.get('device', 'unknown')}")
            print("="*60)
        return
    
    # Single image prediction
    if args.image:
        print(f"\n🖼️  Processing single image: {args.image}")
        start_time = time.time()
        result = client.predict_single(args.image, save_dir=args.output)
        elapsed = time.time() - start_time
        
        if result:
            print_prediction(result)
            print(f"⏱️  Inference time: {elapsed:.3f} seconds")
        return
    
    # Multiple images prediction
    if args.images:
        image_paths = args.images
    elif args.dir:
        # Get all images from directory
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_paths = [
            str(p) for p in Path(args.dir).iterdir()
            if p.suffix.lower() in image_extensions
        ]
        print(f"\n📁 Found {len(image_paths)} images in directory")
    else:
        print("❌ Please specify --image, --images, or --dir")
        return
    
    if not image_paths:
        print("❌ No images to process")
        return
    
    print(f"\n🖼️  Processing {len(image_paths)} images...")
    start_time = time.time()
    results = client.predict_batch(image_paths, save_dir=args.output)
    elapsed = time.time() - start_time
    
    if results:
        print(f"\n{'='*60}")
        print(f"📊 BATCH SEGMENTATION RESULTS ({results['total']} images)")
        print("="*60)
        
        for i, result in enumerate(results['results'], 1):
            if 'error' in result:
                print(f"\n{i}. ❌ {result['filename']}: {result['error']}")
            else:
                print(f"\n{i}. ✅ {result['filename']}: {result['num_detections']} detection(s)")
        
        print("="*60)
        print(f"⏱️  Total time: {elapsed:.3f} seconds")
        print(f"⚡ Average time per image: {elapsed/len(image_paths):.3f} seconds")


if __name__ == "__main__":
    main()

