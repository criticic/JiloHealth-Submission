"""
Client script to send requests to Diabetes Detection API
Usage: python request.py --image path/to/image.jpg
"""
import requests
import argparse
import json
import os
from pathlib import Path
from typing import List, Dict
import time


class DiabetesDetectionClient:
    """Client for Diabetes Detection API"""
    
    def __init__(self, base_url: str = "http://104.171.202.51:8000"):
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
    
    def predict_single(self, image_path: str) -> Dict:
        """
        Predict diabetes for a single image
        
        Args:
            image_path: Path to the image file
            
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
            return response.json()
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Prediction failed: {e}")
            return None
    
    def predict_batch(self, image_paths: List[str]) -> Dict:
        """
        Predict diabetes for multiple images
        
        Args:
            image_paths: List of paths to image files
            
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
                timeout=60
            )
            
            # Close file handles
            for _, (_, file_obj, _) in files:
                file_obj.close()
            
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Batch prediction failed: {e}")
            return None


def print_prediction(result: Dict):
    """Print prediction results in a nice format"""
    if result is None:
        return
    
    print("\n" + "="*60)
    print("🔍 PREDICTION RESULTS")
    print("="*60)
    
    if 'filename' in result:
        print(f"📁 File: {result['filename']}")
    
    if 'image_size' in result:
        print(f"📐 Image Size: {result['image_size']}")
    
    print(f"\n🏷️  Prediction: {result['class_name']}")
    print(f"📊 Confidence: {result['confidence']:.2f}%")
    
    print(f"\n📈 Probabilities:")
    for class_name, prob in result['probabilities'].items():
        bar_length = int(prob / 2)
        bar = '█' * bar_length + '░' * (50 - bar_length)
        print(f"  {class_name:15s}: {bar} {prob:6.2f}%")
    
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Diabetes Detection API Client')
    parser.add_argument('--url', type=str, default='http://104.171.202.51:8000',
                       help='API server URL (default: http://104.171.202.51:8000)')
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
                       help='Save results to JSON file')
    
    args = parser.parse_args()
    
    # Initialize client
    client = DiabetesDetectionClient(base_url=args.url)
    
    print(f"\n🌐 Connecting to: {args.url}")
    
    # Health check
    if args.health or (not args.image and not args.images and not args.dir and not args.info):
        print("\n🏥 Performing health check...")
        health = client.check_health()
        if health:
            print(f"✅ Status: {health.get('status', 'unknown')}")
            print(f"✅ Model loaded: {health.get('model_loaded', False)}")
            print(f"✅ Device: {health.get('device', 'unknown')}")
        return
    
    # Get info
    if args.info:
        print("\n📋 Getting model information...")
        info = client.get_info()
        if info:
            print(f"\n{'='*60}")
            print("MODEL INFORMATION")
            print("="*60)
            print(f"Architecture: {info.get('architecture', 'unknown')}")
            print(f"Image Size: {info.get('image_size', 'unknown')}")
            print(f"Classes: {', '.join(info.get('class_names', []))}")
            print(f"Total Parameters: {info.get('total_parameters', 0):,}")
            print(f"Device: {info.get('device', 'unknown')}")
            print("="*60)
        return
    
    # Single image prediction
    if args.image:
        print(f"\n🖼️  Processing single image: {args.image}")
        start_time = time.time()
        result = client.predict_single(args.image)
        elapsed = time.time() - start_time
        
        if result:
            print_prediction(result)
            print(f"⏱️  Inference time: {elapsed:.3f} seconds")
            
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(result, f, indent=2)
                print(f"💾 Results saved to: {args.output}")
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
    results = client.predict_batch(image_paths)
    elapsed = time.time() - start_time
    
    if results:
        print(f"\n{'='*60}")
        print(f"📊 BATCH PREDICTION RESULTS ({results['total']} images)")
        print("="*60)
        
        for i, result in enumerate(results['results'], 1):
            if 'error' in result:
                print(f"\n{i}. ❌ {result['filename']}: {result['error']}")
            else:
                print(f"\n{i}. ✅ {result['filename']}: {result['class_name']} "
                      f"({result['confidence']:.2f}%)")
        
        print("="*60)
        print(f"⏱️  Total time: {elapsed:.3f} seconds")
        print(f"⚡ Average time per image: {elapsed/len(image_paths):.3f} seconds")
        
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"💾 Results saved to: {args.output}")


if __name__ == "__main__":
    main()

