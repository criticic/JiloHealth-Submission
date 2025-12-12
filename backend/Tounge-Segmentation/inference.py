"""
Inference script for Tongue Segmentation using trained YOLO model
"""

import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import argparse
from typing import List, Tuple, Optional
import json
from datetime import datetime
import time


class TongueSegmentationInference:
    """
    Inference engine for tongue segmentation
    """
    
    def __init__(
        self,
        weights_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        device: str = None,
        imgsz: int = 640
    ):
        """
        Initialize inference engine
        
        Args:
            weights_path: Path to trained model weights (.pt file)
            conf_threshold: Confidence threshold for predictions
            iou_threshold: IoU threshold for NMS
            device: Device to use ('cpu', 'cuda', '0', '1', etc.)
            imgsz: Image size for inference
        """
        self.weights_path = Path(weights_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        
        # Set device
        if device is None:
            import torch
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        # Load model
        self.load_model()
        
        print(f"✓ Inference engine initialized")
        print(f"✓ Device: {self.device}")
        print(f"✓ Confidence threshold: {self.conf_threshold}")
        print(f"✓ IoU threshold: {self.iou_threshold}")
        
    def load_model(self):
        """Load trained YOLO model"""
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model weights not found: {self.weights_path}")
            
        try:
            self.model = YOLO(str(self.weights_path))
            print(f"✓ Loaded model: {self.weights_path}")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            raise
            
    def predict_single(self, image_path: str, save_dir: str = None, 
                      visualize: bool = True, save_mask: bool = True) -> dict:
        """
        Predict on a single image
        
        Args:
            image_path: Path to input image
            save_dir: Directory to save results
            visualize: Whether to create visualization
            save_mask: Whether to save binary mask
            
        Returns:
            Dictionary with prediction results
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
            
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
            
        img_height, img_width = image.shape[:2]
        
        # Run prediction
        start_time = time.time()
        results = self.model.predict(
            source=str(image_path),
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False
        )
        processing_time = time.time() - start_time
        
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
        
        # Prepare results
        result_dict = {
            'image_path': str(image_path),
            'image_size': [img_width, img_height],
            'num_detections': len(masks_data),
            'masks': masks_data,
            'processing_time': f"{processing_time:.3f}s"
        }
        
        # Save results if save_dir provided
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # Save visualization
            if visualize and len(masks_data) > 0:
                vis_image = self.visualize_prediction(image, result)
                vis_path = save_dir / f"{image_path.stem}_prediction.png"
                cv2.imwrite(str(vis_path), vis_image)
                result_dict['visualization_path'] = str(vis_path)
                print(f"  ✓ Saved visualization: {vis_path}")
                
            # Save binary mask
            if save_mask and len(masks_data) > 0:
                mask_path = save_dir / f"{image_path.stem}_mask.png"
                cv2.imwrite(str(mask_path), binary_mask)
                result_dict['mask_path'] = str(mask_path)
                print(f"  ✓ Saved mask: {mask_path}")
                
            # Save colored overlay
            if len(masks_data) > 0:
                overlay = self.create_overlay(image, binary_mask)
                overlay_path = save_dir / f"{image_path.stem}_overlay.png"
                cv2.imwrite(str(overlay_path), overlay)
                result_dict['overlay_path'] = str(overlay_path)
                print(f"  ✓ Saved overlay: {overlay_path}")
                
            # Save JSON results
            json_path = save_dir / f"{image_path.stem}_results.json"
            with open(json_path, 'w') as f:
                json.dump(result_dict, f, indent=2)
            result_dict['json_path'] = str(json_path)
            print(f"  ✓ Saved results: {json_path}")
        
        return result_dict
        
    def visualize_prediction(self, image: np.ndarray, result) -> np.ndarray:
        """
        Create visualization of prediction
        
        Args:
            image: Original image
            result: YOLO prediction result
            
        Returns:
            Visualized image
        """
        # Use YOLO's built-in visualization
        vis_image = result.plot(
            conf=True,
            line_width=2,
            font_size=12,
            labels=True,
            boxes=True,
            masks=True
        )
        
        return vis_image
        
    def create_overlay(self, image: np.ndarray, mask: np.ndarray, 
                       color: Tuple[int, int, int] = (0, 255, 0),
                       alpha: float = 0.4) -> np.ndarray:
        """
        Create colored overlay of mask on image
        
        Args:
            image: Original image
            mask: Binary mask
            color: Overlay color (BGR)
            alpha: Transparency factor
            
        Returns:
            Image with overlay
        """
        overlay = image.copy()
        
        # Create colored mask
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 0] = color
        
        # Blend with original image
        overlay = cv2.addWeighted(image, 1, colored_mask, alpha, 0)
        
        # Draw contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
        
        return overlay
        
    def predict_batch(self, input_dir: str, output_dir: str, 
                     extensions: List[str] = ['.png', '.jpg', '.jpeg'],
                     visualize: bool = True, save_mask: bool = True) -> List[dict]:
        """
        Predict on all images in a directory
        
        Args:
            input_dir: Input directory with images
            output_dir: Output directory for results
            extensions: List of image extensions to process
            visualize: Whether to create visualizations
            save_mask: Whether to save binary masks
            
        Returns:
            List of result dictionaries
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get all image files
        image_files = []
        for ext in extensions:
            image_files.extend(input_dir.glob(f"*{ext}"))
            image_files.extend(input_dir.glob(f"*{ext.upper()}"))
        
        if not image_files:
            print(f"⚠ No images found in {input_dir}")
            return []
            
        print(f"\n{'='*60}")
        print(f"BATCH INFERENCE")
        print(f"{'='*60}")
        print(f"Found {len(image_files)} images")
        print(f"Output directory: {output_dir}")
        print(f"{'='*60}\n")
        
        # Process each image
        results = []
        for idx, image_path in enumerate(image_files, 1):
            print(f"[{idx}/{len(image_files)}] Processing: {image_path.name}")
            
            try:
                result = self.predict_single(
                    image_path=str(image_path),
                    save_dir=str(output_dir),
                    visualize=visualize,
                    save_mask=save_mask
                )
                results.append(result)
                print(f"  ✓ Detected {result['num_detections']} tongue(s)")
                print(f"  ✓ Processing time: {result['processing_time']}")
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
                results.append({
                    'image_path': str(image_path),
                    'error': str(e)
                })
        
        # Save summary
        summary_path = output_dir / "summary.json"
        summary = {
            'total_images': len(image_files),
            'successful': len([r for r in results if 'error' not in r]),
            'failed': len([r for r in results if 'error' in r]),
            'results': results,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
            
        print(f"\n{'='*60}")
        print(f"BATCH INFERENCE COMPLETE")
        print(f"{'='*60}")
        print(f"✓ Processed: {summary['successful']}/{summary['total_images']} images")
        print(f"✓ Summary saved: {summary_path}")
        print(f"{'='*60}\n")
        
        return results
        
    def predict_video(self, video_path: str, output_path: str,
                     fps: int = None, codec: str = 'mp4v') -> dict:
        """
        Predict on video frames
        
        Args:
            video_path: Path to input video
            output_path: Path to output video
            fps: Output video FPS (None = same as input)
            codec: Video codec
            
        Returns:
            Dictionary with video processing results
        """
        video_path = Path(video_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
            
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        input_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if fps is None:
            fps = input_fps
            
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*codec)
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        print(f"\n{'='*60}")
        print(f"VIDEO INFERENCE")
        print(f"{'='*60}")
        print(f"Input: {video_path}")
        print(f"Output: {output_path}")
        print(f"Frames: {total_frames}")
        print(f"FPS: {fps}")
        print(f"Resolution: {width}x{height}")
        print(f"{'='*60}\n")
        
        # Process frames
        frame_idx = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_idx += 1
            
            # Run prediction on frame
            results = self.model.predict(
                source=frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False
            )
            
            # Visualize
            vis_frame = results[0].plot()
            out.write(vis_frame)
            
            # Print progress
            if frame_idx % 30 == 0 or frame_idx == total_frames:
                progress = (frame_idx / total_frames) * 100
                elapsed = time.time() - start_time
                eta = (elapsed / frame_idx) * (total_frames - frame_idx)
                print(f"Progress: {frame_idx}/{total_frames} ({progress:.1f}%) | "
                      f"Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s")
        
        # Cleanup
        cap.release()
        out.release()
        
        processing_time = time.time() - start_time
        
        result = {
            'input_video': str(video_path),
            'output_video': str(output_path),
            'total_frames': total_frames,
            'processed_frames': frame_idx,
            'processing_time': f"{processing_time:.2f}s",
            'fps': fps
        }
        
        print(f"\n{'='*60}")
        print(f"VIDEO INFERENCE COMPLETE")
        print(f"{'='*60}")
        print(f"✓ Processed {frame_idx} frames in {processing_time:.2f}s")
        print(f"✓ Output saved: {output_path}")
        print(f"{'='*60}\n")
        
        return result


def main():
    """Main inference function"""
    parser = argparse.ArgumentParser(description='Tongue Segmentation Inference')
    
    # Required arguments
    parser.add_argument('--weights', type=str, required=True,
                       help='Path to trained model weights (.pt file)')
    parser.add_argument('--source', type=str, required=True,
                       help='Source: image path, directory, video, or webcam (0)')
    
    # Optional arguments
    parser.add_argument('--output', type=str, default='inference_results',
                       help='Output directory or video path')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.7,
                       help='IoU threshold for NMS')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Image size')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cpu, cuda, 0, 1, etc.)')
    parser.add_argument('--no-visualize', action='store_true',
                       help='Disable visualization')
    parser.add_argument('--no-mask', action='store_true',
                       help='Disable saving binary masks')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("TONGUE SEGMENTATION INFERENCE")
    print("="*60 + "\n")
    
    # Initialize inference engine
    inference = TongueSegmentationInference(
        weights_path=args.weights,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
        imgsz=args.imgsz
    )
    
    source_path = Path(args.source)
    
    # Determine source type and run inference
    if source_path.is_file():
        # Check if video or image
        video_exts = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
        if source_path.suffix.lower() in video_exts:
            # Video inference
            output_video = args.output if args.output.endswith(tuple(video_exts)) else f"{args.output}/output.mp4"
            inference.predict_video(
                video_path=str(source_path),
                output_path=output_video
            )
        else:
            # Single image inference
            inference.predict_single(
                image_path=str(source_path),
                save_dir=args.output,
                visualize=not args.no_visualize,
                save_mask=not args.no_mask
            )
            
    elif source_path.is_dir():
        # Batch inference on directory
        inference.predict_batch(
            input_dir=str(source_path),
            output_dir=args.output,
            visualize=not args.no_visualize,
            save_mask=not args.no_mask
        )
        
    elif args.source.isdigit():
        # Webcam inference (use YOLO directly)
        print("Webcam inference - press 'q' to quit")
        results = inference.model.predict(
            source=int(args.source),
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            show=True,
            stream=True
        )
        
        for r in results:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    else:
        print(f"✗ Invalid source: {args.source}")
        print("Source must be: image file, directory, video file, or webcam ID (0)")


if __name__ == "__main__":
    main()

