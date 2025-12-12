"""
Training script for Tongue Segmentation using YOLOv8
"""

import os
import torch
from pathlib import Path
from ultralytics import YOLO
import yaml
from datetime import datetime
import argparse


class TongueSegmentationTrainer:
    """
    Trainer for tongue segmentation using YOLO
    """
    
    def __init__(
        self,
        data_yaml: str,
        model_size: str = 'n',
        epochs: int = 100,
        imgsz: int = 640,
        batch_size: int = 16,
        device: str = None,
        project: str = None,
        name: str = None,
        pretrained: bool = True
    ):
        """
        Initialize trainer
        
        Args:
            data_yaml: Path to data.yaml configuration file
            model_size: YOLO model size ('n', 's', 'm', 'l', 'x')
            epochs: Number of training epochs
            imgsz: Image size for training
            batch_size: Batch size
            device: Device to use ('cpu', 'cuda', '0', '1', etc.)
            project: Project name for saving results
            name: Experiment name
            pretrained: Use pretrained weights
        """
        self.data_yaml = Path(data_yaml)
        self.model_size = model_size
        self.epochs = epochs
        self.imgsz = imgsz
        self.batch_size = batch_size
        self.pretrained = pretrained
        
        # Set device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        # Set project and name
        base_dir = Path(__file__).parent
        self.project = project if project else str(base_dir / "runs" / "segment")
        self.name = name if name else f"tongue_seg_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        print(f"✓ Device: {self.device}")
        print(f"✓ Model: YOLOv8{self.model_size}-seg")
        print(f"✓ Image size: {self.imgsz}")
        print(f"✓ Batch size: {self.batch_size}")
        print(f"✓ Epochs: {self.epochs}")
        
    def load_model(self):
        """Load YOLO segmentation model"""
        model_name = f'yolov8{self.model_size}-seg.pt' if self.pretrained else f'yolov8{self.model_size}-seg.yaml'
        
        try:
            self.model = YOLO(model_name)
            print(f"✓ Loaded model: {model_name}")
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            raise
            
    def verify_dataset(self):
        """Verify dataset configuration and files"""
        if not self.data_yaml.exists():
            raise FileNotFoundError(f"Data configuration file not found: {self.data_yaml}")
            
        with open(self.data_yaml, 'r') as f:
            data_config = yaml.safe_load(f)
            
        print("\n" + "="*60)
        print("DATASET VERIFICATION")
        print("="*60)
        print(f"✓ Data config: {self.data_yaml}")
        print(f"✓ Dataset path: {data_config.get('path', 'N/A')}")
        print(f"✓ Number of classes: {data_config.get('nc', 'N/A')}")
        print(f"✓ Classes: {data_config.get('names', 'N/A')}")
        
        # Check if train and val directories exist
        dataset_path = Path(data_config['path'])
        train_imgs = dataset_path / data_config['train']
        val_imgs = dataset_path / data_config.get('val', 'val/images')
        
        if train_imgs.exists():
            train_count = len(list(train_imgs.glob("*.png")) + list(train_imgs.glob("*.jpg")))
            print(f"✓ Training images: {train_count}")
        else:
            print(f"⚠ Training directory not found: {train_imgs}")
            
        if val_imgs.exists():
            val_count = len(list(val_imgs.glob("*.png")) + list(val_imgs.glob("*.jpg")))
            print(f"✓ Validation images: {val_count}")
        else:
            print(f"⚠ Validation directory not found: {val_imgs}")
            
        print("="*60 + "\n")
        
    def train(self):
        """Train the model"""
        print("\n" + "="*60)
        print("STARTING TRAINING")
        print("="*60 + "\n")
        
        try:
            # Train the model
            results = self.model.train(
                data=str(self.data_yaml),
                epochs=self.epochs,
                imgsz=self.imgsz,
                batch=self.batch_size,
                device=self.device,
                project=self.project,
                name=self.name,
                patience=50,  # Early stopping patience
                save=True,
                save_period=10,  # Save checkpoint every 10 epochs
                cache=False,  # Don't cache images (can use True if enough RAM)
                # Augmentation parameters
                hsv_h=0.015,  # HSV-Hue augmentation
                hsv_s=0.7,     # HSV-Saturation augmentation
                hsv_v=0.4,     # HSV-Value augmentation
                degrees=10,    # Rotation
                translate=0.1, # Translation
                scale=0.5,     # Scale
                shear=0.0,     # Shear
                perspective=0.0,  # Perspective
                flipud=0.0,    # Flip up-down
                fliplr=0.5,    # Flip left-right
                mosaic=1.0,    # Mosaic augmentation
                mixup=0.0,     # Mixup augmentation
                copy_paste=0.0, # Copy-paste augmentation
                # Optimization parameters
                optimizer='auto',  # auto, SGD, Adam, AdamW, NAdam, RAdam, RMSProp
                lr0=0.01,      # Initial learning rate
                lrf=0.01,      # Final learning rate factor
                momentum=0.937, # SGD momentum
                weight_decay=0.0005,  # Weight decay
                warmup_epochs=3.0,    # Warmup epochs
                warmup_momentum=0.8,  # Warmup momentum
                warmup_bias_lr=0.1,   # Warmup bias learning rate
                # Loss parameters
                box=7.5,       # Box loss gain
                cls=0.5,       # Class loss gain
                dfl=1.5,       # DFL loss gain
                # Visualization
                plots=True,    # Save plots
                verbose=True,  # Verbose output
            )
            
            print("\n" + "="*60)
            print("TRAINING COMPLETE")
            print("="*60)
            print(f"✓ Best model saved to: {self.project}/{self.name}/weights/best.pt")
            print(f"✓ Last model saved to: {self.project}/{self.name}/weights/last.pt")
            print(f"✓ Results saved to: {self.project}/{self.name}")
            print("="*60 + "\n")
            
            return results
            
        except Exception as e:
            print(f"\n✗ Training failed: {str(e)}")
            raise
            
    def validate(self, weights_path: str = None):
        """
        Validate the model
        
        Args:
            weights_path: Path to model weights (default: best.pt from training)
        """
        if weights_path is None:
            weights_path = f"{self.project}/{self.name}/weights/best.pt"
            
        print("\n" + "="*60)
        print("VALIDATING MODEL")
        print("="*60 + "\n")
        
        try:
            # Load best model
            model = YOLO(weights_path)
            
            # Validate
            results = model.val(
                data=str(self.data_yaml),
                imgsz=self.imgsz,
                batch=self.batch_size,
                device=self.device,
                plots=True,
                verbose=True
            )
            
            print("\n" + "="*60)
            print("VALIDATION RESULTS")
            print("="*60)
            print(f"✓ mAP50: {results.box.map50:.4f}" if hasattr(results, 'box') else "")
            print(f"✓ mAP50-95: {results.box.map:.4f}" if hasattr(results, 'box') else "")
            print("="*60 + "\n")
            
            return results
            
        except Exception as e:
            print(f"\n✗ Validation failed: {str(e)}")
            raise
            
    def export_model(self, weights_path: str = None, format: str = 'onnx'):
        """
        Export model to different formats
        
        Args:
            weights_path: Path to model weights
            format: Export format ('onnx', 'torchscript', 'coreml', 'tflite', etc.)
        """
        if weights_path is None:
            weights_path = f"{self.project}/{self.name}/weights/best.pt"
            
        print("\n" + "="*60)
        print(f"EXPORTING MODEL TO {format.upper()}")
        print("="*60 + "\n")
        
        try:
            model = YOLO(weights_path)
            export_path = model.export(format=format)
            
            print(f"✓ Model exported to: {export_path}")
            return export_path
            
        except Exception as e:
            print(f"✗ Export failed: {str(e)}")
            raise


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train YOLOv8 Segmentation for Tongue')
    
    # Dataset arguments
    parser.add_argument('--data', type=str, default='yolo_dataset/tongue_data.yaml',
                       help='Path to data.yaml')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='n',
                       choices=['n', 's', 'm', 'l', 'x'],
                       help='Model size (n=nano, s=small, m=medium, l=large, x=xlarge)')
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='Use pretrained weights')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--batch', type=int, default=16,
                       help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Image size')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cpu, cuda, 0, 1, etc.)')
    
    # Output arguments
    parser.add_argument('--project', type=str, default=None,
                       help='Project directory')
    parser.add_argument('--name', type=str, default=None,
                       help='Experiment name')
    
    # Additional options
    parser.add_argument('--validate', action='store_true',
                       help='Run validation after training')
    parser.add_argument('--export', type=str, default=None,
                       choices=['onnx', 'torchscript', 'coreml', 'tflite'],
                       help='Export model after training')
    
    args = parser.parse_args()
    
    # Resolve data.yaml path
    data_yaml = Path(args.data)
    if not data_yaml.is_absolute():
        data_yaml = Path(__file__).parent / data_yaml
        
    print("\n" + "="*60)
    print("TONGUE SEGMENTATION TRAINING")
    print("="*60 + "\n")
    
    # Initialize trainer
    trainer = TongueSegmentationTrainer(
        data_yaml=str(data_yaml),
        model_size=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        pretrained=args.pretrained
    )
    
    # Verify dataset
    trainer.verify_dataset()
    
    # Load model
    trainer.load_model()
    
    # Train model
    results = trainer.train()
    
    # Validate if requested
    if args.validate:
        trainer.validate()
        
    # Export if requested
    if args.export:
        trainer.export_model(format=args.export)


if __name__ == "__main__":
    main()

