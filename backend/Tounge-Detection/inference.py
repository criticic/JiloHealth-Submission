"""
Inference script for Diabetes Detection CNN Model
Supports single image prediction and batch evaluation
"""
import os
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import config
from model import create_model
from dataset import get_transforms, create_data_loaders
from utils import evaluate_model, plot_confusion_matrix, plot_roc_curve


class DiabetesPredictor:
    """Class for making predictions on diabetes images with quantization support"""
    
    def __init__(self, model_path, device=None, use_quantized=None):
        """
        Initialize the predictor
        
        Args:
            model_path: Path to the trained model checkpoint
            device: Device to run inference on (auto-detect if None)
            use_quantized: Type of quantization ('fp16', 'int8', 'onnx', None)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.use_quantized = use_quantized
        self.model_type = 'pytorch'
        
        # Load model based on type
        print(f"Loading model from: {model_path}")
        
        if use_quantized == 'onnx' and model_path.endswith('.onnx'):
            self._load_onnx_model(model_path)
        elif use_quantized == 'fp16':
            self._load_fp16_model(model_path)
        elif use_quantized == 'int8':
            self._load_int8_model(model_path)
        else:
            self._load_standard_model(model_path)
        
        # Load transforms
        self.transform = get_transforms(augment=False)
        
        # Class names
        self.class_names = ['Non-Diabetic', 'Diabetic']
        
        print(f"Model loaded successfully on {self.device}")
        if use_quantized:
            print(f"  Using quantized model: {use_quantized}")
    
    def _load_standard_model(self, model_path):
        """Load standard PyTorch model"""
        self.model = create_model(
            device=self.device,
            use_xception=config.USE_XCEPTION,
            architecture=getattr(config, 'ARCHITECTURE', 'mobilenetv2_100'),
            freeze_layers=False,
            use_attention=getattr(config, 'USE_ATTENTION', True),
            use_residual=getattr(config, 'USE_RESIDUAL', True),
            use_enhanced_classifier=getattr(config, 'USE_ENHANCED_CLASSIFIER', True)
        )
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.model_type = 'pytorch'
    
    def _load_fp16_model(self, model_path):
        """Load FP16 quantized model"""
        self.model = create_model(
            device=self.device,
            use_xception=config.USE_XCEPTION,
            architecture=getattr(config, 'ARCHITECTURE', 'mobilenetv2_100'),
            freeze_layers=False,
            use_attention=getattr(config, 'USE_ATTENTION', True),
            use_residual=getattr(config, 'USE_RESIDUAL', True),
            use_enhanced_classifier=getattr(config, 'USE_ENHANCED_CLASSIFIER', True)
        )
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model = self.model.half()  # Convert to FP16
        self.model.eval()
        self.model_type = 'pytorch_fp16'
    
    def _load_int8_model(self, model_path):
        """Load INT8 quantized model"""
        self.model = create_model(
            device='cpu',  # Quantized models typically run on CPU
            use_xception=config.USE_XCEPTION,
            architecture=getattr(config, 'ARCHITECTURE', 'mobilenetv2_100'),
            freeze_layers=False,
            use_attention=getattr(config, 'USE_ATTENTION', True),
            use_residual=getattr(config, 'USE_RESIDUAL', True),
            use_enhanced_classifier=getattr(config, 'USE_ENHANCED_CLASSIFIER', True)
        )
        self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        self.model.eval()
        self.device = torch.device('cpu')
        self.model_type = 'pytorch_int8'
    
    def _load_onnx_model(self, model_path):
        """Load ONNX model"""
        try:
            import onnxruntime as ort
            self.ort_session = ort.InferenceSession(model_path)
            self.model_type = 'onnx'
            print(f"  ONNX Runtime providers: {ort.get_available_providers()}")
        except ImportError:
            raise RuntimeError("onnxruntime not installed. Run: pip install onnxruntime")
        except Exception as e:
            raise RuntimeError(f"Failed to load ONNX model: {str(e)}")
    
    def predict_image(self, image_path, return_probs=True):
        """
        Predict diabetes status for a single image
        
        Args:
            image_path: Path to the image file
            return_probs: Whether to return class probabilities
            
        Returns:
            prediction: Predicted class (0: Non-Diabetic, 1: Diabetic)
            confidence: Confidence score
            probabilities: Class probabilities (if return_probs=True)
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0)
        
        # Make prediction based on model type
        if self.model_type == 'onnx':
            # ONNX inference
            image_np = image_tensor.numpy()
            ort_inputs = {self.ort_session.get_inputs()[0].name: image_np}
            ort_outputs = self.ort_session.run(None, ort_inputs)
            outputs = torch.from_numpy(ort_outputs[0])
        else:
            # PyTorch inference
            if self.model_type == 'pytorch_fp16':
                image_tensor = image_tensor.half()
            image_tensor = image_tensor.to(self.device)
            
            with torch.no_grad():
                outputs = self.model(image_tensor)
        
        # Process outputs
        probabilities = F.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, 1)
        
        prediction = prediction.item()
        confidence = confidence.item() * 100
        
        result = {
            'prediction': prediction,
            'class_name': self.class_names[prediction],
            'confidence': confidence
        }
        
        if return_probs:
            result['probabilities'] = {
                self.class_names[i]: probabilities[0, i].item() * 100
                for i in range(len(self.class_names))
            }
        
        return result
    
    def predict_batch(self, image_paths):
        """
        Predict diabetes status for multiple images
        
        Args:
            image_paths: List of image paths
            
        Returns:
            results: List of prediction results
        """
        results = []
        
        print(f"Processing {len(image_paths)} images...")
        for image_path in tqdm(image_paths):
            result = self.predict_image(image_path)
            result['image_path'] = image_path
            results.append(result)
        
        return results
    
    def visualize_prediction(self, image_path, save_path=None):
        """
        Visualize prediction with image and probabilities
        
        Args:
            image_path: Path to the image
            save_path: Path to save visualization (optional)
        """
        # Get prediction
        result = self.predict_image(image_path, return_probs=True)
        
        # Load image for display
        image = Image.open(image_path).convert('RGB')
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Display image
        axes[0].imshow(image)
        axes[0].axis('off')
        axes[0].set_title(f"Prediction: {result['class_name']}\n"
                         f"Confidence: {result['confidence']:.2f}%",
                         fontsize=12, fontweight='bold')
        
        # Display probabilities
        classes = list(result['probabilities'].keys())
        probs = list(result['probabilities'].values())
        colors = ['green' if c == result['class_name'] else 'gray' for c in classes]
        
        axes[1].barh(classes, probs, color=colors, alpha=0.7)
        axes[1].set_xlabel('Probability (%)', fontsize=11)
        axes[1].set_title('Class Probabilities', fontsize=12, fontweight='bold')
        axes[1].set_xlim([0, 100])
        
        for i, (cls, prob) in enumerate(zip(classes, probs)):
            axes[1].text(prob + 2, i, f'{prob:.2f}%', 
                        va='center', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved: {save_path}")
        else:
            plt.show()
        
        plt.close()


def evaluate_on_test_set(model_path, save_results=True):
    """
    Evaluate model on the test set and generate comprehensive reports
    
    Args:
        model_path: Path to the trained model checkpoint
        save_results: Whether to save evaluation results
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    print("Loading model...")
    model = create_model(
        device=device,
        use_xception=config.USE_XCEPTION,
        architecture=getattr(config, 'ARCHITECTURE', 'mobilenetv2_100'),
        freeze_layers=False,  # No need to freeze during inference
        use_attention=getattr(config, 'USE_ATTENTION', True),
        use_residual=getattr(config, 'USE_RESIDUAL', True),
        use_enhanced_classifier=getattr(config, 'USE_ENHANCED_CLASSIFIER', True)
    )
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load data
    print("\nLoading test data...")
    _, _, test_loader = create_data_loaders(config.BATCH_SIZE)
    
    # Evaluate
    print("\nEvaluating model on test set...")
    class_names = ['Non-Diabetic', 'Diabetic']
    metrics = evaluate_model(model, test_loader, device, class_names)
    
    # Print results
    print(f"\n{'='*60}")
    print("Test Set Evaluation Results")
    print(f"{'='*60}")
    print(f"Accuracy: {metrics['accuracy']:.2f}%")
    print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"\nClassification Report:")
    print("-" * 60)
    
    report = metrics['classification_report']
    for class_name in class_names:
        class_metrics = report[class_name]
        print(f"\n{class_name}:")
        print(f"  Precision: {class_metrics['precision']:.4f}")
        print(f"  Recall:    {class_metrics['recall']:.4f}")
        print(f"  F1-Score:  {class_metrics['f1-score']:.4f}")
        print(f"  Support:   {class_metrics['support']}")
    
    print(f"\n{'='*60}\n")
    
    # Save results
    if save_results:
        results_dir = os.path.join(config.OUTPUT_DIR, 'evaluation')
        os.makedirs(results_dir, exist_ok=True)
        
        # Confusion matrix
        cm_path = os.path.join(results_dir, 'confusion_matrix.png')
        plot_confusion_matrix(
            metrics['labels'], 
            metrics['predictions'], 
            class_names, 
            cm_path
        )
        
        # ROC curve
        roc_path = os.path.join(results_dir, 'roc_curve.png')
        plot_roc_curve(
            metrics['labels'], 
            metrics['probabilities'], 
            roc_path
        )
        
        # Save metrics
        metrics_path = os.path.join(results_dir, 'test_metrics.npy')
        np.save(metrics_path, metrics)
        print(f"Evaluation results saved in: {results_dir}")
    
    return metrics


def main():
    """Main function for inference"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Diabetes Detection Inference with Quantization Support')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to the trained model checkpoint')
    parser.add_argument('--mode', type=str, default='single',
                       choices=['single', 'batch', 'evaluate'],
                       help='Inference mode: single image, batch, or evaluate test set')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to input image (for single mode)')
    parser.add_argument('--image_dir', type=str, default=None,
                       help='Directory containing images (for batch mode)')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save output visualization/results')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize prediction results')
    parser.add_argument('--quantized', type=str, default=None,
                       choices=['fp16', 'int8', 'onnx'],
                       help='Use quantized model (fp16, int8, or onnx)')
    
    args = parser.parse_args()
    
    # Single image prediction
    if args.mode == 'single':
        if not args.image:
            print("Error: --image argument required for single mode")
            return
        
        predictor = DiabetesPredictor(args.model, use_quantized=args.quantized)
        result = predictor.predict_image(args.image, return_probs=True)
        
        print(f"\n{'='*60}")
        print("Prediction Results")
        print(f"{'='*60}")
        print(f"Image: {args.image}")
        print(f"Prediction: {result['class_name']}")
        print(f"Confidence: {result['confidence']:.2f}%")
        print(f"\nClass Probabilities:")
        for class_name, prob in result['probabilities'].items():
            print(f"  {class_name}: {prob:.2f}%")
        print(f"{'='*60}\n")
        
        if args.visualize:
            predictor.visualize_prediction(args.image, args.output)
    
    # Batch prediction
    elif args.mode == 'batch':
        if not args.image_dir:
            print("Error: --image_dir argument required for batch mode")
            return
        
        # Get all images from directory
        image_paths = [
            os.path.join(args.image_dir, f)
            for f in os.listdir(args.image_dir)
            if f.endswith(('.png', '.jpg', '.jpeg'))
        ]
        
        predictor = DiabetesPredictor(args.model, use_quantized=args.quantized)
        results = predictor.predict_batch(image_paths)
        
        # Print summary
        print(f"\n{'='*60}")
        print("Batch Prediction Summary")
        print(f"{'='*60}")
        for result in results:
            print(f"{os.path.basename(result['image_path'])}: "
                  f"{result['class_name']} ({result['confidence']:.2f}%)")
        print(f"{'='*60}\n")
        
        # Save results if output path provided
        if args.output:
            np.save(args.output, results)
            print(f"Results saved to: {args.output}")
    
    # Evaluate on test set
    elif args.mode == 'evaluate':
        evaluate_on_test_set(args.model, save_results=True)


if __name__ == "__main__":
    main()

