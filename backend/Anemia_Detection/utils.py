"""
Utility functions for training and evaluation
"""
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, f1_score
import seaborn as sns
from typing import Dict, List, Tuple
import config


def save_checkpoint(model, optimizer, epoch, train_loss, val_loss, val_acc, filepath):
    """
    Save model checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        train_loss: Training loss
        val_loss: Validation loss
        val_acc: Validation accuracy
        filepath: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'val_acc': val_acc
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")


def load_checkpoint(model, optimizer, filepath, device='cpu'):
    """
    Load model checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        filepath: Path to checkpoint file
        device: Device to load model on
        
    Returns:
        model, optimizer, checkpoint_info
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    checkpoint_info = {
        'epoch': checkpoint['epoch'],
        'train_loss': checkpoint['train_loss'],
        'val_loss': checkpoint['val_loss'],
        'val_acc': checkpoint['val_acc']
    }
    
    print(f"Checkpoint loaded from epoch {checkpoint['epoch']}")
    return model, optimizer, checkpoint_info


def plot_training_history(history: Dict[str, List], save_path: str = None):
    """
    Plot training history (loss and accuracy curves)
    
    Args:
        history: Dictionary containing training history
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0].plot(history['val_loss'], label='Validation Loss', marker='o')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot accuracy
    axes[1].plot(history['train_acc'], label='Train Accuracy', marker='o')
    axes[1].plot(history['val_acc'], label='Validation Accuracy', marker='o')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved: {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path: str = None):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved: {save_path}")
    plt.close()


def plot_roc_curve(y_true, y_scores, save_path: str = None):
    """
    Plot ROC curve
    
    Args:
        y_true: True labels
        y_scores: Predicted probabilities for positive class
        save_path: Path to save the plot
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved: {save_path}")
    plt.close()
    
    return roc_auc


def evaluate_model(model, dataloader, device, class_names=['Non-Anemic', 'Anemic']):
    """
    Evaluate model and generate comprehensive metrics
    
    Args:
        model: PyTorch model
        dataloader: DataLoader for evaluation
        device: Device to run evaluation on
        class_names: List of class names
        
    Returns:
        metrics: Dictionary containing evaluation metrics
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of positive class
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    accuracy = (all_preds == all_labels).mean() * 100
    
    # Classification report
    report = classification_report(all_labels, all_preds, 
                                   target_names=class_names, 
                                   output_dict=True)
    
    # ROC AUC
    roc_auc = auc(*roc_curve(all_labels, all_probs)[:2])
    
    metrics = {
        'accuracy': accuracy,
        'classification_report': report,
        'roc_auc': roc_auc,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    }
    
    return metrics


class EarlyStopping:
    """Early stopping to stop training when validation loss stops improving"""
    
    def __init__(self, patience=7, min_delta=0, mode='min'):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' for loss, 'max' for accuracy
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif self.mode == 'min':
            if score > self.best_score - self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.counter = 0
        else:  # mode == 'max'
            if score < self.best_score + self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.counter = 0


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_f1_score(model, dataloader, device) -> Tuple[float, float, float]:
    """
    Compute F1 score, precision, and recall
    
    Args:
        model: PyTorch model
        dataloader: DataLoader
        device: Device to run on
        
    Returns:
        f1, precision, recall
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Calculate metrics
    from sklearn.metrics import precision_score, recall_score
    f1 = f1_score(all_labels, all_preds, average='binary' if len(np.unique(all_labels)) == 2 else 'weighted')
    precision = precision_score(all_labels, all_preds, average='binary' if len(np.unique(all_labels)) == 2 else 'weighted')
    recall = recall_score(all_labels, all_preds, average='binary' if len(np.unique(all_labels)) == 2 else 'weighted')
    
    return f1, precision, recall


# ============================================================================
# Post-Training Quantization Functions
# ============================================================================

def export_to_onnx(model, dummy_input, save_path, opset_version=13):
    """
    Export PyTorch model to ONNX format
    
    Args:
        model: PyTorch model
        dummy_input: Example input tensor
        save_path: Path to save ONNX model
        opset_version: ONNX opset version
    """
    try:
        import onnx
        
        model.eval()
        model.cpu()
        dummy_input = dummy_input.cpu()
        
        print(f"\nExporting model to ONNX...")
        torch.onnx.export(
            model,
            dummy_input,
            save_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        # Verify the model
        onnx_model = onnx.load(save_path)
        onnx.checker.check_model(onnx_model)
        
        print(f"✓ ONNX model exported: {save_path}")
        
        # Simplify ONNX model (optional)
        try:
            import onnxsim
            simplified_model, check = onnxsim.simplify(onnx_model)
            if check:
                onnx.save(simplified_model, save_path)
                print("✓ ONNX model simplified")
        except ImportError:
            print("  (onnxsim not installed, skipping simplification)")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed to export ONNX: {str(e)}")
        return False


def quantize_model_dynamic(model, save_path):
    """
    Apply dynamic quantization (INT8) to model
    PyTorch built-in quantization
    
    Args:
        model: PyTorch model
        save_path: Path to save quantized model
    """
    try:
        print(f"\nApplying INT8 dynamic quantization...")
        
        # Dynamic quantization (weights to INT8, activations stay FP32)
        quantized_model = torch.quantization.quantize_dynamic(
            model,
            {torch.nn.Linear, torch.nn.Conv2d},
            dtype=torch.qint8
        )
        
        # Save quantized model
        torch.save(quantized_model.state_dict(), save_path)
        
        # Calculate size reduction
        original_size = sum(p.numel() * p.element_size() for p in model.parameters())
        quantized_size = os.path.getsize(save_path)
        reduction = (1 - quantized_size / original_size) * 100
        
        print(f"✓ INT8 quantized model saved: {save_path}")
        print(f"  Original size: {original_size / 1024 / 1024:.2f} MB")
        print(f"  Quantized size: {quantized_size / 1024 / 1024:.2f} MB")
        print(f"  Size reduction: {reduction:.1f}%")
        
        return quantized_model
        
    except Exception as e:
        print(f"✗ Quantization failed: {str(e)}")
        return None


def quantize_model_static(model, dataloader, save_path, device='cpu'):
    """
    Apply static quantization (INT8) with calibration
    
    Args:
        model: PyTorch model
        dataloader: Calibration data loader
        save_path: Path to save quantized model
        device: Device for calibration
    """
    try:
        print(f"\nApplying INT8 static quantization with calibration...")
        
        model.eval()
        model.to(device)
        
        # Prepare model for quantization
        model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        torch.quantization.prepare(model, inplace=True)
        
        # Calibrate with sample data
        print("  Calibrating model...")
        calibration_batches = min(
            getattr(config, 'CALIBRATION_BATCHES', 100),
            len(dataloader)
        )
        
        with torch.no_grad():
            for i, (images, _) in enumerate(dataloader):
                if i >= calibration_batches:
                    break
                images = images.to(device)
                model(images)
                if (i + 1) % 20 == 0:
                    print(f"    Calibrated {i + 1}/{calibration_batches} batches")
        
        # Convert to quantized model
        torch.quantization.convert(model, inplace=True)
        
        # Save
        torch.save(model.state_dict(), save_path)
        
        quantized_size = os.path.getsize(save_path)
        print(f"✓ INT8 static quantized model saved: {save_path}")
        print(f"  Quantized size: {quantized_size / 1024 / 1024:.2f} MB")
        
        return model
        
    except Exception as e:
        print(f"✗ Static quantization failed: {str(e)}")
        return None


def convert_to_fp16(model, save_path):
    """
    Convert model to FP16 precision
    
    Args:
        model: PyTorch model
        save_path: Path to save FP16 model
    """
    try:
        print(f"\nConverting to FP16...")
        
        model_fp16 = model.half()
        
        # Save
        torch.save(model_fp16.state_dict(), save_path)
        
        quantized_size = os.path.getsize(save_path)
        print(f"✓ FP16 model saved: {save_path}")
        print(f"  Model size: {quantized_size / 1024 / 1024:.2f} MB")
        print(f"  ~50% size reduction from FP32")
        
        return model_fp16
        
    except Exception as e:
        print(f"✗ FP16 conversion failed: {str(e)}")
        return None


def post_training_quantization(model, train_loader, output_dir, device='cpu'):
    """
    Perform complete post-training quantization workflow
    Generates: FP32 (ONNX), FP16, INT8 (dynamic and static)
    
    Args:
        model: Trained PyTorch model
        train_loader: Training data loader for calibration
        output_dir: Directory to save quantized models
        device: Device for operations
    """
    print("\n" + "="*70)
    print("POST-TRAINING QUANTIZATION WORKFLOW")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    model.eval()
    
    # Get dummy input
    dummy_input = torch.randn(1, 3, 224, 224)
    
    results = {}
    
    # 1. Export to ONNX (FP32)
    if getattr(config, 'EXPORT_ONNX', True):
        onnx_path = os.path.join(output_dir, 'model_fp32.onnx')
        success = export_to_onnx(
            model, dummy_input, onnx_path,
            opset_version=getattr(config, 'ONNX_OPSET_VERSION', 13)
        )
        results['onnx_fp32'] = onnx_path if success else None
    
    # 2. FP16 conversion
    if 'fp16' in getattr(config, 'QUANTIZATION_MODES', ['fp32']):
        fp16_path = os.path.join(output_dir, 'model_fp16.pth')
        model_fp16 = convert_to_fp16(model.float(), fp16_path)
        results['fp16'] = fp16_path if model_fp16 is not None else None
    
    # 3. INT8 dynamic quantization
    if 'int8' in getattr(config, 'QUANTIZATION_MODES', ['fp32']):
        int8_dynamic_path = os.path.join(output_dir, 'model_int8_dynamic.pth')
        model_int8_dyn = quantize_model_dynamic(model, int8_dynamic_path)
        results['int8_dynamic'] = int8_dynamic_path if model_int8_dyn is not None else None
        
        # 4. INT8 static quantization (with calibration)
        int8_static_path = os.path.join(output_dir, 'model_int8_static.pth')
        model_int8_static = quantize_model_static(
            model, train_loader, int8_static_path, device
        )
        results['int8_static'] = int8_static_path if model_int8_static is not None else None
    
    print("\n" + "="*70)
    print("QUANTIZATION SUMMARY")
    print("="*70)
    for name, path in results.items():
        status = "✓" if path else "✗"
        print(f"{status} {name:20s}: {path if path else 'Failed'}")
    print("="*70 + "\n")
    
    return results

