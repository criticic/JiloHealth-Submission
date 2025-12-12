"""
Training script for Anemia Detection CNN Model
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
from datetime import datetime

import config
from model import create_model, count_parameters
from dataset import create_data_loaders
from utils import (
    save_checkpoint, plot_training_history, set_seed,
    EarlyStopping, AverageMeter
)


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """
    Train the model for one epoch
    
    Args:
        model: PyTorch model
        dataloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        
    Returns:
        avg_loss, avg_acc: Average loss and accuracy for the epoch
    """
    model.train()
    
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        batch_size = images.size(0)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Calculate accuracy
        _, preds = torch.max(outputs, 1)
        accuracy = (preds == labels).float().mean() * 100
        
        # Update meters
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(accuracy.item(), batch_size)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{acc_meter.avg:.2f}%'
        })
    
    return loss_meter.avg, acc_meter.avg


def validate(model, dataloader, criterion, device, epoch):
    """
    Validate the model
    
    Args:
        model: PyTorch model
        dataloader: Validation data loader
        criterion: Loss function
        device: Device to validate on
        epoch: Current epoch number
        
    Returns:
        avg_loss, avg_acc: Average loss and accuracy for validation
    """
    model.eval()
    
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')
    
    with torch.no_grad():
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            batch_size = images.size(0)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Calculate accuracy
            _, preds = torch.max(outputs, 1)
            accuracy = (preds == labels).float().mean() * 100
            
            # Update meters
            loss_meter.update(loss.item(), batch_size)
            acc_meter.update(accuracy.item(), batch_size)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss_meter.avg:.4f}',
                'acc': f'{acc_meter.avg:.2f}%'
            })
    
    return loss_meter.avg, acc_meter.avg


def train(resume_from=None):
    """
    Main training function
    
    Args:
        resume_from: Path to checkpoint to resume training from
    """
    # Set random seed for reproducibility
    set_seed(config.RANDOM_SEED)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"Training Anemia Detection CNN")
    print(f"{'='*60}")
    print(f"Device: {device}")
    
    # Create data loaders
    print("\nPreparing data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(config.BATCH_SIZE)
    
    # Create model
    print("\nCreating model...")
    model = create_model(
        device=device,
        use_xception=config.USE_XCEPTION,
        freeze_layers=config.FREEZE_BACKBONE,
        num_layers_to_finetune=config.NUM_LAYERS_TO_FINETUNE,
        use_attention=getattr(config, 'USE_ATTENTION', True),
        use_residual=getattr(config, 'USE_RESIDUAL', True),
        use_enhanced_classifier=getattr(config, 'USE_ENHANCED_CLASSIFIER', True)
    )
    
    # Show parameter info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = count_parameters(model)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    if total_params > trainable_params:
        print(f"Frozen parameters: {total_params - trainable_params:,}")
        print(f"Training {100 * trainable_params / total_params:.1f}% of parameters")
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, 
                                  patience=5)
    
    # Early stopping
    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE, 
                                   mode='min')
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    start_epoch = 0
    best_val_acc = 0.0
    
    # Resume from checkpoint if specified
    if resume_from and os.path.exists(resume_from):
        print(f"\nResuming training from: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('val_acc', 0.0)
    
    # Training loop
    print(f"\n{'='*60}")
    print("Starting training...")
    print(f"{'='*60}\n")
    
    for epoch in range(start_epoch, config.NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        print("-" * 60)
        
        # Train for one epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch+1
        )
        
        # Validate
        val_loss, val_acc = validate(
            model, val_loader, criterion, device, epoch+1
        )
        
        # Update learning rate
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        if old_lr != new_lr:
            print(f"  Learning rate reduced: {old_lr:.6f} → {new_lr:.6f}")
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print epoch summary
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(config.MODEL_DIR, 'best_model.pth')
            save_checkpoint(
                model, optimizer, epoch, train_loss, val_loss, val_acc,
                best_model_path
            )
            print(f"  ✓ New best model saved! (Val Acc: {val_acc:.2f}%)")
        
        # Save periodic checkpoint
        if (epoch + 1) % config.CHECKPOINT_FREQUENCY == 0:
            checkpoint_path = os.path.join(
                config.MODEL_DIR, f'checkpoint_epoch_{epoch+1}.pth'
            )
            save_checkpoint(
                model, optimizer, epoch, train_loss, val_loss, val_acc,
                checkpoint_path
            )
        
        # Early stopping
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"\n✓ Early stopping triggered after {epoch+1} epochs")
            break
    
    # Save final model
    final_model_path = os.path.join(config.MODEL_DIR, 'final_model.pth')
    save_checkpoint(
        model, optimizer, epoch, train_loss, val_loss, val_acc,
        final_model_path
    )
    
    # Plot and save training history
    print("\nGenerating training plots...")
    history_plot_path = os.path.join(config.OUTPUT_DIR, 'training_history.png')
    plot_training_history(history, history_plot_path)
    
    # Save training history
    history_path = os.path.join(config.OUTPUT_DIR, 'training_history.npy')
    np.save(history_path, history)
    print(f"Training history saved: {history_path}")
    
    print(f"\n{'='*60}")
    print("Training completed!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Models saved in: {config.MODEL_DIR}")
    print(f"{'='*60}\n")
    
    return model, history


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Anemia Detection CNN')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training from')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs (overrides config)')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (overrides config)')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate (overrides config)')
    
    args = parser.parse_args()
    
    # Override config if specified
    if args.epochs:
        config.NUM_EPOCHS = args.epochs
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
    if args.lr:
        config.LEARNING_RATE = args.lr
    
    # Train the model
    train(resume_from=args.resume)

