"""
Dataset module for Diabetes Detection
Handles data loading, preprocessing, and augmentation
Uses pre-split train/valid/test directories

Data Augmentation:
- Random horizontal flip
- Random rotation (±15 degrees)
- Random shifts (width: 10%, height: 10%)
- Random scaling (0.9x to 1.1x)
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Tuple, List
import config


class DiabetesDataset(Dataset):
    """Custom Dataset for Diabetes Detection"""
    
    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        """
        Args:
            image_paths: List of paths to images
            labels: List of corresponding labels (0: non-diabetic, 1: diabetic)
            transform: Optional transform to be applied on images
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(augment: bool = False):
    """
    Get image transformations for training and validation
    Implements augmentation: random horizontal flip, random rotation,
    random shifts, and random scaling
    
    Args:
        augment: Whether to apply data augmentation
        
    Returns:
        transform: Composed transforms
    """
    if augment:
        # Data augmentation for training
        transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            
            # Random horizontal flip
            transforms.RandomHorizontalFlip(p=0.5),
            
            # Random rotation ±15 degrees
            transforms.RandomRotation(degrees=15),
            
            # Random shifts and scaling
            transforms.RandomAffine(
                degrees=0,  # No rotation here (already done above)
                translate=(0.1, 0.1),  # Random shifts: 10% in each direction
                scale=(0.9, 1.1),      # Random scaling: 0.9x to 1.1x
                fill=0
            ),
            
            # Convert to tensor and normalize with ImageNet statistics
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet mean
                std=[0.229, 0.224, 0.225]    # ImageNet std
            )
        ])
    else:
        # Validation/test transforms (no augmentation)
        transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    return transform


def load_dataset_from_folder(diabetes_dir: str, non_diabetes_dir: str, split_name: str):
    """
    Load image paths and labels from pre-split directories
    
    Args:
        diabetes_dir: Directory containing diabetic images
        non_diabetes_dir: Directory containing non-diabetic images
        split_name: Name of the split (train/valid/test) for logging
        
    Returns:
        image_paths: List of all image paths
        labels: List of corresponding labels
    """
    image_paths = []
    labels = []
    
    # Load diabetic images (label = 1)
    if os.path.exists(diabetes_dir):
        diabetes_files = [f for f in os.listdir(diabetes_dir) 
                         if f.endswith(('.jpg', '.jpeg', '.png'))]
        for filename in diabetes_files:
            image_paths.append(os.path.join(diabetes_dir, filename))
            labels.append(1)
        print(f"  {split_name} - Diabetic: {len(diabetes_files)} images")
    else:
        print(f"  Warning: {diabetes_dir} not found")
    
    # Load non-diabetic images (label = 0)
    if os.path.exists(non_diabetes_dir):
        non_diabetes_files = [f for f in os.listdir(non_diabetes_dir) 
                             if f.endswith(('.jpg', '.jpeg', '.png'))]
        for filename in non_diabetes_files:
            image_paths.append(os.path.join(non_diabetes_dir, filename))
            labels.append(0)
        print(f"  {split_name} - Non-Diabetic: {len(non_diabetes_files)} images")
    else:
        print(f"  Warning: {non_diabetes_dir} not found")
    
    print(f"  {split_name} - Total: {len(image_paths)} images")
    return image_paths, labels


def create_data_loaders(batch_size: int = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders from pre-split directories
    
    Args:
        batch_size: Batch size for data loaders (default: from config)
        
    Returns:
        train_loader, val_loader, test_loader
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    
    print("\nLoading dataset from pre-split directories...")
    print("-" * 60)
    
    # Load training data
    train_paths, train_labels = load_dataset_from_folder(
        config.TRAIN_DIABETES_DIR,
        config.TRAIN_NON_DIABETES_DIR,
        "Train"
    )
    
    # Load validation data
    val_paths, val_labels = load_dataset_from_folder(
        config.VALID_DIABETES_DIR,
        config.VALID_NON_DIABETES_DIR,
        "Validation"
    )
    
    # Load test data
    test_paths, test_labels = load_dataset_from_folder(
        config.TEST_DIABETES_DIR,
        config.TEST_NON_DIABETES_DIR,
        "Test"
    )
    
    print("-" * 60)
    
    # Create datasets with appropriate transforms
    train_transform = get_transforms(augment=config.USE_AUGMENTATION)
    val_transform = get_transforms(augment=False)
    
    train_dataset = DiabetesDataset(train_paths, train_labels, train_transform)
    val_dataset = DiabetesDataset(val_paths, val_labels, val_transform)
    test_dataset = DiabetesDataset(test_paths, test_labels, val_transform)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the dataset module
    print("Testing dataset module...")
    train_loader, val_loader, test_loader = create_data_loaders()
    
    # Get a batch
    images, labels = next(iter(train_loader))
    print(f"\nBatch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Image range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"Labels in batch: {labels.numpy()}")
    
    # Check class distribution
    print(f"\nClass distribution in training set:")
    all_labels = []
    for _, labels in train_loader:
        all_labels.extend(labels.numpy())
    all_labels = np.array(all_labels)
    print(f"  Non-Diabetic (0): {(all_labels == 0).sum()} samples")
    print(f"  Diabetic (1): {(all_labels == 1).sum()} samples")

