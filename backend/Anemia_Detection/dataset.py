"""
Dataset module for Anemia Detection
Handles data loading, preprocessing, and augmentation

Data Augmentation (as per paper):
- Random horizontal flip
- Random rotation (±15 degrees)
- Random shifts (width: 10%, height: 10%)
- Random scaling (0.9x to 1.1x)
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Tuple, List
import config


class AnemiaDataset(Dataset):
    """Custom Dataset for Anemia Detection"""
    
    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        """
        Args:
            image_paths: List of paths to images
            labels: List of corresponding labels (0: non-anemic, 1: anemic)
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
    Implements augmentation as per paper: random horizontal flip, random rotation,
    random shifts, and random scaling
    
    Args:
        augment: Whether to apply data augmentation
        
    Returns:
        transform: Composed transforms
    """
    if augment:
        # Data augmentation matching paper implementation
        transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            
            # Random horizontal flip (as per paper)
            transforms.RandomHorizontalFlip(p=0.5),
            
            # Random rotation ±15 degrees (as per paper)
            transforms.RandomRotation(degrees=15),
            
            # Random shifts (width_shift_range=0.1, height_shift_range=0.1 as per paper)
            # RandomAffine with translate=(0.1, 0.1) achieves this
            transforms.RandomAffine(
                degrees=0,  # No rotation here (already done above)
                translate=(0.1, 0.1),  # Random shifts: 10% in each direction
                scale=(0.9, 1.1),      # Random scaling: 0.9x to 1.1x (as per paper)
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


def load_dataset_paths():
    """
    Load all image paths and labels from the dataset directories
    
    Returns:
        image_paths: List of all image paths
        labels: List of corresponding labels
    """
    image_paths = []
    labels = []
    
    # Load anemic images (label = 1)
    if os.path.exists(config.ANEMIC_DIR):
        anemic_files = [f for f in os.listdir(config.ANEMIC_DIR) if f.endswith('.png')]
        for filename in anemic_files:
            image_paths.append(os.path.join(config.ANEMIC_DIR, filename))
            labels.append(1)
        print(f"Loaded {len(anemic_files)} anemic images")
    
    # Load non-anemic images (label = 0)
    if os.path.exists(config.NON_ANEMIC_DIR):
        non_anemic_files = [f for f in os.listdir(config.NON_ANEMIC_DIR) if f.endswith('.png')]
        for filename in non_anemic_files:
            image_paths.append(os.path.join(config.NON_ANEMIC_DIR, filename))
            labels.append(0)
        print(f"Loaded {len(non_anemic_files)} non-anemic images")
    
    print(f"Total images loaded: {len(image_paths)}")
    return image_paths, labels


def create_data_loaders(batch_size: int = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders
    
    Args:
        batch_size: Batch size for data loaders (default: from config)
        
    Returns:
        train_loader, val_loader, test_loader
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    
    # Load all image paths and labels
    image_paths, labels = load_dataset_paths()
    
    # Calculate split sizes
    total_size = len(image_paths)
    train_size = int(config.TRAIN_SPLIT * total_size)
    val_size = int(config.VAL_SPLIT * total_size)
    test_size = total_size - train_size - val_size
    
    print(f"\nDataset split:")
    print(f"  Train: {train_size} images")
    print(f"  Validation: {val_size} images")
    print(f"  Test: {test_size} images")
    
    # Create full dataset
    full_dataset = AnemiaDataset(image_paths, labels, transform=None)
    
    # Split dataset
    torch.manual_seed(config.RANDOM_SEED)
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )
    
    # Apply transforms
    train_transform = get_transforms(augment=config.USE_AUGMENTATION)
    val_transform = get_transforms(augment=False)
    
    # Update transforms for each split
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform
    test_dataset.dataset.transform = val_transform
    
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

