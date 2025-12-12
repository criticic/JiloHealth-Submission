"""
Dataset preparation script for Tongue Segmentation
Unzips archives, converts LabelMe to YOLO format, and splits dataset
"""

import json
import zipfile
import shutil
from pathlib import Path
from typing import Tuple, List
import random
import base64
import cv2
import numpy as np


def unzip_files(datasets_dir: Path):
    """Unzip all archive files in the datasets directory"""
    print("=" * 60)
    print("Step 1: Unzipping archive files")
    print("=" * 60)
    
    zip_files = [
        'yolov5-master.zip',
        '分割标签.zip',
        '检测标签.zip'
    ]
    
    for zip_file in zip_files:
        zip_path = datasets_dir / zip_file
        if zip_path.exists():
            print(f"\nUnzipping: {zip_file}")
            try:
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    # Extract to a folder with the same name (without .zip)
                    extract_dir = datasets_dir / zip_file.replace('.zip', '')
                    zip_ref.extractall(extract_dir)
                print(f"✓ Successfully extracted to: {extract_dir}")
            except Exception as e:
                print(f"✗ Error extracting {zip_file}: {e}")
        else:
            print(f"⚠ {zip_file} not found, skipping...")


def extract_image_from_json(json_path: Path, output_dir: Path) -> Path:
    """
    Extract base64-encoded image from LabelMe JSON and save it
    
    Args:
        json_path: Path to LabelMe JSON file
        output_dir: Directory to save extracted image
    
    Returns:
        Path to saved image file
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Get base64 image data
    image_data_b64 = data.get('imageData', None)
    if not image_data_b64:
        raise ValueError(f"No imageData found in {json_path}")
    
    # Decode base64 to image
    image_data = base64.b64decode(image_data_b64)
    nparr = np.frombuffer(image_data, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Create output path
    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = json_path.stem
    image_path = output_dir / f"{base_name}.jpg"
    
    # Save image
    cv2.imwrite(str(image_path), image)
    
    return image_path


def labelme_to_yolo_segmentation(json_path: Path, img_width: int, img_height: int) -> List[str]:
    """
    Convert LabelMe JSON annotation to YOLO segmentation format
    
    Args:
        json_path: Path to LabelMe JSON file
        img_width: Image width in pixels
        img_height: Image height in pixels
    
    Returns:
        List of YOLO format annotation lines
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    yolo_lines = []
    class_map = {'tongue': 0}  # tongue is class 0
    
    for shape in data['shapes']:
        if shape['shape_type'] == 'polygon':
            label = shape['label']
            if label not in class_map:
                continue
            
            class_id = class_map[label]
            points = shape['points']
            
            # Normalize coordinates to [0, 1]
            normalized_coords = []
            for x, y in points:
                norm_x = x / img_width
                norm_y = y / img_height
                # Clip to [0, 1] range
                norm_x = max(0, min(1, norm_x))
                norm_y = max(0, min(1, norm_y))
                normalized_coords.extend([norm_x, norm_y])
            
            # Format: <class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>
            line = f"{class_id} " + " ".join(f"{coord:.6f}" for coord in normalized_coords)
            yolo_lines.append(line)
    
    return yolo_lines


def convert_dataset(
    json_dir: Path,
    images_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42
):
    """
    Convert LabelMe dataset to YOLO format and split into train/val/test
    
    Args:
        json_dir: Directory containing JSON annotation files
        images_dir: Directory to save extracted images (will be created)
        output_dir: Output directory for YOLO dataset
        train_ratio: Proportion of training data
        val_ratio: Proportion of validation data
        test_ratio: Proportion of test data
        seed: Random seed for reproducibility
    """
    print("\n" + "=" * 60)
    print("Step 2: Extracting images from JSON files")
    print("=" * 60)
    
    # Create images directory
    images_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all JSON files
    json_files = list(json_dir.glob('*.json'))
    print(f"\nFound {len(json_files)} JSON annotation files")
    
    if len(json_files) == 0:
        print("⚠ No JSON files found! Check the json_dir path.")
        return
    
    # Extract images from JSON files
    print("\nExtracting images from base64 data...")
    extracted_count = 0
    for json_file in json_files:
        try:
            extract_image_from_json(json_file, images_dir)
            extracted_count += 1
            if extracted_count % 50 == 0:
                print(f"  Extracted {extracted_count}/{len(json_files)} images...")
        except Exception as e:
            print(f"  ⚠ Error extracting image from {json_file.name}: {e}")
    
    print(f"✓ Successfully extracted {extracted_count} images to {images_dir}")
    
    print("\n" + "=" * 60)
    print("Step 3: Converting to YOLO format")
    print("=" * 60)
    
    random.seed(seed)
    
    # Create output directories
    splits = ['train', 'val', 'test']
    for split in splits:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Get all JSON files
    json_files = list(json_dir.glob('*.json'))
    print(f"\nFound {len(json_files)} JSON annotation files")
    
    if len(json_files) == 0:
        print("⚠ No JSON files found! Check the json_dir path.")
        return
    
    # Shuffle and split
    random.shuffle(json_files)
    n_total = len(json_files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_files = json_files[:n_train]
    val_files = json_files[n_train:n_train + n_val]
    test_files = json_files[n_train + n_val:]
    
    print(f"\nDataset split:")
    print(f"  Training:   {len(train_files)} files ({train_ratio*100:.0f}%)")
    print(f"  Validation: {len(val_files)} files ({val_ratio*100:.0f}%)")
    print(f"  Test:       {len(test_files)} files ({test_ratio*100:.0f}%)")
    
    # Process each split
    split_data = {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }
    
    for split_name, files in split_data.items():
        print(f"\nProcessing {split_name} set...")
        converted = 0
        skipped = 0
        
        for json_file in files:
            # Read JSON to get image info
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Get image path and dimensions
            image_path_str = data.get('imagePath', '')
            img_height = data.get('imageHeight', 640)
            img_width = data.get('imageWidth', 640)
            
            # Find the actual image file
            # The imagePath in JSON might be relative like "..\\640\\a1.jpg"
            image_name = Path(image_path_str).name
            image_file = None
            
            # Search for the image in images_dir
            if images_dir.exists():
                potential_image = images_dir / image_name
                if potential_image.exists():
                    image_file = potential_image
                else:
                    # Try searching in subdirectories
                    for img in images_dir.rglob(image_name):
                        image_file = img
                        break
            
            if image_file is None or not image_file.exists():
                # If image not found, try to extract base name from JSON filename
                base_name = json_file.stem
                for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                    potential_image = images_dir / f"{base_name}{ext}"
                    if potential_image.exists():
                        image_file = potential_image
                        break
            
            if image_file is None:
                skipped += 1
                continue
            
            # Convert annotations
            yolo_lines = labelme_to_yolo_segmentation(json_file, img_width, img_height)
            
            if len(yolo_lines) == 0:
                skipped += 1
                continue
            
            # Copy image and save label
            base_name = image_file.stem
            
            # Copy image
            dst_image = output_dir / split_name / 'images' / image_file.name
            shutil.copy2(image_file, dst_image)
            
            # Save label
            label_file = output_dir / split_name / 'labels' / f"{base_name}.txt"
            with open(label_file, 'w') as f:
                f.write('\n'.join(yolo_lines))
            
            converted += 1
        
        print(f"  ✓ Converted: {converted} files")
        if skipped > 0:
            print(f"  ⚠ Skipped: {skipped} files (missing images or no annotations)")


def create_yaml_config(output_dir: Path, dataset_name: str = "tongue"):
    """Create YOLO dataset configuration YAML file"""
    print("\n" + "=" * 60)
    print("Step 4: Creating YAML configuration")
    print("=" * 60)
    
    yaml_content = f"""# Tongue Segmentation Dataset Configuration
# Dataset: {dataset_name}

# Paths (relative to this YAML file)
path: {output_dir.absolute()}  # dataset root dir
train: train/images  # train images (relative to 'path')
val: val/images      # val images (relative to 'path')
test: test/images    # test images (optional, relative to 'path')

# Classes
nc: 1  # number of classes
names: ['tongue']  # class names
"""
    
    yaml_file = output_dir / f'{dataset_name}_data.yaml'
    with open(yaml_file, 'w') as f:
        f.write(yaml_content)
    
    print(f"\n✓ YAML config created: {yaml_file}")
    return yaml_file


def print_summary(output_dir: Path):
    """Print dataset preparation summary"""
    print("\n" + "=" * 60)
    print("Step 5: Dataset Preparation Complete!")
    print("=" * 60)
    
    for split in ['train', 'val', 'test']:
        img_dir = output_dir / split / 'images'
        lbl_dir = output_dir / split / 'labels'
        
        n_images = len(list(img_dir.glob('*'))) if img_dir.exists() else 0
        n_labels = len(list(lbl_dir.glob('*.txt'))) if lbl_dir.exists() else 0
        
        print(f"\n{split.upper()}:")
        print(f"  Images: {n_images}")
        print(f"  Labels: {n_labels}")
    
    print("\n" + "=" * 60)
    print("Next Steps:")
    print("=" * 60)
    print("\n1. Install requirements (if not done already):")
    print("   pip install -r requirements.txt")
    print("\n2. Train the model (using YOLOv8):")
    print(f"   python train.py --data yolo_dataset/tongue_data.yaml --model s --epochs 100 --batch 16")
    print("\n3. Or run quick start:")
    print("   bash quick_start.sh")
    print("\n4. Validate the model:")
    print("   python train.py --data yolo_dataset/tongue_data.yaml --validate")
    print("\n5. Run inference:")
    print("   yolo segment predict model=runs/segment/tongue_seg_*/weights/best.pt source=path/to/image.jpg")
    print("\n✓ Using YOLOv8 (Ultralytics) - simpler than YOLOv5!")
    print()


def main():
    """Main function to prepare the dataset"""
    # Define paths
    project_root = Path(__file__).parent
    datasets_dir = project_root / 'datasets'
    
    print("\n" + "=" * 60)
    print("Tongue Segmentation Dataset Preparation")
    print("=" * 60)
    print(f"\nProject root: {project_root}")
    print(f"Datasets dir: {datasets_dir}")
    
    # Step 1: Unzip files
    unzip_files(datasets_dir)
    
    # Step 2: Convert and split dataset
    json_dir = datasets_dir / '分割标签'  # Segmentation labels
    
    # Images will be extracted from JSON files to this directory
    images_dir = datasets_dir / 'extracted_images'
    
    print(f"\n✓ JSON labels directory: {json_dir}")
    print(f"✓ Images will be extracted to: {images_dir}")
    
    output_dir = project_root / 'yolo_dataset'
    
    if json_dir.exists():
        convert_dataset(
            json_dir=json_dir,
            images_dir=images_dir,
            output_dir=output_dir,
            train_ratio=0.7,
            val_ratio=0.2,
            test_ratio=0.1,
            seed=42
        )
        
        # Step 4: Create YAML config
        yaml_file = create_yaml_config(output_dir)
        
        # Step 5: Print summary
        print_summary(output_dir)
    else:
        print(f"\n✗ Error: JSON directory not found: {json_dir}")
        print("Please check if the archive was extracted correctly.")


if __name__ == "__main__":
    main()

