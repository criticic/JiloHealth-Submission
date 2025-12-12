# Tongue Segmentation

**YOLOv8**-based tongue segmentation model for medical image analysis. This project uses instance segmentation to detect and segment tongue regions from images.

> **Note**: This project uses YOLOv8 (Ultralytics) which is simpler and more modern than YOLOv5. Training is done directly from the project root - no need to clone separate repositories!

## 📁 Project Structure

```
Tounge-segmentation/
├── datasets/
│   ├── 分割标签/          # Segmentation labels (400 JSON files with base64 images)
│   ├── extracted_images/ # Extracted images (created by prepare_dataset.py)
│   └── yolov5-master/    # YOLOv5 code (not used, YOLOv8 is used instead)
├── yolo_dataset/         # Generated YOLO format dataset
│   ├── train/
│   │   ├── images/       # Training images
│   │   └── labels/       # Training labels (YOLO format)
│   ├── val/
│   │   ├── images/       # Validation images
│   │   └── labels/       # Validation labels
│   ├── test/
│   │   ├── images/       # Test images (optional)
│   │   └── labels/       # Test labels (optional)
│   └── tongue_data.yaml  # Dataset configuration
├── runs/
│   └── segment/          # Training results
│       └── tongue_seg_*/
│           ├── weights/
│           │   ├── best.pt   # Best model
│           │   └── last.pt   # Last epoch
│           └── results.png   # Training curves
├── prepare_dataset.py    # Dataset preparation (extract images, convert to YOLO)
├── train.py              # YOLOv8 training script
├── inference.py          # Inference script (single/batch/video/webcam)
├── requirements.txt      # Project dependencies (YOLOv8, PyTorch, OpenCV)
├── quick_start.sh        # Automated setup and training script
└── README.md            # This file
```

## 📊 Dataset

- **Total annotations**: 400 JSON files (LabelMe format)
- **Classes**: 1 class (`tongue`)
- **Annotation format**: Polygon segmentation masks
- **Image format**: JPG images (referenced in JSON files)

### Dataset Structure

The dataset follows LabelMe format with polygon annotations:

```json
{
  "version": "5.0.5",
  "shapes": [
    {
      "label": "tongue",
      "points": [[x1, y1], [x2, y2], ...],
      "shape_type": "polygon"
    }
  ],
  "imagePath": "..\\640\\a1.jpg",
  "imageHeight": 640,
  "imageWidth": 640
}
```

### Data Preparation

The annotations are stored in `datasets/分割标签/` folder with files named `a1.json` through `a400.json`. Each JSON file contains polygon coordinates for tongue segmentation.

## 🚀 Quick Start

### Complete Workflow

```bash
# 1. Navigate to project directory
cd /Users/jishu/Documents/Inter_IIT_Jilo/Tounge-segmentation

# 2. Install dependencies
pip install -r datasets/requirements.txt

# 3. Prepare dataset (unzip files + convert to YOLO format)
python prepare_dataset.py

# 4. Train the model
cd datasets
python train.py --data ../yolo_dataset/tongue_data.yaml --weights yolov5s-seg.pt --img 640 --epochs 100

# 5. Run inference on new images
python detect.py --weights runs/train/exp/weights/best.pt --source path/to/images
```

### Installation

```bash
cd /Users/jishu/Documents/Inter_IIT_Jilo/Tounge-segmentation/datasets

# Install dependencies
pip install -r requirements.txt

# Or install manually
pip install torch torchvision opencv-python numpy matplotlib PyYAML tqdm scipy tensorboard
```

### Requirements

- Python >= 3.7
- PyTorch >= 1.7.0
- torchvision >= 0.8.1
- opencv-python >= 4.1.2
- numpy >= 1.18.5
- matplotlib >= 3.2.2
- PyYAML >= 5.3.1
- tqdm >= 4.41.0
- scipy >= 1.4.1
- tensorboard >= 2.4.1

See `requirements.txt` for complete list.

## 🏋️ Training

### Prepare Dataset

**Automated Setup (Recommended)**

Use the provided `prepare_dataset.py` script to automatically:
- Unzip all archive files (yolov5-master.zip, 分割标签.zip, 检测标签.zip)
- Convert LabelMe JSON annotations to YOLO segmentation format
- Split dataset into train/val/test sets (70/20/10%)
- Generate YAML configuration file

```bash
# Run the preparation script
python prepare_dataset.py
```

This will create a `yolo_dataset/` folder with the following structure:

```
yolo_dataset/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── tongue_data.yaml
```

**Manual Setup (Alternative)**

If you prefer manual setup or need to customize paths:

1. **Unzip archive files**:

```bash
cd datasets
unzip yolov5-master.zip
unzip 分割标签.zip
unzip 检测标签.zip
```

2. **Convert LabelMe to YOLO format**: Use the conversion functions in `prepare_dataset.py` or implement your own converter. The JSON annotations need to be converted to YOLO segmentation format (polygon coordinates normalized to [0,1]).

3. **Create dataset YAML file** (`tongue_data.yaml`):

```yaml
# Dataset configuration for YOLOv5

# Paths (relative to YAML file)
path: /path/to/yolo_dataset  # dataset root dir
train: train/images          # train images
val: val/images              # val images
test: test/images            # test images (optional)

# Classes
nc: 1                        # number of classes
names: ['tongue']            # class names
```

### Train Model

We use **YOLOv8** (Ultralytics) for training - much simpler than YOLOv5!

#### Setup

```bash
# Navigate to project root
cd /Users/jishu/Documents/Inter_IIT_Jilo/Tounge-segmentation

# Install requirements
pip install -r requirements.txt

# Or install just ultralytics
pip install ultralytics torch torchvision opencv-python
```

#### Training Commands

Run training directly from the project root:

```bash
# Basic training with YOLOv8n-seg (nano, fastest)
python train.py --data yolo_dataset/tongue_data.yaml --model n --epochs 100 --batch 16

# YOLOv8s-seg (small, recommended)
python train.py --data yolo_dataset/tongue_data.yaml --model s --epochs 100 --batch 16

# YOLOv8m-seg (medium, better accuracy)
python train.py --data yolo_dataset/tongue_data.yaml --model m --epochs 100 --batch 8

# YOLOv8l-seg (large, high accuracy)
python train.py --data yolo_dataset/tongue_data.yaml --model l --epochs 150 --batch 4

# Train with validation and export to ONNX
python train.py \
    --data yolo_dataset/tongue_data.yaml \
    --model s \
    --epochs 150 \
    --batch 16 \
    --imgsz 640 \
    --device 0 \
    --validate \
    --export onnx
```

**Training Arguments:**
- `--data`: Path to data.yaml (required)
- `--model`: Model size - n(nano), s(small), m(medium), l(large), x(xlarge)
- `--epochs`: Number of training epochs (default: 100)
- `--batch`: Batch size (default: 16)
- `--imgsz`: Image size (default: 640)
- `--device`: Device - cpu, cuda, 0, 1, etc.
- `--validate`: Run validation after training
- `--export`: Export format - onnx, torchscript, coreml, tflite

## 🔍 Inference

Run inference on images, directories, videos, or webcam using the trained model.

### Single Image Inference

```bash
# Basic inference on single image
python inference.py \
    --weights runs/segment/tongue_seg_*/weights/best.pt \
    --source test_image.jpg \
    --output inference_results

# With custom confidence threshold
python inference.py \
    --weights runs/segment/tongue_seg_*/weights/best.pt \
    --source test_image.jpg \
    --output results \
    --conf 0.5 \
    --iou 0.7
```

**Output files** (for each image):
- `*_prediction.png` - Visualization with masks and bounding boxes
- `*_mask.png` - Binary segmentation mask
- `*_overlay.png` - Colored overlay on original image
- `*_results.json` - Detailed results (coordinates, confidence, area, etc.)

### Batch Inference (Directory)

```bash
# Process all images in a directory
python inference.py \
    --weights runs/segment/tongue_seg_*/weights/best.pt \
    --source test_images/ \
    --output batch_results

# Without visualizations
python inference.py \
    --weights best.pt \
    --source images/ \
    --output results \
    --no-visualize \
    --no-mask
```

**Output**: 
- Individual results for each image
- `summary.json` - Summary of all processed images

### Video Inference

```bash
# Process video file
python inference.py \
    --weights runs/segment/tongue_seg_*/weights/best.pt \
    --source video.mp4 \
    --output output_video.mp4

# Or to a directory
python inference.py \
    --weights best.pt \
    --source video.mp4 \
    --output results/
```

### Webcam Inference

```bash
# Real-time webcam inference
python inference.py \
    --weights runs/segment/tongue_seg_*/weights/best.pt \
    --source 0

# Press 'q' to quit
```

### Python API

```python
from inference import TongueSegmentationInference

# Initialize inference engine
inference = TongueSegmentationInference(
    weights_path='runs/segment/tongue_seg_*/weights/best.pt',
    conf_threshold=0.25,
    iou_threshold=0.7,
    device='cuda'  # or 'cpu'
)

# Single image
result = inference.predict_single(
    image_path='test.jpg',
    save_dir='results',
    visualize=True,
    save_mask=True
)

print(f"Detected {result['num_detections']} tongue(s)")
print(f"Processing time: {result['processing_time']}")

# Batch inference
results = inference.predict_batch(
    input_dir='test_images/',
    output_dir='batch_results'
)

# Video inference
video_result = inference.predict_video(
    video_path='input.mp4',
    output_path='output.mp4'
)
```

### Inference Parameters

- `--weights`: Path to trained model weights (required)
- `--source`: Input source - image, directory, video, or webcam ID (required)
- `--output`: Output directory or video path (default: `inference_results`)
- `--conf`: Confidence threshold (default: 0.25)
- `--iou`: IoU threshold for NMS (default: 0.7)
- `--imgsz`: Image size for inference (default: 640)
- `--device`: Device to use - cpu, cuda, 0, 1, etc.
- `--no-visualize`: Disable saving visualizations
- `--no-mask`: Disable saving binary masks

## 📈 Validation

Validate model performance:

```bash
# Using training script
python train.py --data yolo_dataset/tongue_data.yaml --validate

# Or directly with ultralytics
yolo segment val model=runs/segment/tongue_seg_*/weights/best.pt data=yolo_dataset/tongue_data.yaml
```

## 💾 Export Model

Export trained model to different formats:

```bash
# Export during training
python train.py --data yolo_dataset/tongue_data.yaml --model s --export onnx

# Or export after training
from ultralytics import YOLO

model = YOLO('runs/segment/tongue_seg_*/weights/best.pt')

# ONNX (for deployment)
model.export(format='onnx')

# TensorFlow Lite (for mobile)
model.export(format='tflite')

# CoreML (for iOS)
model.export(format='coreml')

# TensorRT (for NVIDIA GPUs)
model.export(format='engine')
```

## 📊 Results

After training, results will be saved in `runs/segment/tongue_seg_*/`:

- `weights/best.pt`: Best model checkpoint
- `weights/last.pt`: Last epoch checkpoint
- `results.png`: Training curves (loss, mAP, precision, recall)
- `confusion_matrix.png`: Confusion matrix
- `val_batch*.jpg`: Validation batch predictions with masks
- `PR_curve.png`: Precision-Recall curve
- `F1_curve.png`: F1 score curve

## 🎯 Use Cases

- **Medical Diagnosis**: Tongue analysis for Traditional Chinese Medicine (TCM)
- **Health Monitoring**: Automated tongue color and coating analysis
- **Research**: Tongue feature extraction for disease prediction
- **Clinical Applications**: Assist doctors in tongue examination

## 📝 Data Format Conversion

### Understanding the Formats

**LabelMe Format (Input)**
```json
{
  "version": "5.0.5",
  "shapes": [
    {
      "label": "tongue",
      "points": [[x1, y1], [x2, y2], ...],  // Absolute pixel coordinates
      "shape_type": "polygon"
    }
  ],
  "imagePath": "image.jpg",
  "imageHeight": 640,
  "imageWidth": 640
}
```

**YOLO Segmentation Format (Output)**
```
class_id x1 y1 x2 y2 x3 y3 ... xn yn
```
Where all coordinates are normalized to [0, 1] range.

### Conversion Process

The `prepare_dataset.py` script handles conversion automatically, but here's the core logic:

```python
def labelme_to_yolo_segmentation(json_path, img_width, img_height):
    """Convert LabelMe JSON to YOLO segmentation format"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    yolo_lines = []
    class_map = {'tongue': 0}  # Class mapping
    
    for shape in data['shapes']:
        if shape['shape_type'] == 'polygon':
            label = shape['label']
            class_id = class_map.get(label, 0)
            points = shape['points']
            
            # Normalize coordinates to [0, 1]
            normalized_coords = []
            for x, y in points:
                norm_x = max(0, min(1, x / img_width))
                norm_y = max(0, min(1, y / img_height))
                normalized_coords.extend([norm_x, norm_y])
            
            # Format: <class_id> <x1> <y1> <x2> <y2> ... <xn> <yn>
            line = f"{class_id} " + " ".join(f"{c:.6f}" for c in normalized_coords)
            yolo_lines.append(line)
    
    return yolo_lines
```

### Dataset Organization

After conversion, your dataset should follow this structure:

```
yolo_dataset/
├── train/
│   ├── images/          # Training images
│   │   ├── a1.jpg
│   │   ├── a2.jpg
│   │   └── ...
│   └── labels/          # Training labels (same filename as images)
│       ├── a1.txt
│       ├── a2.txt
│       └── ...
├── val/
│   ├── images/          # Validation images
│   └── labels/          # Validation labels
├── test/
│   ├── images/          # Test images (optional)
│   └── labels/          # Test labels (optional)
└── tongue_data.yaml     # Dataset configuration
```

## 🛠️ Troubleshooting

### Common Issues

1. **No images found in dataset**
   - **Cause**: Images embedded as base64 in JSON files
   - **Solution**: Run `python prepare_dataset.py` to extract images automatically
   ```bash
   python prepare_dataset.py
   # This will extract 400 images from JSON files to datasets/extracted_images/
   ```

2. **CUDA out of memory**
   - Reduce batch size: `--batch 8` or `--batch 4`
   - Use smaller model: `--model n` instead of `--model m` or `--model l`
   - Reduce image size: `--imgsz 512` or `--imgsz 384`

3. **ModuleNotFoundError: No module named 'ultralytics'**
   - **Solution**: Install ultralytics package
   ```bash
   pip install ultralytics
   ```

4. **No labels found / Empty labels directory**
   - Check dataset YAML paths are correct
   - Verify `yolo_dataset/train/labels/` contains `.txt` files
   - Re-run `prepare_dataset.py` if labels are missing

5. **Low mAP / Poor segmentation quality**
   - Train for more epochs: `--epochs 200` or `--epochs 300`
   - Use larger model: `--model m` or `--model l`
   - Lower confidence threshold during inference: `conf=0.1`
   - Check data quality: Verify masks match images correctly

6. **Training stops early**
   - This is early stopping (patience=50 epochs without improvement)
   - Increase patience or disable: Modify `train.py`
   - Might indicate: model has converged, data is too easy, or learning rate issues

## 📚 References

- [YOLOv5 Documentation](https://docs.ultralytics.com/)
- [YOLOv5 GitHub](https://github.com/ultralytics/yolov5)
- [LabelMe Annotation Tool](https://github.com/wkentaro/labelme)

## 📄 License

This project uses YOLOv5 which is licensed under GPL-3.0.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or issues, please open an issue in the repository.

---

**Note**: This project is part of the Inter IIT Jilo medical imaging initiative.

