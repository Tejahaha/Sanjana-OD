# Sanjana-OD: YOLOv8 Computer Vision Pipelines

This repository contains two end-to-end deep learning pipelines built on [YOLOv8](https://github.com/ultralytics/ultralytics):

1. **Skin Lesion Segmentation** (`main.py`) — instance segmentation of skin lesions for dermatological analysis.
2. **Traffic Congestion Detection** (`dl_pipeline/`) — object detection to classify road traffic as *congested* or *uncongested* from surveillance images.

---

## 1. Skin Lesion Segmentation (`main.py`)

A YOLOv8 segmentation pipeline that draws precise polygon masks around skin lesions in medical images.

### Dataset Format (YOLO Segmentation)

```
dataset/
├── train/
│   ├── images/   # .jpg / .png files
│   └── labels/   # .txt files (one per image)
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Each label line follows the YOLO segmentation format:

```
<class_id> x1 y1 x2 y2 x3 y3 ...   # normalized polygon coordinates (0–1)
```

### Key Features

- Parses and visualizes YOLO segmentation labels with color-coded polygon overlays.
- Trains a YOLOv8 segmentation model (`yolov8n-seg.pt` by default).
- Evaluates predictions and saves visualization outputs.

### Quick Start

```bash
# Inspect and visualise the dataset, then train
python main.py
```

---

## 2. Traffic Congestion Detection (`dl_pipeline/`)

A modular YOLOv8 object detection pipeline that classifies traffic as **congested** or **uncongested** from road/surveillance camera images.

### Class Labels

| ID | Code | Description |
|----|------|-------------|
| 0 | `congested` | Congested Traffic |
| 1 | `uncongested` | Uncongested Traffic |

### Pipeline Steps

| Step | Script | Description |
|------|--------|-------------|
| 0 | `step0_split_dataset.py` | Split raw data into train/valid/test |
| 0 | `step0_dataset_check.py` | Verify dataset structure & visualize samples |
| 1 | `step1_prepare_data.py` | Generate `data.yaml` for YOLOv8 |
| 2 | `step2_train.py` | Train YOLOv8 detection model |
| 3 | `step3_validate.py` | Evaluate & visualize predictions |
| 4 | `step4_inference.py` | Run inference on new images |

### Quick Start

```bash
# Run the full pipeline
python dl_pipeline/run_pipeline.py

# Quick test (2 epochs)
python dl_pipeline/run_pipeline.py --quick

# Train for 100 epochs
python dl_pipeline/run_pipeline.py --epochs 100

# Run a single step
python dl_pipeline/run_pipeline.py --step 2
```

### Inference on New Images

```bash
# Single image
python dl_pipeline/step4_inference.py --image path/to/image.jpg

# Folder of images
python dl_pipeline/step4_inference.py --folder path/to/images/
```

### Configuration (`dl_pipeline/config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EPOCHS` | 50 | Training epochs |
| `BATCH_SIZE` | 4 | Batch size (reduce if GPU OOM) |
| `IMAGE_SIZE` | 480 | Input image size (must be divisible by 32) |
| `MODEL_SIZE` | `'n'` | Model size: `n` / `s` / `m` / `l` / `x` |
| `CONF_THRESHOLD` | 0.25 | Detection confidence threshold |

### Output Structure

```
dl_pipeline/
└── results/
    ├── yolov8_det/
    │   └── weights/
    │       ├── best.pt   # Best model checkpoint
    │       └── last.pt   # Latest checkpoint
    ├── step0_samples.png        # Dataset sample visualization
    └── step3_validation.png     # Validation result visualization
```

---

## Hardware Requirements

- **GPU**: NVIDIA GPU with CUDA support (8 GB+ VRAM recommended)
- **RAM**: 16 GB+
- **Disk**: ~5 GB for dataset and model weights

## Dependencies

```bash
pip install ultralytics opencv-python matplotlib numpy torch
```
