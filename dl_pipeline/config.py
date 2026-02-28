"""
=============================================================================
DL PIPELINE CONFIGURATION
=============================================================================

This module contains all configuration settings for the YOLOv8 deep learning
pipeline for traffic congestion detection.

Usage:
    from config import DATASET_PATH, TRAIN_PATH, MODEL_SIZE
"""

import os
import torch

# ============================================================================
# DATASET PATHS
# ============================================================================

# Base path to the detection dataset (YOLO format)
DATASET_PATH = r"c:\Users\TEJA\PycharmProjects\san\OD-DermaDoc\dataset"

# Paths to each split
TRAIN_PATH = os.path.join(DATASET_PATH, "train")
VALID_PATH = os.path.join(DATASET_PATH, "valid")
TEST_PATH = os.path.join(DATASET_PATH, "test")

# Output directory for results, models, and visualizations
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "results")


# ============================================================================
# CLASS DEFINITIONS (Traffic Congestion Types)
# ============================================================================

# Class ID to Code mapping
CLASS_CODES = {
    0: "congested",
    1: "uncongested",
}

# Class ID to Full Name mapping
CLASS_NAMES = {
    0: "Congested Traffic",
    1: "Uncongested Traffic",
}

# Class severity levels (Optional, kept for generic structure: 0=low, 1=high)
CLASS_SEVERITY = {
    0: 1,  # Congested
    1: 0,  # Uncongested
}

# Number of classes
NUM_CLASSES = len(CLASS_CODES)


# ============================================================================
# YOLOV8 MODEL SETTINGS
# ============================================================================

# Model size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
# Recommended for RTX 5050 8GB: 'n' or 's'
MODEL_SIZE = 'n'

# Model variant (detection)
MODEL_NAME = f"yolov8{MODEL_SIZE}.pt"


# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================

# Number of training epochs
# Quick test: 2-5, Normal: 50-100, Full training: 100-300
EPOCHS = 50

# Batch size (reduce if GPU memory errors occur)
# RTX 5050 8GB: recommended 8-16
BATCH_SIZE = 4

# Input image size (must be divisible by 32)
IMAGE_SIZE = 480

# Learning rate (YOLO default is usually good)
LEARNING_RATE = 0.01

# Weight decay for regularization
WEIGHT_DECAY = 0.0005

# Patience for early stopping (epochs without improvement)
PATIENCE = 10

# Workers for data loading
WORKERS = 0


# ============================================================================
# GPU SETTINGS
# ============================================================================

# Device selection
def get_device():
    """Get the best available device for training."""
    if torch.cuda.is_available():
        device = 'cuda'
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✅ GPU detected: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = 'cpu'
        print("⚠️ No GPU detected, using CPU (training will be slow)")
    return device

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================

# Colors for class visualization (BGR format for OpenCV)
CLASS_COLORS = [
    (0, 0, 255),       # Red - Congested
    (0, 255, 0),       # Green - Uncongested
]

# Confidence threshold for inference
CONF_THRESHOLD = 0.25

# IoU threshold for NMS
IOU_THRESHOLD = 0.45


# ============================================================================
# SUPPORTED FILE EXTENSIONS
# ============================================================================

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


# ============================================================================
# RANDOM SEED (for reproducibility)
# ============================================================================

RANDOM_SEED = 42


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


def get_data_yaml_path():
    """Get path to data.yaml file."""
    return os.path.join(DATASET_PATH, "data.yaml")


def print_config():
    """Print current configuration."""
    print("\n" + "=" * 60)
    print("DL PIPELINE CONFIGURATION")
    print("=" * 60)
    print(f"  Dataset: {DATASET_PATH}")
    print(f"  Model: {MODEL_NAME}")
    print(f"  Classes: {NUM_CLASSES}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  Device: {DEVICE}")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 60 + "\n")


# Create output directory on import
ensure_output_dir()
