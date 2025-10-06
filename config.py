"""
Configuration file for 2D to 3D image reconstruction project
"""
import os

# Paths
BASE_DIR = r"d:\Downloads\archive"
SUBSET_DIR = os.path.join(BASE_DIR, "subset")
IMAGES_DIR = os.path.join(SUBSET_DIR, "resized")
LABELS_FILE = os.path.join(SUBSET_DIR, "labels_clean.csv")

# Output directories
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")

# Create directories if they don't exist
for dir_path in [OUTPUT_DIR, MODELS_DIR, LOGS_DIR, RESULTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# Model parameters
IMG_HEIGHT = 128
IMG_WIDTH = 128
IMG_CHANNELS = 1  # Grayscale X-ray images
DEPTH_SLICES = 32  # Number of 3D depth slices to generate

# Training parameters
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# Transfer learning parameters
PRETRAINED_MODELS = ['vgg16', 'resnet50']
FREEZE_LAYERS = True  # Freeze pretrained layers initially
FINE_TUNE_EPOCHS = 20

# Data augmentation
USE_AUGMENTATION = True
AUGMENTATION_PARAMS = {
    'rotation_range': 10,
    'width_shift_range': 0.1,
    'height_shift_range': 0.1,
    'zoom_range': 0.1,
    'horizontal_flip': True,
    'fill_mode': 'nearest'
}

# Random seed for reproducibility
RANDOM_SEED = 42
