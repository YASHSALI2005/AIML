"""
Quick Start Script - Test the pipeline with minimal data
This script helps you verify everything is working before full training
"""
import os
import numpy as np
import tensorflow as tf
from data_loader import DataLoader
from models import get_model
from config import *

print("="*70)
print(" Quick Start - Testing 2D to 3D Pipeline")
print("="*70)

# Test 1: Check TensorFlow and GPU
print("\n[1/5] Checking TensorFlow installation...")
print(f"TensorFlow version: {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✓ GPU Available: {len(gpus)} GPU(s) detected")
    for gpu in gpus:
        print(f"  - {gpu}")
else:
    print("⚠ No GPU detected. Training will use CPU (slower)")

# Test 2: Check data availability
print("\n[2/5] Checking data availability...")
if os.path.exists(IMAGES_DIR):
    image_files = [f for f in os.listdir(IMAGES_DIR) if f.endswith('.png')]
    print(f"✓ Found {len(image_files)} images in {IMAGES_DIR}")
else:
    print(f"✗ Images directory not found: {IMAGES_DIR}")
    exit(1)

if os.path.exists(LABELS_FILE):
    print(f"✓ Labels file found: {LABELS_FILE}")
else:
    print(f"⚠ Labels file not found: {LABELS_FILE}")
    print("  Will proceed without labels")

# Test 3: Load sample data
print("\n[3/5] Loading sample data (10 images)...")
try:
    loader = DataLoader(IMAGES_DIR, LABELS_FILE)
    X, Y = loader.load_dataset(max_samples=10)
    print(f"✓ Successfully loaded data")
    print(f"  Input shape (2D): {X.shape}")
    print(f"  Output shape (3D): {Y.shape}")
except Exception as e:
    print(f"✗ Error loading data: {e}")
    exit(1)

# Test 4: Build models
print("\n[4/5] Building models...")

try:
    print("  Building Basic CNN...")
    basic_model = get_model('basic')
    print(f"  ✓ Basic CNN: {basic_model.count_params():,} parameters")
except Exception as e:
    print(f"  ✗ Error building Basic CNN: {e}")

try:
    print("  Building VGG16 Transfer Learning...")
    vgg_model = get_model('vgg16')
    print(f"  ✓ VGG16: {vgg_model.count_params():,} parameters")
except Exception as e:
    print(f"  ✗ Error building VGG16: {e}")

try:
    print("  Building ResNet50 Transfer Learning...")
    resnet_model = get_model('resnet50')
    print(f"  ✓ ResNet50: {resnet_model.count_params():,} parameters")
except Exception as e:
    print(f"  ✗ Error building ResNet50: {e}")

# Test 5: Quick training test (1 epoch)
print("\n[5/5] Running quick training test (1 epoch)...")
try:
    # Use basic model for quick test
    test_model = get_model('basic')
    
    # Split data
    split_idx = int(0.8 * len(X))
    X_train, X_val = X[:split_idx], X[split_idx:]
    Y_train, Y_val = Y[:split_idx], Y[split_idx:]
    
    print(f"  Train: {X_train.shape[0]} samples, Val: {X_val.shape[0]} samples")
    
    # Train for 1 epoch
    history = test_model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=1,
        batch_size=2,
        verbose=1
    )
    
    print(f"✓ Training test successful!")
    print(f"  Train Loss: {history.history['loss'][0]:.4f}")
    print(f"  Val Loss: {history.history['val_loss'][0]:.4f}")
    
except Exception as e:
    print(f"✗ Error during training test: {e}")
    import traceback
    traceback.print_exc()

# Summary
print("\n" + "="*70)
print(" Quick Start Summary")
print("="*70)
print("\n✓ All tests completed!")
print("\nNext steps:")
print("  1. For Basic CNN training:")
print("     python train.py")
print("\n  2. For Transfer Learning (VGG16/ResNet50):")
print("     python train_transfer_learning.py")
print("\n  3. To evaluate a trained model:")
print("     python evaluate.py")
print("\nTips:")
print("  - Start with LOAD_SAMPLES=1000 for faster testing")
print("  - Monitor training with TensorBoard:")
print("    tensorboard --logdir=output/logs")
print("  - Check output/models/ for saved models")
print("="*70)
