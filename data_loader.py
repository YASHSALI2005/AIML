"""
Data loading and preprocessing utilities for 2D to 3D reconstruction
"""
import os
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import tensorflow as tf
from config import *


class DataLoader:
    """Handle data loading and preprocessing for chest X-ray images"""
    
    def __init__(self, images_dir, labels_file):
        self.images_dir = images_dir
        self.labels_file = labels_file
        self.df = None
        self.load_labels()
        
    def load_labels(self):
        """Load labels from CSV file"""
        if os.path.exists(self.labels_file):
            self.df = pd.read_csv(self.labels_file)
            print(f"Loaded {len(self.df)} image labels")
        else:
            print(f"Warning: Labels file not found at {self.labels_file}")
            # Create a basic dataframe from available images
            image_files = [f for f in os.listdir(self.images_dir) if f.endswith('.png')]
            self.df = pd.DataFrame({'Image Index': image_files})
        
    def load_image(self, image_path, target_size=(IMG_HEIGHT, IMG_WIDTH)):
        """Load and preprocess a single image"""
        try:
            # Read image in grayscale
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None
            
            # Resize
            img = cv2.resize(img, target_size)
            
            # Normalize to [0, 1]
            img = img.astype(np.float32) / 255.0
            
            # Add channel dimension
            img = np.expand_dims(img, axis=-1)
            
            return img
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return None
    
    def generate_3d_target(self, img_2d):
        """
        Generate synthetic 3D target from 2D image
        This is a placeholder - in real scenarios, you'd have actual 3D CT scans
        Here we create depth slices with varying intensity
        """
        # Create depth dimension by applying different transformations
        depth_slices = []
        
        for i in range(DEPTH_SLICES):
            # Create depth effect by scaling intensity
            depth_factor = 1.0 - (abs(i - DEPTH_SLICES//2) / (DEPTH_SLICES//2)) * 0.5
            slice_img = img_2d * depth_factor
            
            # Add slight blur for depth layers further from center
            if i < DEPTH_SLICES//4 or i > 3*DEPTH_SLICES//4:
                kernel_size = 3
                slice_img = cv2.GaussianBlur(slice_img, (kernel_size, kernel_size), 0)
            
            depth_slices.append(slice_img)
        
        # Stack along depth dimension: (height, width, channels, depth)
        volume_3d = np.stack(depth_slices, axis=-1)
        
        return volume_3d
    
    def load_dataset(self, max_samples=None):
        """Load complete dataset"""
        X = []  # 2D images
        Y = []  # 3D volumes
        
        image_files = self.df['Image Index'].values
        if max_samples:
            image_files = image_files[:max_samples]
        
        print(f"Loading {len(image_files)} images...")
        
        for idx, img_name in enumerate(image_files):
            if idx % 500 == 0:
                print(f"Loaded {idx}/{len(image_files)} images...")
            
            img_path = os.path.join(self.images_dir, img_name)
            
            if not os.path.exists(img_path):
                continue
            
            # Load 2D image
            img_2d = self.load_image(img_path)
            if img_2d is None:
                continue
            
            # Generate 3D target
            img_3d = self.generate_3d_target(img_2d[:, :, 0])
            
            X.append(img_2d)
            Y.append(img_3d)
        
        X = np.array(X)
        Y = np.array(Y)
        
        print(f"Dataset loaded: X shape = {X.shape}, Y shape = {Y.shape}")
        
        return X, Y
    
    def split_data(self, X, Y, test_size=TEST_SPLIT, val_size=VALIDATION_SPLIT):
        """Split data into train, validation, and test sets"""
        # First split: separate test set
        X_temp, X_test, Y_temp, Y_test = train_test_split(
            X, Y, test_size=test_size, random_state=RANDOM_SEED
        )
        
        # Second split: separate validation from training
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, Y_train, Y_val = train_test_split(
            X_temp, Y_temp, test_size=val_size_adjusted, random_state=RANDOM_SEED
        )
        
        print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
        
        return (X_train, Y_train), (X_val, Y_val), (X_test, Y_test)
    
    def create_data_generator(self, use_augmentation=USE_AUGMENTATION):
        """Create data augmentation generator"""
        if use_augmentation:
            datagen = ImageDataGenerator(**AUGMENTATION_PARAMS)
        else:
            datagen = ImageDataGenerator()
        
        return datagen


def create_tf_dataset(X, Y, batch_size=BATCH_SIZE, shuffle=True):
    """Create TensorFlow dataset for efficient training"""
    dataset = tf.data.Dataset.from_tensor_slices((X, Y))
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=1000)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


if __name__ == "__main__":
    # Test data loading
    loader = DataLoader(IMAGES_DIR, LABELS_FILE)
    X, Y = loader.load_dataset(max_samples=100)
    print(f"Sample loaded: X={X.shape}, Y={Y.shape}")
