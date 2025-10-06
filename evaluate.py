"""
Evaluation and inference script for trained models
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2
from data_loader import DataLoader
from config import *


class ModelEvaluator:
    """Evaluate and visualize trained models"""
    
    def __init__(self, model_path):
        """
        Initialize evaluator
        
        Args:
            model_path: Path to saved model (.h5 file)
        """
        self.model_path = model_path
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load trained model"""
        print(f"Loading model from: {self.model_path}")
        self.model = keras.models.load_model(self.model_path)
        print(f"Model loaded successfully!")
        print(f"Model name: {self.model.name}")
    
    def predict_single_image(self, image_path):
        """
        Predict 3D volume from a single 2D image
        
        Args:
            image_path: Path to input image
        
        Returns:
            prediction: 3D volume prediction
        """
        loader = DataLoader(IMAGES_DIR, LABELS_FILE)
        img_2d = loader.load_image(image_path)
        
        if img_2d is None:
            print(f"Failed to load image: {image_path}")
            return None
        
        # Add batch dimension
        img_batch = np.expand_dims(img_2d, axis=0)
        
        # Predict
        prediction = self.model.predict(img_batch, verbose=0)
        
        return prediction[0]  # Remove batch dimension
    
    def visualize_3d_volume(self, volume_3d, title="3D Volume"):
        """
        Visualize 3D volume as multiple slices
        
        Args:
            volume_3d: 3D volume array (height, width, depth)
            title: Plot title
        """
        depth = volume_3d.shape[-1]
        num_slices = min(16, depth)
        
        cols = 4
        rows = (num_slices + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 3))
        axes = axes.flatten() if num_slices > 1 else [axes]
        
        for i in range(num_slices):
            slice_idx = i * (depth // num_slices)
            axes[i].imshow(volume_3d[:, :, slice_idx], cmap='gray')
            axes[i].set_title(f'Slice {slice_idx}')
            axes[i].axis('off')
        
        # Hide extra subplots
        for i in range(num_slices, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.show()
    
    def compare_predictions(self, image_path, ground_truth=None):
        """
        Compare input image with predicted 3D volume
        
        Args:
            image_path: Path to input image
            ground_truth: Optional ground truth 3D volume
        """
        # Load input image
        loader = DataLoader(IMAGES_DIR, LABELS_FILE)
        img_2d = loader.load_image(image_path)
        
        if img_2d is None:
            print(f"Failed to load image: {image_path}")
            return
        
        # Get prediction
        prediction = self.predict_single_image(image_path)
        
        if prediction is None:
            return
        
        # Visualize
        num_slices = 8
        fig, axes = plt.subplots(3 if ground_truth is not None else 2, num_slices + 1, 
                                 figsize=(20, 8 if ground_truth is not None else 6))
        
        # Row 0: Input image
        axes[0, 0].imshow(img_2d[:, :, 0], cmap='gray')
        axes[0, 0].set_title('Input 2D')
        axes[0, 0].axis('off')
        
        for i in range(1, num_slices + 1):
            axes[0, i].axis('off')
        
        # Row 1: Predicted slices
        axes[1, 0].imshow(img_2d[:, :, 0], cmap='gray')
        axes[1, 0].set_title('Input 2D')
        axes[1, 0].axis('off')
        
        for i in range(num_slices):
            slice_idx = i * (DEPTH_SLICES // num_slices)
            axes[1, i+1].imshow(prediction[:, :, slice_idx], cmap='gray')
            axes[1, i+1].set_title(f'Pred {slice_idx}')
            axes[1, i+1].axis('off')
        
        # Row 2: Ground truth (if available)
        if ground_truth is not None:
            axes[2, 0].imshow(img_2d[:, :, 0], cmap='gray')
            axes[2, 0].set_title('Input 2D')
            axes[2, 0].axis('off')
            
            for i in range(num_slices):
                slice_idx = i * (DEPTH_SLICES // num_slices)
                axes[2, i+1].imshow(ground_truth[:, :, slice_idx], cmap='gray')
                axes[2, i+1].set_title(f'GT {slice_idx}')
                axes[2, i+1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def create_3d_visualization(self, volume_3d, threshold=0.3):
        """
        Create 3D surface plot of the volume
        
        Args:
            volume_3d: 3D volume array
            threshold: Threshold for surface rendering
        """
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Sample points for visualization (reduce for performance)
        step = 4
        volume_sampled = volume_3d[::step, ::step, ::step]
        
        # Get coordinates where intensity is above threshold
        coords = np.where(volume_sampled > threshold)
        
        if len(coords[0]) > 0:
            # Get intensity values
            intensities = volume_sampled[coords]
            
            # Create scatter plot
            scatter = ax.scatter(coords[0], coords[1], coords[2], 
                               c=intensities, cmap='gray', 
                               marker='.', s=1, alpha=0.5)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z (Depth)')
            ax.set_title('3D Volume Visualization')
            
            plt.colorbar(scatter, ax=ax, label='Intensity')
        else:
            print(f"No voxels above threshold {threshold}")
        
        plt.show()
    
    def batch_evaluate(self, num_samples=10):
        """
        Evaluate model on multiple test samples
        
        Args:
            num_samples: Number of samples to evaluate
        """
        print(f"Evaluating {num_samples} samples...")
        
        # Load test data
        loader = DataLoader(IMAGES_DIR, LABELS_FILE)
        X, Y = loader.load_dataset(max_samples=num_samples)
        
        # Get predictions
        predictions = self.model.predict(X, batch_size=BATCH_SIZE, verbose=1)
        
        # Calculate metrics
        mse = np.mean((predictions - Y) ** 2)
        mae = np.mean(np.abs(predictions - Y))
        
        print(f"\nEvaluation Results:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
        
        # Visualize some samples
        for i in range(min(3, num_samples)):
            self.compare_predictions_with_data(X[i], predictions[i], Y[i], sample_idx=i)
    
    def compare_predictions_with_data(self, input_img, prediction, ground_truth, sample_idx=0):
        """Compare input, prediction, and ground truth"""
        num_slices = 8
        fig, axes = plt.subplots(3, num_slices + 1, figsize=(20, 8))
        
        # Row 0: Input image
        axes[0, 0].imshow(input_img[:, :, 0], cmap='gray')
        axes[0, 0].set_title('Input 2D')
        axes[0, 0].axis('off')
        
        for i in range(1, num_slices + 1):
            axes[0, i].axis('off')
        
        # Row 1: Predicted slices
        axes[1, 0].imshow(input_img[:, :, 0], cmap='gray')
        axes[1, 0].set_title('Input 2D')
        axes[1, 0].axis('off')
        
        for i in range(num_slices):
            slice_idx = i * (DEPTH_SLICES // num_slices)
            axes[1, i+1].imshow(prediction[:, :, slice_idx], cmap='gray')
            axes[1, i+1].set_title(f'Pred {slice_idx}')
            axes[1, i+1].axis('off')
        
        # Row 2: Ground truth
        axes[2, 0].imshow(input_img[:, :, 0], cmap='gray')
        axes[2, 0].set_title('Input 2D')
        axes[2, 0].axis('off')
        
        for i in range(num_slices):
            slice_idx = i * (DEPTH_SLICES // num_slices)
            axes[2, i+1].imshow(ground_truth[:, :, slice_idx], cmap='gray')
            axes[2, i+1].set_title(f'GT {slice_idx}')
            axes[2, i+1].axis('off')
        
        plt.suptitle(f'Sample {sample_idx + 1}: Input (row 1), Prediction (row 2), Ground Truth (row 3)')
        plt.tight_layout()
        
        # Save
        save_path = os.path.join(RESULTS_DIR, f'evaluation_sample_{sample_idx + 1}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        
        plt.show()


def main():
    """Main evaluation script"""
    print("="*70)
    print(" Model Evaluation and Inference")
    print("="*70)
    
    # Specify model path
    MODEL_PATH = os.path.join(MODELS_DIR, "basic_20250105_120000", "best_model.h5")
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\nError: Model not found at {MODEL_PATH}")
        print("\nPlease update MODEL_PATH with the correct path to your trained model.")
        print(f"Available models in {MODELS_DIR}:")
        if os.path.exists(MODELS_DIR):
            for item in os.listdir(MODELS_DIR):
                print(f"  - {item}")
        return
    
    # Initialize evaluator
    evaluator = ModelEvaluator(MODEL_PATH)
    
    # Batch evaluation
    evaluator.batch_evaluate(num_samples=10)
    
    print("\n" + "="*70)
    print(" Evaluation completed!")
    print("="*70)


if __name__ == "__main__":
    main()
