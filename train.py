"""
Training script for 2D to 3D image reconstruction models
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from datetime import datetime
import matplotlib.pyplot as plt
from data_loader import DataLoader, create_tf_dataset
from models import get_model
from config import *


class ModelTrainer:
    """Handle model training and evaluation"""
    
    def __init__(self, model_type='basic', load_samples=None):
        """
        Initialize trainer
        
        Args:
            model_type: 'basic', 'vgg16', or 'resnet50'
            load_samples: Number of samples to load (None for all)
        """
        self.model_type = model_type
        self.load_samples = load_samples
        self.model = None
        self.history = None
        
        # Create timestamp for this training run
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.model_save_path = os.path.join(MODELS_DIR, f"{model_type}_{self.timestamp}")
        os.makedirs(self.model_save_path, exist_ok=True)
        
        print(f"Initializing trainer for {model_type} model")
        print(f"Model will be saved to: {self.model_save_path}")
    
    def load_data(self):
        """Load and prepare dataset"""
        print("\n" + "="*50)
        print("Loading dataset...")
        print("="*50)
        
        loader = DataLoader(IMAGES_DIR, LABELS_FILE)
        X, Y = loader.load_dataset(max_samples=self.load_samples)
        
        # Split data
        (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = loader.split_data(X, Y)
        
        print(f"\nDataset shapes:")
        print(f"  Train: X={X_train.shape}, Y={Y_train.shape}")
        print(f"  Val:   X={X_val.shape}, Y={Y_val.shape}")
        print(f"  Test:  X={X_test.shape}, Y={Y_test.shape}")
        
        return (X_train, Y_train), (X_val, Y_val), (X_test, Y_test)
    
    def build_model(self):
        """Build and compile model"""
        print("\n" + "="*50)
        print(f"Building {self.model_type} model...")
        print("="*50)
        
        self.model = get_model(self.model_type)
        
        print(f"\nModel: {self.model.name}")
        print(f"Total parameters: {self.model.count_params():,}")
        
        return self.model
    
    def get_callbacks(self):
        """Create training callbacks"""
        callbacks = []
        
        # Model checkpoint - save best model
        checkpoint_path = os.path.join(self.model_save_path, "best_model.h5")
        checkpoint = keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        )
        callbacks.append(checkpoint)
        
        # Early stopping
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stop)
        
        # Reduce learning rate on plateau
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # TensorBoard logging
        log_dir = os.path.join(LOGS_DIR, f"{self.model_type}_{self.timestamp}")
        tensorboard = keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            write_graph=True
        )
        callbacks.append(tensorboard)
        
        return callbacks
    
    def train(self, X_train, Y_train, X_val, Y_val, epochs=EPOCHS):
        """Train the model"""
        print("\n" + "="*50)
        print("Starting training...")
        print("="*50)
        
        callbacks = self.get_callbacks()
        
        self.history = self.model.fit(
            X_train, Y_train,
            validation_data=(X_val, Y_val),
            epochs=epochs,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\nTraining completed!")
        
        return self.history
    
    def evaluate(self, X_test, Y_test):
        """Evaluate model on test set"""
        print("\n" + "="*50)
        print("Evaluating on test set...")
        print("="*50)
        
        results = self.model.evaluate(X_test, Y_test, batch_size=BATCH_SIZE, verbose=1)
        
        print(f"\nTest Results:")
        for metric_name, value in zip(self.model.metrics_names, results):
            print(f"  {metric_name}: {value:.6f}")
        
        return results
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot loss
        axes[0].plot(self.history.history['loss'], label='Train Loss')
        axes[0].plot(self.history.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot MAE
        axes[1].plot(self.history.history['mae'], label='Train MAE')
        axes[1].plot(self.history.history['val_mae'], label='Val MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].set_title('Training and Validation MAE')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(self.model_save_path, 'training_history.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"\nTraining history plot saved to: {plot_path}")
        
        plt.show()
    
    def save_final_model(self):
        """Save the final trained model"""
        final_model_path = os.path.join(self.model_save_path, "final_model.h5")
        self.model.save(final_model_path)
        print(f"\nFinal model saved to: {final_model_path}")
    
    def visualize_predictions(self, X_test, Y_test, num_samples=3):
        """Visualize model predictions"""
        print("\n" + "="*50)
        print("Generating prediction visualizations...")
        print("="*50)
        
        # Get predictions
        predictions = self.model.predict(X_test[:num_samples])
        
        for i in range(num_samples):
            fig, axes = plt.subplots(2, 5, figsize=(20, 8))
            
            # Show input 2D image
            axes[0, 0].imshow(X_test[i, :, :, 0], cmap='gray')
            axes[0, 0].set_title('Input 2D Image')
            axes[0, 0].axis('off')
            
            # Show some depth slices from ground truth
            for j in range(4):
                slice_idx = j * (DEPTH_SLICES // 4)
                axes[0, j+1].imshow(Y_test[i, :, :, slice_idx], cmap='gray')
                axes[0, j+1].set_title(f'GT Slice {slice_idx}')
                axes[0, j+1].axis('off')
            
            # Show predicted depth slices
            axes[1, 0].imshow(X_test[i, :, :, 0], cmap='gray')
            axes[1, 0].set_title('Input 2D Image')
            axes[1, 0].axis('off')
            
            for j in range(4):
                slice_idx = j * (DEPTH_SLICES // 4)
                axes[1, j+1].imshow(predictions[i, :, :, slice_idx], cmap='gray')
                axes[1, j+1].set_title(f'Pred Slice {slice_idx}')
                axes[1, j+1].axis('off')
            
            plt.suptitle(f'Sample {i+1}: Ground Truth (top) vs Prediction (bottom)')
            plt.tight_layout()
            
            # Save visualization
            viz_path = os.path.join(RESULTS_DIR, f'{self.model_type}_sample_{i+1}_{self.timestamp}.png')
            plt.savefig(viz_path, dpi=300, bbox_inches='tight')
            print(f"Saved visualization: {viz_path}")
            
            plt.show()


def main():
    """Main training pipeline"""
    print("="*70)
    print(" 2D to 3D Image Reconstruction - Training Pipeline")
    print("="*70)
    
    # Configuration
    MODEL_TYPE = 'basic'  # Change to 'vgg16' or 'resnet50' for transfer learning
    LOAD_SAMPLES = 1000  # Set to None to load all images
    
    print(f"\nConfiguration:")
    print(f"  Model Type: {MODEL_TYPE}")
    print(f"  Load Samples: {LOAD_SAMPLES if LOAD_SAMPLES else 'All'}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    
    # Initialize trainer
    trainer = ModelTrainer(model_type=MODEL_TYPE, load_samples=LOAD_SAMPLES)
    
    # Load data
    (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = trainer.load_data()
    
    # Build model
    trainer.build_model()
    
    # Train model
    trainer.train(X_train, Y_train, X_val, Y_val, epochs=EPOCHS)
    
    # Plot training history
    trainer.plot_training_history()
    
    # Evaluate on test set
    trainer.evaluate(X_test, Y_test)
    
    # Visualize predictions
    trainer.visualize_predictions(X_test, Y_test, num_samples=3)
    
    # Save final model
    trainer.save_final_model()
    
    print("\n" + "="*70)
    print(" Training completed successfully!")
    print("="*70)


if __name__ == "__main__":
    # Set random seeds for reproducibility
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    
    main()
