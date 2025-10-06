"""
Interactive Training Launcher
Helps you choose which model to train with easy configuration
"""
import os
import sys

def print_header():
    print("="*70)
    print(" 2D to 3D Image Reconstruction - Training Launcher")
    print("="*70)
    print()

def get_user_choice(prompt, options):
    """Get user choice from a list of options"""
    print(prompt)
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    
    while True:
        try:
            choice = input("\nEnter your choice (number): ").strip()
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(options):
                return choice_idx
            else:
                print(f"Please enter a number between 1 and {len(options)}")
        except ValueError:
            print("Please enter a valid number")
        except KeyboardInterrupt:
            print("\n\nCancelled by user")
            sys.exit(0)

def get_number_input(prompt, default, min_val=None, max_val=None):
    """Get numeric input from user"""
    while True:
        try:
            user_input = input(f"{prompt} (default: {default}): ").strip()
            if not user_input:
                return default
            
            value = int(user_input)
            
            if min_val is not None and value < min_val:
                print(f"Value must be at least {min_val}")
                continue
            if max_val is not None and value > max_val:
                print(f"Value must be at most {max_val}")
                continue
            
            return value
        except ValueError:
            print("Please enter a valid number")
        except KeyboardInterrupt:
            print("\n\nCancelled by user")
            sys.exit(0)

def main():
    print_header()
    
    # Step 1: Choose model type
    model_options = [
        "Basic CNN (train from scratch)",
        "VGG16 Transfer Learning",
        "ResNet50 Transfer Learning"
    ]
    
    model_idx = get_user_choice("Choose model architecture:", model_options)
    model_types = ['basic', 'vgg16', 'resnet50']
    model_type = model_types[model_idx]
    
    print(f"\n✓ Selected: {model_options[model_idx]}")
    
    # Step 2: Choose number of samples
    print("\n" + "-"*70)
    print("Dataset Configuration")
    print("-"*70)
    
    sample_options = [
        "Small test (100 images) - Quick test",
        "Medium (1,000 images) - Recommended for testing",
        "Large (5,000 images) - Better results",
        "Full dataset (~20,000 images) - Best results, takes longer"
    ]
    
    sample_idx = get_user_choice("\nChoose dataset size:", sample_options)
    sample_counts = [100, 1000, 5000, None]
    load_samples = sample_counts[sample_idx]
    
    print(f"\n✓ Selected: {sample_options[sample_idx]}")
    
    # Step 3: Training parameters
    print("\n" + "-"*70)
    print("Training Parameters")
    print("-"*70)
    
    epochs = get_number_input("\nNumber of epochs", 50, min_val=1, max_val=500)
    batch_size = get_number_input("Batch size", 16, min_val=1, max_val=128)
    
    # Step 4: Confirm and create training script
    print("\n" + "="*70)
    print("Training Configuration Summary")
    print("="*70)
    print(f"  Model Type: {model_type.upper()}")
    print(f"  Dataset Size: {load_samples if load_samples else 'All (~20,000)'} images")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print("="*70)
    
    confirm = input("\nStart training with these settings? (y/n): ").strip().lower()
    
    if confirm != 'y':
        print("Training cancelled.")
        return
    
    # Create and run training script
    print("\n" + "="*70)
    print(" Starting Training...")
    print("="*70 + "\n")
    
    # Import and modify config
    import config
    config.EPOCHS = epochs
    config.BATCH_SIZE = batch_size
    
    # Run appropriate training script
    if model_type == 'basic':
        print("Running Basic CNN training...\n")
        import train
        # Modify the main function parameters
        from train import ModelTrainer
        import numpy as np
        import tensorflow as tf
        
        # Set random seeds
        np.random.seed(config.RANDOM_SEED)
        tf.random.set_seed(config.RANDOM_SEED)
        
        # Initialize trainer
        trainer = ModelTrainer(model_type='basic', load_samples=load_samples)
        
        # Load data
        (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = trainer.load_data()
        
        # Build model
        trainer.build_model()
        
        # Train model
        trainer.train(X_train, Y_train, X_val, Y_val, epochs=epochs)
        
        # Plot training history
        trainer.plot_training_history()
        
        # Evaluate on test set
        trainer.evaluate(X_test, Y_test)
        
        # Visualize predictions
        trainer.visualize_predictions(X_test, Y_test, num_samples=3)
        
        # Save final model
        trainer.save_final_model()
        
    else:  # Transfer learning
        print(f"Running {model_type.upper()} Transfer Learning training...\n")
        from train_transfer_learning import TransferLearningTrainer
        import numpy as np
        import tensorflow as tf
        
        # Set random seeds
        np.random.seed(config.RANDOM_SEED)
        tf.random.set_seed(config.RANDOM_SEED)
        
        # Initialize trainer
        trainer = TransferLearningTrainer(model_type=model_type, load_samples=load_samples)
        
        # Load data
        (X_train, Y_train), (X_val, Y_val), (X_test, Y_test) = trainer.load_data()
        
        # Build model
        trainer.build_model(freeze_base=True)
        
        # Phase 1: Train with frozen base
        trainer.train_phase1(X_train, Y_train, X_val, Y_val, epochs=epochs)
        
        # Phase 2: Fine-tune
        trainer.train_phase2(X_train, Y_train, X_val, Y_val, epochs=config.FINE_TUNE_EPOCHS)
        
        # Plot training history
        trainer.plot_training_history()
        
        # Evaluate on test set
        trainer.evaluate(X_test, Y_test)
        
        # Visualize predictions
        trainer.visualize_predictions(X_test, Y_test, num_samples=3)
        
        # Save final model
        trainer.save_final_model()
    
    print("\n" + "="*70)
    print(" Training Completed Successfully!")
    print("="*70)
    print("\nNext steps:")
    print("  - Check output/models/ for saved models")
    print("  - View training logs: tensorboard --logdir=output/logs")
    print("  - Run evaluate.py to test your model")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
