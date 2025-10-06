# 2D to 3D Image Reconstruction for Chest X-Rays

This project implements deep learning models to reconstruct 3D volumetric representations from 2D chest X-ray images using both custom CNN architectures and transfer learning approaches.

## Project Structure

```
d:\Downloads\archive\
├── config.py                      # Configuration and hyperparameters
├── data_loader.py                 # Data loading and preprocessing
├── models.py                      # CNN model architectures
├── train.py                       # Basic CNN training script
├── train_transfer_learning.py    # Transfer learning training script
├── evaluate.py                    # Model evaluation and inference
├── requirements.txt               # Python dependencies
├── subset/
│   ├── resized/                   # Input 2D images (20,000 chest X-rays)
│   └── labels_clean.csv           # Image labels
└── output/
    ├── models/                    # Saved trained models
    ├── logs/                      # TensorBoard logs
    └── results/                   # Visualization results
```

## Features

### 1. **Basic CNN Model**
- Custom encoder-decoder architecture
- Trained from scratch on your dataset
- Suitable for learning domain-specific features

### 2. **Transfer Learning Models**
- **VGG16**: Pre-trained on ImageNet, fine-tuned for 3D reconstruction
- **ResNet50**: Deep residual network with skip connections
- Two-phase training:
  - Phase 1: Train with frozen pretrained layers
  - Phase 2: Fine-tune with unfrozen layers

### 3. **Data Processing**
- Automatic image loading and preprocessing
- Data augmentation (rotation, shift, zoom, flip)
- Train/validation/test split (70/20/10)
- Synthetic 3D volume generation from 2D images

### 4. **Training Features**
- Model checkpointing (saves best model)
- Early stopping
- Learning rate scheduling
- TensorBoard logging
- Training history visualization

### 5. **Evaluation & Visualization**
- Batch evaluation with metrics (MSE, MAE)
- 3D volume slice visualization
- Side-by-side comparison of predictions vs ground truth
- 3D surface rendering

## Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

2. **Verify GPU support (optional but recommended):**
```python
import tensorflow as tf
print("GPU Available:", tf.config.list_physical_devices('GPU'))
```

## Usage

### Training Basic CNN Model

```bash
python train.py
```

**Configuration options in `train.py`:**
```python
MODEL_TYPE = 'basic'      # Model architecture
LOAD_SAMPLES = 1000       # Number of images to load (None for all)
```

### Training Transfer Learning Model

```bash
python train_transfer_learning.py
```

**Configuration options in `train_transfer_learning.py`:**
```python
MODEL_TYPE = 'vgg16'      # Options: 'vgg16' or 'resnet50'
LOAD_SAMPLES = 1000       # Number of images to load (None for all)
```

### Evaluating Trained Models

```bash
python evaluate.py
```

**Update the model path in `evaluate.py`:**
```python
MODEL_PATH = os.path.join(MODELS_DIR, "basic_20250105_120000", "best_model.h5")
```

## Configuration

Edit `config.py` to customize training parameters:

```python
# Image dimensions
IMG_HEIGHT = 128
IMG_WIDTH = 128
IMG_CHANNELS = 1          # Grayscale
DEPTH_SLICES = 32         # Number of 3D depth slices

# Training parameters
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# Transfer learning
FREEZE_LAYERS = True
FINE_TUNE_EPOCHS = 20
```

## Model Architectures

### Basic CNN
- **Encoder**: 4 convolutional blocks with max pooling
- **Bottleneck**: 512 filters with dropout
- **Decoder**: 4 transposed convolutional blocks
- **Output**: 32 depth slices (128x128x32)

### Transfer Learning (VGG16/ResNet50)
- **Encoder**: Pre-trained ImageNet weights
- **Decoder**: Custom upsampling layers
- **Output**: 32 depth slices (128x128x32)

## Training Workflow

### Basic CNN Approach:
1. Load and preprocess 2D chest X-ray images
2. Generate synthetic 3D volumes as targets
3. Train encoder-decoder CNN from scratch
4. Evaluate on test set
5. Visualize predictions

### Transfer Learning Approach:
1. Load and preprocess data
2. **Phase 1**: Train with frozen pretrained encoder (faster convergence)
3. **Phase 2**: Fine-tune with unfrozen layers (better accuracy)
4. Evaluate on test set
5. Visualize predictions

## Results

After training, you'll find:

- **Trained models**: `output/models/[model_type]_[timestamp]/`
  - `best_model.h5` - Best model based on validation loss
  - `final_model.h5` - Final model after all epochs

- **Training logs**: `output/logs/[model_type]_[timestamp]/`
  - View with TensorBoard: `tensorboard --logdir=output/logs`

- **Visualizations**: `output/results/`
  - Training history plots
  - Prediction comparisons
  - 3D volume slices

## Metrics

The models are evaluated using:
- **MSE (Mean Squared Error)**: Measures reconstruction accuracy
- **MAE (Mean Absolute Error)**: Average pixel-wise difference

## Tips for Better Results

1. **Use more data**: Load all 20,000 images instead of 1,000
   ```python
   LOAD_SAMPLES = None
   ```

2. **Increase image resolution**: Edit `config.py`
   ```python
   IMG_HEIGHT = 256
   IMG_WIDTH = 256
   ```

3. **Train longer**: Increase epochs
   ```python
   EPOCHS = 100
   FINE_TUNE_EPOCHS = 50
   ```

4. **Use GPU**: Significantly faster training
   - Ensure TensorFlow GPU is installed
   - Check GPU availability before training

5. **Experiment with architectures**:
   - Try different pretrained models (VGG16 vs ResNet50)
   - Adjust depth slices (16, 32, 64)
   - Modify learning rates

## Monitoring Training

### Using TensorBoard:
```bash
tensorboard --logdir=output/logs
```
Then open: http://localhost:6006

### Training Progress:
- Monitor loss curves (should decrease)
- Check validation loss (should not diverge from training loss)
- Early stopping will halt training if no improvement

## Troubleshooting

### Out of Memory Error:
- Reduce `BATCH_SIZE` in `config.py`
- Reduce `IMG_HEIGHT` and `IMG_WIDTH`
- Load fewer samples initially

### Slow Training:
- Use GPU if available
- Reduce image resolution
- Use fewer depth slices
- Load fewer samples for testing

### Poor Results:
- Train for more epochs
- Use transfer learning instead of basic CNN
- Increase dataset size
- Adjust learning rate
- Check data preprocessing

## Next Steps

1. **Real 3D Data**: Replace synthetic 3D volumes with actual CT scans if available
2. **Advanced Architectures**: Implement U-Net, 3D CNNs, or GANs
3. **Multi-view Reconstruction**: Use multiple X-ray views (PA, lateral)
4. **Clinical Validation**: Evaluate with medical professionals
5. **Deployment**: Create inference API for production use

## References

- VGG16: Simonyan & Zisserman, 2014
- ResNet50: He et al., 2015
- Transfer Learning: Pan & Yang, 2010

## License

This project is for educational and research purposes.

## Contact

For questions or issues, please refer to the code documentation or create an issue in the repository.
