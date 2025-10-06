"""
CNN Models for 2D to 3D image reconstruction
Includes both custom CNN and transfer learning approaches
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import VGG16, ResNet50
from config import *


class BasicCNN:
    """Custom CNN architecture for 2D to 3D reconstruction"""
    
    @staticmethod
    def build(input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)):
        """
        Build a custom CNN encoder-decoder architecture
        Encoder: Extracts features from 2D image
        Decoder: Reconstructs 3D volume
        """
        inputs = layers.Input(shape=input_shape)
        
        # Encoder path
        # Block 1
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.BatchNormalization()(x)
        
        # Block 2
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.BatchNormalization()(x)
        
        # Block 3
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.BatchNormalization()(x)
        
        # Block 4
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.BatchNormalization()(x)
        
        # Bottleneck
        x = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(x)
        x = layers.Dropout(0.5)(x)
        
        # Decoder path - Upsampling to reconstruct 3D volume
        # Block 5
        x = layers.Conv2DTranspose(256, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        # Block 6
        x = layers.Conv2DTranspose(128, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        # Block 7
        x = layers.Conv2DTranspose(64, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        # Block 8
        x = layers.Conv2DTranspose(32, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        # Output layer - Generate depth slices
        # Output shape: (IMG_HEIGHT, IMG_WIDTH, DEPTH_SLICES)
        outputs = layers.Conv2D(DEPTH_SLICES, (3, 3), activation='sigmoid', padding='same')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs, name='BasicCNN_2D_to_3D')
        
        return model


class TransferLearningCNN:
    """Transfer learning approach using pre-trained models"""
    
    @staticmethod
    def build_vgg16(input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), freeze_base=FREEZE_LAYERS):
        """
        Build model using VGG16 as encoder
        """
        # For grayscale images, we need to convert to 3 channels
        inputs = layers.Input(shape=input_shape)
        
        # Convert grayscale to RGB by repeating channels
        if input_shape[-1] == 1:
            x = layers.Conv2D(3, (1, 1), padding='same')(inputs)
        else:
            x = inputs
        
        # Load pre-trained VGG16 (without top classification layers)
        base_model = VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
        )
        
        if freeze_base:
            base_model.trainable = False
        
        # Encoder
        x = base_model(x)
        
        # Decoder path
        x = layers.Conv2DTranspose(512, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Conv2DTranspose(256, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.Conv2DTranspose(128, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.Conv2DTranspose(64, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.Conv2DTranspose(32, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        # Output layer
        outputs = layers.Conv2D(DEPTH_SLICES, (3, 3), activation='sigmoid', padding='same')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs, name='VGG16_2D_to_3D')
        
        return model
    
    @staticmethod
    def build_resnet50(input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS), freeze_base=FREEZE_LAYERS):
        """
        Build model using ResNet50 as encoder
        """
        inputs = layers.Input(shape=input_shape)
        
        # Convert grayscale to RGB
        if input_shape[-1] == 1:
            x = layers.Conv2D(3, (1, 1), padding='same')(inputs)
        else:
            x = inputs
        
        # Load pre-trained ResNet50
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)
        )
        
        if freeze_base:
            base_model.trainable = False
        
        # Encoder
        x = base_model(x)
        
        # Decoder path
        x = layers.Conv2DTranspose(512, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Conv2DTranspose(256, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.Conv2DTranspose(128, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.Conv2DTranspose(64, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        x = layers.Conv2DTranspose(32, (3, 3), strides=(2, 2), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        
        # Output layer
        outputs = layers.Conv2D(DEPTH_SLICES, (3, 3), activation='sigmoid', padding='same')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs, name='ResNet50_2D_to_3D')
        
        return model
    
    @staticmethod
    def unfreeze_model(model, unfreeze_from_layer=100):
        """Unfreeze layers for fine-tuning"""
        for layer in model.layers[-unfreeze_from_layer:]:
            if not isinstance(layer, layers.BatchNormalization):
                layer.trainable = True
        return model


def get_model(model_type='basic'):
    """
    Factory function to get the desired model
    
    Args:
        model_type: 'basic', 'vgg16', or 'resnet50'
    
    Returns:
        Compiled Keras model
    """
    if model_type == 'basic':
        model = BasicCNN.build()
    elif model_type == 'vgg16':
        model = TransferLearningCNN.build_vgg16()
    elif model_type == 'resnet50':
        model = TransferLearningCNN.build_resnet50()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='mse',  # Mean Squared Error for reconstruction
        metrics=['mae', 'mse']  # Mean Absolute Error and MSE
    )
    
    return model


if __name__ == "__main__":
    # Test model creation
    print("Building Basic CNN...")
    basic_model = get_model('basic')
    basic_model.summary()
    
    print("\n" + "="*50 + "\n")
    
    print("Building VGG16 Transfer Learning Model...")
    vgg_model = get_model('vgg16')
    vgg_model.summary()
