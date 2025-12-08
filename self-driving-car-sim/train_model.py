"""
Training Script for Self-Driving Car Neural Network
This script implements a CNN model based on the architecture specified:
- Convolutional layers
- Fully connected layers: 1164, 100, 50, 10, 1 (steering angle output)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import argparse
import os


def create_model(input_shape=(66, 200, 3)):
    """
    Create CNN model for steering angle prediction.
    
    Architecture:
    - Convolutional layers (similar to Nvidia model)
    - Fully connected layers: 1164, 100, 50, 10, 1
    
    Args:
        input_shape: Shape of input images (height, width, channels)
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        # Normalization layer
        layers.Lambda(lambda x: x / 255.0 - 0.5, input_shape=input_shape),
        
        # Convolutional layers
        layers.Conv2D(24, (5, 5), strides=(2, 2), activation='relu'),
        layers.Dropout(0.2),
        
        layers.Conv2D(36, (5, 5), strides=(2, 2), activation='relu'),
        layers.Dropout(0.2),
        
        layers.Conv2D(48, (5, 5), strides=(2, 2), activation='relu'),
        layers.Dropout(0.2),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Dropout(0.2),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Dropout(0.2),
        
        # Flatten
        layers.Flatten(),
        
        # Fully connected layers: 1164, 100, 50, 10, 1
        layers.Dense(1164, activation='relu'),
        layers.Dropout(0.5),
        
        layers.Dense(100, activation='relu'),
        layers.Dropout(0.5),
        
        layers.Dense(50, activation='relu'),
        layers.Dropout(0.5),
        
        layers.Dense(10, activation='relu'),
        
        # Output layer (steering angle)
        layers.Dense(1)
    ])
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='mse',
        metrics=['mae']
    )
    
    return model


def load_data(csv_path, img_dir, batch_size=32, validation_split=0.2):
    """
    Load and prepare data for training.
    
    Args:
        csv_path: Path to driving_log.csv
        img_dir: Directory containing images
        batch_size: Batch size for training
        validation_split: Fraction of data to use for validation
    
    Returns:
        Training and validation datasets
    """
    # Read CSV
    df = pd.read_csv(csv_path)
    
    # Filter out invalid entries
    df = df[df['Center'].notna()]
    df = df[df['Steering'].notna()]
    
    # Split into train and validation
    train_df, val_df = train_test_split(df, test_size=validation_split, random_state=42)
    
    print(f"Training samples: {len(train_df)}")
    print(f"Validation samples: {len(val_df)}")
    
    def data_generator(dataframe, batch_size, shuffle=True):
        """Generator for loading data in batches."""
        num_samples = len(dataframe)
        indices = np.arange(num_samples)
        
        if shuffle:
            np.random.shuffle(indices)
        
        while True:
            for offset in range(0, num_samples, batch_size):
                batch_indices = indices[offset:offset + batch_size]
                batch_df = dataframe.iloc[batch_indices]
                
                images = []
                angles = []
                
                for _, row in batch_df.iterrows():
                    img_path = Path(row['Center'])
                    
                    # Handle both .npy (preprocessed) and regular image files
                    if img_path.suffix == '.npy':
                        image = np.load(str(img_path))
                    else:
                        import cv2
                        image = cv2.imread(str(img_path))
                        if image is None:
                            continue
                        # Preprocess if not already preprocessed
                        from data_preprocessing import preprocess_image
                        image = preprocess_image(image)
                    
                    images.append(image)
                    angles.append(float(row['Steering']))
                
                if len(images) > 0:
                    yield np.array(images), np.array(angles)
    
    train_gen = data_generator(train_df, batch_size, shuffle=True)
    val_gen = data_generator(val_df, batch_size, shuffle=False)
    
    return train_gen, val_gen, len(train_df), len(val_df)


def train_model(data_dir, model_save_path='model.h5', epochs=10, batch_size=32):
    """
    Train the neural network model.
    
    Args:
        data_dir: Directory containing preprocessed data
        model_save_path: Path to save the trained model
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    data_path = Path(data_dir)
    csv_path = data_path / 'driving_log.csv'
    
    if not csv_path.exists():
        raise FileNotFoundError(f"driving_log.csv not found in {data_dir}")
    
    # Create model
    print("Creating model...")
    model = create_model()
    model.summary()
    
    # Load data
    print("\nLoading data...")
    train_gen, val_gen, train_size, val_size = load_data(
        csv_path, data_path / 'IMG', batch_size=batch_size
    )
    
    # Calculate steps per epoch
    steps_per_epoch = train_size // batch_size
    validation_steps = val_size // batch_size
    
    # Callbacks
    callbacks_list = [
        callbacks.ModelCheckpoint(
            model_save_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            verbose=1,
            restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Train model
    print("\nTraining model...")
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        validation_data=val_gen,
        validation_steps=validation_steps,
        callbacks=callbacks_list,
        verbose=1
    )
    
    # Save final model
    model.save(model_save_path)
    print(f"\nModel saved to: {model_save_path}")
    
    # Plot training history
    plot_training_history(history, 'training_history.png')
    
    return model, history


def plot_training_history(history, output_path='training_history.png'):
    """
    Plot training and validation loss/MAE curves.
    
    Args:
        history: Training history from model.fit()
        output_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    axes[0].plot(history.history['loss'], label='Training Loss')
    axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss (MSE)')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot MAE
    axes[1].plot(history.history['mae'], label='Training MAE')
    axes[1].plot(history.history['val_mae'], label='Validation MAE')
    axes[1].set_title('Model MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Mean Absolute Error')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to: {output_path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train self-driving car model')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing preprocessed data')
    parser.add_argument('--model_path', type=str, default='model.h5',
                        help='Path to save trained model')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    
    args = parser.parse_args()
    
    # Set GPU memory growth to avoid allocation issues
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)
    
    train_model(args.data_dir, args.model_path, args.epochs, args.batch_size)

