# data_generator.py
import cv2
import numpy as np
import os
import random
from utils import preprocess_image, random_flip, random_translate, random_brightness, random_shadow

def read_image(path):
    # Use cv2 to keep BGR -> convert to RGB
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def generator(samples, batch_size=64, is_training=True, img_dir=''):
    """
    samples: list of tuples (center_path, steering)
    img_dir: prefix if CSV uses relative 'IMG/...' values
    """
    num_samples = len(samples)
    while True:
        random.shuffle(samples)
        for offset in range(0, num_samples, batch_size):
            batch_samples = samples[offset:offset+batch_size]
            images = []
            angles = []
            for center_path, steering in batch_samples:
                # handle possible leading/trailing spaces
                center_path = center_path.strip()
                # Ensure steering is a float
                steering = float(steering)
                if img_dir and not os.path.isabs(center_path):
                    img_path = os.path.join(img_dir, os.path.basename(center_path))
                else:
                    img_path = center_path
                image = read_image(img_path)

                if is_training:
                    # Randomly choose center / left / right augmentation is done in preprocessing script if needed
                    # Apply augmentation pipeline
                    if np.random.rand() < 0.6:
                        image, steering = random_translate(image, steering)
                    if np.random.rand() < 0.5:
                        image = random_brightness(image)
                    if np.random.rand() < 0.3:
                        image = random_shadow(image)
                    if np.random.rand() < 0.5:
                        image, steering = random_flip(image, steering)

                image = preprocess_image(image)
                images.append(image)
                angles.append(steering)

            X = np.array(images)
            y = np.array(angles, dtype=np.float32)
            # shuffle within batch
            perm = np.random.permutation(len(X))
            X = X[perm]
            y = y[perm]
            yield X, y
