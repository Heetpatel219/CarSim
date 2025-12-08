"""
Data Augmentation Script for Self-Driving Car Simulation
This script implements:
- Flipping (with steering angle reversal)
- Brightness adjustment
- Zooming
- Panning (translation)
- Rotation
All transformations are applied randomly to a portion of the data.
"""

import cv2
import numpy as np
import random
from typing import Tuple, Optional


def flip_image(image: np.ndarray, steering_angle: float) -> Tuple[np.ndarray, float]:
    """
    Flip image horizontally and reverse steering angle.
    
    Args:
        image: Input image
        steering_angle: Current steering angle
    
    Returns:
        Flipped image and reversed steering angle
    """
    flipped_image = cv2.flip(image, 1)
    flipped_angle = -steering_angle
    return flipped_image, flipped_angle


def adjust_brightness(image: np.ndarray, factor: Optional[float] = None) -> np.ndarray:
    """
    Randomly adjust image brightness.
    
    Args:
        image: Input image (YUV format, normalized [0, 1])
        factor: Brightness factor (if None, random between 0.3 and 1.0)
    
    Returns:
        Brightness-adjusted image
    """
    if factor is None:
        factor = random.uniform(0.3, 1.0)
    
    # Convert to HSV for brightness adjustment (or work directly with Y channel in YUV)
    # Since we're in YUV, adjust Y channel
    adjusted = image.copy()
    adjusted[:, :, 0] = np.clip(adjusted[:, :, 0] * factor, 0, 1)
    
    return adjusted


def zoom_image(image: np.ndarray, zoom_factor: Optional[float] = None) -> np.ndarray:
    """
    Zoom into the image (crop and resize).
    
    Args:
        image: Input image
        zoom_factor: Zoom factor (if None, random between 1.0 and 1.5)
    
    Returns:
        Zoomed image
    """
    if zoom_factor is None:
        zoom_factor = random.uniform(1.0, 1.5)
    
    height, width = image.shape[:2]
    
    # Calculate crop region
    new_height = int(height / zoom_factor)
    new_width = int(width / zoom_factor)
    
    # Random crop position
    y_start = random.randint(0, height - new_height)
    x_start = random.randint(0, width - new_width)
    
    # Crop and resize back to original size
    cropped = image[y_start:y_start+new_height, x_start:x_start+new_width]
    zoomed = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
    
    return zoomed


def pan_image(image: np.ndarray, x_shift: Optional[int] = None, 
              y_shift: Optional[int] = None) -> Tuple[np.ndarray, float]:
    """
    Pan (translate) the image horizontally and adjust steering angle.
    
    Args:
        image: Input image
        x_shift: Horizontal shift in pixels (if None, random between -50 and 50)
        y_shift: Vertical shift in pixels (if None, random between -10 and 10)
    
    Returns:
        Panned image and adjusted steering angle
    """
    if x_shift is None:
        x_shift = random.randint(-50, 50)
    if y_shift is None:
        y_shift = random.randint(-10, 10)
    
    height, width = image.shape[:2]
    
    # Create translation matrix
    M = np.float32([[1, 0, x_shift], [0, 1, y_shift]])
    panned = cv2.warpAffine(image, M, (width, height), 
                            borderMode=cv2.BORDER_REPLICATE)
    
    # Adjust steering angle based on horizontal shift
    # Each pixel shift corresponds to a small steering adjustment
    steering_adjustment = x_shift * 0.002  # Adjust this factor as needed
    
    return panned, steering_adjustment


def rotate_image(image: np.ndarray, angle: Optional[float] = None) -> np.ndarray:
    """
    Rotate the image slightly.
    
    Args:
        image: Input image
        angle: Rotation angle in degrees (if None, random between -5 and 5)
    
    Returns:
        Rotated image
    """
    if angle is None:
        angle = random.uniform(-5, 5)
    
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    
    # Get rotation matrix
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Apply rotation
    rotated = cv2.warpAffine(image, M, (width, height), 
                            borderMode=cv2.BORDER_REPLICATE)
    
    return rotated


def augment_image(image: np.ndarray, steering_angle: float, 
                  prob_flip: float = 0.5,
                  prob_brightness: float = 0.5,
                  prob_zoom: float = 0.3,
                  prob_pan: float = 0.3,
                  prob_rotate: float = 0.3) -> Tuple[np.ndarray, float]:
    """
    Apply random augmentations to an image.
    
    Args:
        image: Input image (preprocessed, normalized [0, 1])
        steering_angle: Current steering angle
        prob_flip: Probability of applying flip
        prob_brightness: Probability of adjusting brightness
        prob_zoom: Probability of applying zoom
        prob_pan: Probability of applying pan
        prob_rotate: Probability of applying rotation
    
    Returns:
        Augmented image and adjusted steering angle
    """
    # Ensure image is in [0, 1] range for augmentation
    if image.max() > 1.0:
        image = image.astype(np.float32) / 255.0
    
    augmented = image.copy()
    angle = steering_angle
    
    # Apply flip
    if random.random() < prob_flip:
        augmented, angle = flip_image(augmented, angle)
    
    # Apply brightness adjustment
    if random.random() < prob_brightness:
        augmented = adjust_brightness(augmented)
    
    # Apply zoom
    if random.random() < prob_zoom:
        augmented = zoom_image(augmented)
    
    # Apply pan
    if random.random() < prob_pan:
        augmented, pan_adjustment = pan_image(augmented)
        angle += pan_adjustment
        # Clamp steering angle to valid range [-1, 1]
        angle = np.clip(angle, -1.0, 1.0)
    
    # Apply rotation
    if random.random() < prob_rotate:
        augmented = rotate_image(augmented)
    
    # Ensure output is still in [0, 1] range
    augmented = np.clip(augmented, 0.0, 1.0)
    
    return augmented, angle


def create_augmented_dataset(data_dir: str, output_dir: str = None, 
                            augmentation_factor: float = 1.0):
    """
    Create an augmented dataset by applying random augmentations.
    
    Args:
        data_dir: Directory containing preprocessed data
        output_dir: Output directory for augmented data
        augmentation_factor: How many times to augment each image (1.0 = same size, 2.0 = double)
    """
    import pandas as pd
    from pathlib import Path
    from tqdm import tqdm
    
    data_path = Path(data_dir)
    csv_path = data_path / 'driving_log.csv'
    img_dir = data_path / 'IMG'
    
    if not csv_path.exists():
        raise FileNotFoundError(f"driving_log.csv not found in {data_dir}")
    
    if output_dir is None:
        output_dir = data_path.parent / 'augmented'
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(exist_ok=True)
    output_img_dir = output_dir / 'IMG'
    output_img_dir.mkdir(exist_ok=True)
    
    # Read CSV
    df = pd.read_csv(csv_path)
    
    augmented_data = []
    num_augmentations = int(len(df) * augmentation_factor)
    
    for idx in tqdm(range(num_augmentations), desc="Augmenting data"):
        # Randomly select an image
        original_idx = random.randint(0, len(df) - 1)
        row = df.iloc[original_idx]
        
        # Load image
        img_path = Path(row['Center'])
        if not img_path.exists():
            continue
        
        image = np.load(str(img_path))
        steering_angle = float(row['Steering'])
        
        # Apply augmentation
        augmented_img, augmented_angle = augment_image(image, steering_angle)
        
        # Save augmented image
        output_filename = f"augmented_{idx:06d}.npy"
        output_path = output_img_dir / output_filename
        np.save(output_path, augmented_img)
        
        # Store augmented data
        augmented_data.append({
            'Center': str(output_path),
            'Steering': augmented_angle,
            'Throttle': row.get('Throttle', 0),
            'Brake': row.get('Brake', 0),
            'Speed': row.get('Speed', 0)
        })
    
    # Save augmented CSV
    augmented_df = pd.DataFrame(augmented_data)
    output_csv = output_dir / 'driving_log.csv'
    augmented_df.to_csv(output_csv, index=False)
    
    print(f"\nAugmentation complete!")
    print(f"Created {len(augmented_data)} augmented images")
    print(f"Output saved to: {output_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Augment driving data')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing preprocessed data')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for augmented data')
    parser.add_argument('--factor', type=float, default=1.0,
                        help='Augmentation factor (1.0 = same size, 2.0 = double)')
    
    args = parser.parse_args()
    
    create_augmented_dataset(args.data_dir, args.output_dir, args.factor)

