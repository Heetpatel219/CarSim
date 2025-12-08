"""
Data Preprocessing Script for Self-Driving Car Simulation
This script handles:
- Cropping the road area from images
- Converting images to YUV color space
- Resizing images to 200x66 pixels (Nvidia model format)
- Normalization
- Optional Gaussian Blur
"""

import cv2
import numpy as np
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import os


def crop_road_area(image):
    """
    Crop the road area from the full image.
    Removes the top portion (sky) and bottom portion (car hood).
    
    Args:
        image: Input image (BGR format from OpenCV)
    
    Returns:
        Cropped image
    """
    height, width = image.shape[:2]
    # Crop: remove top 60 pixels (sky) and bottom 25 pixels (car hood)
    # Adjust these values based on your image dimensions
    top_crop = 60
    bottom_crop = 25
    cropped = image[top_crop:height-bottom_crop, :]
    return cropped


def preprocess_image(image, apply_blur=False):
    """
    Preprocess a single image:
    1. Crop road area
    2. Convert to YUV color space
    3. Resize to 200x66 pixels
    4. Normalize to [0, 1]
    5. Optionally apply Gaussian Blur
    
    Args:
        image: Input image (BGR format)
        apply_blur: Whether to apply Gaussian blur
    
    Returns:
        Preprocessed image (YUV, 200x66, normalized)
    """
    # Step 1: Crop road area
    cropped = crop_road_area(image)
    
    # Step 2: Convert to YUV color space
    yuv = cv2.cvtColor(cropped, cv2.COLOR_BGR2YUV)
    
    # Step 3: Resize to 200x66 (Nvidia model format)
    resized = cv2.resize(yuv, (200, 66), interpolation=cv2.INTER_AREA)
    
    # Step 4: Optional Gaussian Blur
    if apply_blur:
        resized = cv2.GaussianBlur(resized, (3, 3), 0)
    
    # Step 5: Normalize to [0, 1]
    normalized = resized.astype(np.float32) / 255.0
    
    return normalized


def preprocess_dataset(data_dir, output_dir=None, apply_blur=False):
    """
    Preprocess all images in the dataset.
    
    Args:
        data_dir: Directory containing driving_log.csv and IMG folder
        output_dir: Directory to save preprocessed images (if None, saves in data_dir/preprocessed)
        apply_blur: Whether to apply Gaussian blur
    
    Returns:
        Path to preprocessed data directory
    """
    data_path = Path(data_dir)
    csv_path = data_path / 'driving_log.csv'
    img_dir = data_path / 'IMG'
    
    if not csv_path.exists():
        raise FileNotFoundError(f"driving_log.csv not found in {data_dir}")
    if not img_dir.exists():
        raise FileNotFoundError(f"IMG folder not found in {data_dir}")
    
    # Set output directory
    if output_dir is None:
        output_dir = data_path / 'preprocessed'
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(exist_ok=True)
    output_img_dir = output_dir / 'IMG'
    output_img_dir.mkdir(exist_ok=True)
    
    # Read CSV file
    df = pd.read_csv(csv_path)
    
    # Process each image
    processed_paths = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Preprocessing images"):
        # Get center image path
        center_img_path = row['Center'].strip()
        # Handle both absolute and relative paths
        if os.path.isabs(center_img_path):
            img_path = Path(center_img_path)
        else:
            img_path = img_dir / Path(center_img_path).name
        
        if not img_path.exists():
            print(f"Warning: Image not found: {img_path}")
            continue
        
        # Load and preprocess image
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Warning: Could not load image: {img_path}")
            continue
        
        preprocessed = preprocess_image(image, apply_blur=apply_blur)
        
        # Save preprocessed image
        output_filename = f"preprocessed_{idx:06d}.npy"
        output_path = output_img_dir / output_filename
        np.save(output_path, preprocessed)
        
        # Update path in dataframe
        processed_paths.append(str(output_path))
    
    # Update CSV with preprocessed paths
    df['Center'] = processed_paths
    output_csv = output_dir / 'driving_log.csv'
    df.to_csv(output_csv, index=False)
    
    print(f"\nPreprocessing complete!")
    print(f"Processed {len(processed_paths)} images")
    print(f"Output saved to: {output_dir}")
    
    return output_dir


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess driving data')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing driving_log.csv and IMG folder')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for preprocessed data (default: data_dir/preprocessed)')
    parser.add_argument('--blur', action='store_true',
                        help='Apply Gaussian blur during preprocessing')
    
    args = parser.parse_args()
    
    preprocess_dataset(args.data_dir, args.output_dir, apply_blur=args.blur)

