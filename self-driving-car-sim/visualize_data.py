"""
Data Visualization Script for Self-Driving Car Simulation
This script creates a histogram of steering angles to check data balance.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse


def plot_steering_histogram(csv_path: str, output_path: str = None, bins: int = 50):
    """
    Plot histogram of steering angles to visualize data distribution.
    
    Args:
        csv_path: Path to driving_log.csv
        output_path: Path to save the histogram (if None, displays only)
        bins: Number of bins for histogram
    """
    # Read CSV file
    df = pd.read_csv(csv_path)
    
    # Extract steering angles
    steering_angles = df['Steering'].values
    
    # Create histogram
    plt.figure(figsize=(12, 6))
    plt.hist(steering_angles, bins=bins, edgecolor='black', alpha=0.7)
    plt.xlabel('Steering Angle', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Steering Angle Distribution', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Add statistics
    mean_angle = np.mean(steering_angles)
    std_angle = np.std(steering_angles)
    plt.axvline(mean_angle, color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {mean_angle:.4f}')
    plt.axvline(mean_angle + std_angle, color='orange', linestyle='--', linewidth=1,
                label=f'Std: {std_angle:.4f}')
    plt.axvline(mean_angle - std_angle, color='orange', linestyle='--', linewidth=1)
    
    plt.legend()
    plt.tight_layout()
    
    # Save or display
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Histogram saved to: {output_path}")
    else:
        plt.show()
    
    # Print statistics
    print(f"\nSteering Angle Statistics:")
    print(f"  Total samples: {len(steering_angles)}")
    print(f"  Mean: {mean_angle:.4f}")
    print(f"  Std: {std_angle:.4f}")
    print(f"  Min: {np.min(steering_angles):.4f}")
    print(f"  Max: {np.max(steering_angles):.4f}")
    print(f"  Zero angles: {np.sum(steering_angles == 0)} ({100*np.sum(steering_angles == 0)/len(steering_angles):.2f}%)")
    
    # Check balance
    left_turns = np.sum(steering_angles < -0.1)
    right_turns = np.sum(steering_angles > 0.1)
    straight = np.sum(np.abs(steering_angles) <= 0.1)
    
    print(f"\nData Balance:")
    print(f"  Left turns (< -0.1): {left_turns} ({100*left_turns/len(steering_angles):.2f}%)")
    print(f"  Right turns (> 0.1): {right_turns} ({100*right_turns/len(steering_angles):.2f}%)")
    print(f"  Straight (|angle| <= 0.1): {straight} ({100*straight/len(steering_angles):.2f}%)")
    
    # Recommendation
    if abs(left_turns - right_turns) / max(left_turns, right_turns, 1) > 0.3:
        print("\n⚠️  Warning: Data appears unbalanced. Consider collecting more data or using augmentation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize steering angle distribution')
    parser.add_argument('--csv', type=str, required=True,
                        help='Path to driving_log.csv')
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save histogram (optional)')
    parser.add_argument('--bins', type=int, default=50,
                        help='Number of histogram bins')
    
    args = parser.parse_args()
    
    plot_steering_histogram(args.csv, args.output, args.bins)

