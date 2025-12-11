# data_preprocessing.py
import pandas as pd
import numpy as np
import argparse
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os

def load_driving_log(csv_path):
    df = pd.read_csv(csv_path, header=None)
    # Many driving_logs have headerless files; map columns
    # If file has header row with names, this still works but indexes shift.
    # We'll assume column 0=center_img, 3=steering
    center = df[0].astype(str)
    steering = df[3].astype(float)
    records = list(zip(center.tolist(), steering.tolist()))
    return records

def plot_histogram(records, bins=31):
    angles = [r[1] for r in records]
    plt.figure(figsize=(8,4))
    plt.hist(angles, bins=bins)
    plt.title('Steering Angle Distribution')
    plt.xlabel('Steering')
    plt.ylabel('Count')
    plt.show()

def balance_data(records, nbins=31, samples_per_bin=400):
    angles = np.array([r[1] for r in records])
    hist, bins = np.histogram(angles, nbins)
    keep_indices = []
    for i in range(nbins):
        bin_indices = np.where((angles >= bins[i]) & (angles <= bins[i+1]))[0]
        if len(bin_indices) > samples_per_bin:
            bin_indices = np.random.choice(bin_indices, samples_per_bin, replace=False)
        keep_indices.extend(bin_indices.tolist())
    balanced = [records[i] for i in keep_indices]
    return balanced

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='path to driving_log.csv')
    parser.add_argument('--img_dir', default='', help='optional IMG directory prefix')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--balance', action='store_true')
    parser.add_argument('--out_split', default='splits.npz', help='save train/val splits')
    args = parser.parse_args()

    records = load_driving_log(args.csv)
    print(f"Loaded {len(records)} records")

    if args.plot:
        plot_histogram(records)

    if args.balance:
        records = balance_data(records)
        print(f"Balanced to {len(records)} samples")

    train, val = train_test_split(records, test_size=0.2, random_state=42)
    print(f"Train: {len(train)}, Val: {len(val)}")
    # Save splits
    # Save as numpy arrays of (path, steering)
    np.savez(args.out_split, train=train, val=val)
    print(f"Saved split to {args.out_split}")
