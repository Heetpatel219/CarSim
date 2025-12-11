# train.py
import argparse
import numpy as np
from model import nvidia_model
from data_generator import generator
import tensorflow as tf
import os
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

def load_splits(split_file):
    data = np.load(split_file, allow_pickle=True)
    train = data['train'].tolist()
    val = data['val'].tolist()
    return train, val

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', help='driving_log.csv path (optional if using splits.npz)', default=None)
    parser.add_argument('--splits', help='splits npz file produced by data_preprocessing.py', default='splits.npz')
    parser.add_argument('--img_dir', default='IMG', help='directory where images are stored')
    parser.add_argument('--epochs', default=10, type=int)
    parser.add_argument('--batch', default=64, type=int)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--model_out', default='model.h5')
    args = parser.parse_args()

    if args.csv and not os.path.exists(args.splits):
        # create splits automatically from csv
        import data_preprocessing as dp
        records = dp.load_driving_log(args.csv)
        from sklearn.model_selection import train_test_split
        train, val = train_test_split(records, test_size=0.2, random_state=42)
    else:
        train, val = load_splits(args.splits)

    print(f"Train samples: {len(train)}  Val samples: {len(val)}")

    train_gen = generator(train, batch_size=args.batch, is_training=True, img_dir=args.img_dir)
    val_gen = generator(val, batch_size=args.batch, is_training=False, img_dir=args.img_dir)

    steps_per_epoch = max(1, len(train)//args.batch)
    validation_steps = max(1, len(val)//args.batch)

    model = nvidia_model(lr=args.lr)
    model.summary()

    checkpoint = ModelCheckpoint(args.model_out, monitor='val_loss', verbose=1, save_best_only=True)
    early = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)

    history = model.fit(train_gen,
                        steps_per_epoch=steps_per_epoch,
                        epochs=args.epochs,
                        validation_data=val_gen,
                        validation_steps=validation_steps,
                        callbacks=[checkpoint, early, reduce_lr],
                        verbose=1)
    # Final save
    model.save(args.model_out)
    print(f"Saved model to {args.model_out}")
