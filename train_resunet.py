import os
import argparse
import tensorflow as tf
from dataset import load_data  # তোমার আগের dataset.py থেকে লোড হবে
from model_resunet import build_resunet  # নতুন ResUNet মডেল ইমপোর্ট করা হলো

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_dir", type=str, required=True, help="Path to images folder")
    parser.add_argument("--mask_dir", type=str, required=True, help="Path to masks folder")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    args = parser.parse_args()

    print("Loading Data...")
    # dataset.py থেকে ডেটা লোড হচ্ছে
    X, y = load_data(args.img_dir, args.mask_dir)
    print(f"Data Loaded! Images: {X.shape}, Masks: {y.shape}")

    print("Building ResUNet Model...")
    model = build_resunet(input_shape=(256, 256, 3))
    
    # মডেল কম্পাইল করা হচ্ছে
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    print("Starting Training...")
    # মডেল ট্রেইনিং (তুমি চাইলে batch_size বা validation_split চেঞ্জ করতে পারো)
    model.fit(X, y, epochs=args.epochs, batch_size=16, validation_split=0.1)

    # ট্রেইনিং শেষে মডেল সেভ
    model.save("resunet_polyx.h5")
    print("Training Complete! Model saved as resunet_polyx.h5")

if __name__ == "__main__":
    train()
