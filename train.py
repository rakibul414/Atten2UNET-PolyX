import argparse
import tensorflow as tf
from dataset import load_data
from model import build_unet
from model_resunet import build_resunet
def train():
    # 1. Argument Parser: Kaggle theke path pathanor jonno
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_dir", type=str, required=True, help="Path to images")
    parser.add_argument("--mask_dir", type=str, required=True, help="Path to masks")
    parser.add_argument("--model_name", type=str, default="unet", help="Select model: unet or resunet")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    args = parser.parse_args()

    # 2. Data Loading
    print("Loading Data...")
    X, y = load_data(args.img_dir, args.mask_dir)
    print(f"Data Loaded! Images: {X.shape}, Masks: {y.shape}")

    # 3. Model Building
    print("Building Model...")
    model = build_unet(input_shape=(256, 256, 3))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # 4. Training
    print("Starting Training...")
    model.fit(X, y, epochs=args.epochs, batch_size=16, validation_split=0.2)
    
    # 5. Saving
    model.save('baseline_unet_polyx.h5')
    print("Training Complete! Model saved as baseline_unet_polyx.h5")

if __name__ == "__main__":
    train()
