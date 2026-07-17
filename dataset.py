import os
import cv2
import numpy as np

def load_data(img_dir, mask_dir, img_size=256):
    """
    Kaggle theke data load, resize ebong normalize korar function.
    """
    images = []
    masks = []
    
    file_names = sorted(os.listdir(img_dir))
    print(f"Loading and preprocessing {len(file_names)} images...")
    
    for fn in file_names:
        # 1. Image Load, Resize & Normalize
        img_path = os.path.join(img_dir, fn)
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None: 
            continue
        
        img = cv2.resize(img, (img_size, img_size))
        img = img / 255.0  # Pixel value 0-1 er moddhe niye asha (Normalization)
        
        # 2. Mask Load, Resize & Normalize
        # Amra merge korar shomoy nam same rekhechi, tai direct fn use kora jacche
        mask_path = os.path.join(mask_dir, fn) 
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None: 
            continue
            
        mask = cv2.resize(mask, (img_size, img_size))
        mask = mask / 255.0 # Mask keo normalize kora holo
        mask = np.expand_dims(mask, axis=-1)
        
        images.append(img)
        masks.append(mask)
        
    return np.array(images, dtype=np.float32), np.array(masks, dtype=np.float32)

if __name__ == "__main__":
    print("Dataset loader is ready to use!")
