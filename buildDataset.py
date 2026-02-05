import os
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split

IMG_SIZE = 64
NUM_CLASSES = 10
TEST_SIZE = 0.2
DATASET_ROOT = Path("Raw Dataset")
NPY_DIR = Path("Refined Dataset")
NPY_DIR.mkdir(exist_ok=True)

def list_digit_folders(base: Path):
    digits = [d for d in base.iterdir() if d.is_dir() and d.name.isdigit()]
    digits = sorted(digits, key=lambda p: int(p.name))
    if len(digits) != NUM_CLASSES:
        print("Warning: found these digit folders:", [d.name for d in digits])
    return digits

def load_and_preprocess_image(img_path: Path, as_gray=True):
    with Image.open(img_path) as img:
        if as_gray:
            img = img.convert("L")
        else:
            img = img.convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)  
        arr = np.array(img, dtype=np.float32) 
        if as_gray:
            arr = np.expand_dims(arr, axis=-1)
        return arr

def build_dataset():
    print("Building dataset from raw images at:", DATASET_ROOT.resolve())
    digit_folders = list_digit_folders(DATASET_ROOT)
    X_list, y_list = [], []
    for class_id, folder in enumerate(digit_folders):
        for img_file in folder.iterdir():
            if img_file.is_file() and img_file.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                try:
                    arr = load_and_preprocess_image(img_file, as_gray=True)
                    X_list.append(arr)
                    y_list.append(class_id)
                except Exception as e:
                    print("Skipping", img_file, ":", e)
    X = np.stack(X_list, axis=0)
    Y_int = np.array(y_list, dtype=np.int32) 
    Y = to_categorical(Y_int, NUM_CLASSES)
    np.save(NPY_DIR / "X.npy", X)  
    np.save(NPY_DIR / "Y.npy", Y) 
    print("Saved X.npy, Y.npy shapes:", X.shape, Y.shape)
    return X, Y

def load_dataset():
    if (NPY_DIR / "X.npy").exists() and (NPY_DIR / "Y.npy").exists():
        X = np.load(NPY_DIR / "X.npy")
        Y = np.load(NPY_DIR / "Y.npy")
        print("Loaded cached dataset.")
    else:
        X, Y = build_dataset()
    return X, Y

def visualize_one_per_class(X, Y):
    fig, axes = plt.subplots(2,5, figsize=(10,5))
    axes = axes.ravel()
    for digit in range(NUM_CLASSES):
        idxs = np.where(np.argmax(Y, axis=1) == digit)[0]
        if len(idxs)==0:
            axes[digit].set_title(f"{digit} (none)")
            axes[digit].axis("off")
        else:
            img = X[idxs[0]].squeeze()
            axes[digit].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[digit].set_title(f"Label {digit}")
            axes[digit].axis("off")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    X, Y = load_dataset()
    print("Dataset shape:", X.shape, Y.shape)
    print("Pixel range -> Min:", X.min(), "Max:", X.max())
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=TEST_SIZE, random_state=42)
    print("Train/test shapes:", X_train.shape, Y_train.shape, X_test.shape, Y_test.shape)
    visualize_one_per_class(X_train, Y_train)
