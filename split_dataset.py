import os
import shutil
from sklearn.model_selection import train_test_split

RAW_DIR = "data/raw"
OUT_DIR = "data"
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42

os.makedirs(OUT_DIR, exist_ok=True)

for cls in os.listdir(RAW_DIR):
    class_path = os.path.join(RAW_DIR, cls)
    if not os.path.isdir(class_path):
        continue

    # Recursively collect images from all subfolders and include .bmp
    images = []
    for root, _, files in os.walk(class_path):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                images.append(os.path.join(root, f))

    if len(images) == 0:
        print(f"⚠️ Class {cls}: No images found, skipping.")
        continue

    train_and_val, test = train_test_split(images, test_size=TEST_RATIO, random_state=RANDOM_STATE)
    train, val = train_test_split(train_and_val, test_size=VAL_RATIO/(TRAIN_RATIO+VAL_RATIO), random_state=RANDOM_STATE)

    for split_name, split_list in [("train", train), ("val", val), ("test", test)]:
        dest_dir = os.path.join(OUT_DIR, split_name, cls)
        os.makedirs(dest_dir, exist_ok=True)
        for src in split_list:
            fname = os.path.basename(src)
            dst = os.path.join(dest_dir, fname)
            shutil.copy(src, dst)
    print(f"✅ Class {cls}: train={len(train)}, val={len(val)}, test={len(test)}")