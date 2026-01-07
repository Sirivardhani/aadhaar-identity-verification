import os
import shutil
import random

random.seed(42)

BASE = "dataset_preprocessed"
OUT = "train_data"

classes = {
    "real": "aadhaar_real",
    "fake": "aadhaar_fake_all",
    "non_aadhaar": "not_aadhaar"
}

splits = {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
}

os.makedirs(OUT, exist_ok=True)

for split in splits:
    for cls in classes:
        os.makedirs(os.path.join(OUT, split, cls), exist_ok=True)

for cls, folder in classes.items():
    src_dir = os.path.join(BASE, folder)
    images = [f for f in os.listdir(
        src_dir) if f.lower().endswith((".jpg", ".png"))]
    random.shuffle(images)

    n = len(images)
    n_train = int(n * splits["train"])
    n_val = int(n * splits["val"])

    split_map = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }

    for split, files in split_map.items():
        for f in files:
            shutil.copy(
                os.path.join(src_dir, f),
                os.path.join(OUT, split, cls, f)
            )

    print(f"{cls}: total={n}, train={len(split_map['train'])}, "
          f"val={len(split_map['val'])}, test={len(split_map['test'])}")
