# generate_forgeries.py
import os
import cv2
import numpy as np
import random
import shutil
from glob import glob
from pathlib import Path

PRE = "dataset_preprocessed"
REAL_IN = os.path.join(PRE, "aadhaar_real")
# if you preprocessed original fake folder
EXIST_FAKE = os.path.join(PRE, "aadhaar_fake")
OUT_GEN = os.path.join(PRE, "aadhaar_fake_generated")
OUT_ALL_FAKE = os.path.join(PRE, "aadhaar_fake_all")

os.makedirs(OUT_GEN, exist_ok=True)
os.makedirs(OUT_ALL_FAKE, exist_ok=True)


def random_copy_move(img):
    h, w = img.shape[:2]
    rh, rw = max(1, int(h*0.18)), max(1, int(w*0.18))
    y = random.randint(0, max(0, h-rh-1))
    x = random.randint(0, max(0, w-rw-1))
    patch = img[y:y+rh, x:x+rw].copy()
    y2 = random.randint(0, max(0, h-rh-1))
    x2 = random.randint(0, max(0, w-rw-1))
    img2 = img.copy()
    img2[y2:y2+rh, x2:x2+rw] = patch
    return img2


def random_blur(img):
    k = random.choice([3, 5, 7])
    return cv2.GaussianBlur(img, (k, k), 0)


def overlay_text(img):
    h, w = img.shape[:2]
    txt = "XXXX-XXXX" if random.random() < 0.6 else "FAKE"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = random.uniform(0.8, 1.6)
    thickness = 2
    x = random.randint(10, max(10, int(w*0.5)))
    y = random.randint(int(h*0.2), int(h*0.8))
    img2 = img.copy()
    cv2.putText(img2, txt, (x, y), font, scale,
                (0, 0, 0), thickness+2, cv2.LINE_AA)
    cv2.putText(img2, txt, (x, y), font, scale,
                (255, 255, 255), thickness, cv2.LINE_AA)
    return img2


ops = [random_copy_move, random_blur, overlay_text]

# Generate 2 forged variants per real image (adjust multiplier if you want more)
real_files = glob(os.path.join(REAL_IN, "*"))
print("Source real images:", len(real_files))
cnt = 0
for i, src in enumerate(real_files):
    img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        continue
    for k in range(2):
        op = random.choice(ops)
        forged = op(img.copy())
        outp = os.path.join(OUT_GEN, f"forged_{i}_{k}.png")
        _, enc = cv2.imencode('.png', forged)
        with open(outp, 'wb') as f:
            enc.tofile(f)
        cnt += 1

# Copy existing fake_preprocessed (if any) + generated into aadhaar_fake_all
if os.path.isdir(EXIST_FAKE):
    for f in glob(os.path.join(EXIST_FAKE, "*")):
        shutil.copy2(f, OUT_ALL_FAKE)
# add generated
for f in glob(os.path.join(OUT_GEN, "*")):
    shutil.copy2(f, OUT_ALL_FAKE)

print("Generated forged images:", cnt)
print("Combined fake images in:", OUT_ALL_FAKE,
      "count:", len(list(Path(OUT_ALL_FAKE).glob('*'))))
