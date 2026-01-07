# preprocess_dataset.py
import os
import cv2
import numpy as np
from pathlib import Path

INPUT_ROOT = "dataset"
OUT_ROOT = "dataset_preprocessed"
TARGET_WIDTH = 1024


def list_images(root):
    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    files = []
    for p in Path(root).rglob('*'):
        if p.suffix.lower() in exts:
            files.append(str(p))
    return files


def resize_keep_aspect(img, width=TARGET_WIDTH):
    h, w = img.shape[:2]
    if w == 0:
        return img
    scale = width/float(w)
    nh = max(1, int(h*scale))
    return cv2.resize(img, (width, nh), interpolation=cv2.INTER_AREA)


def denoise(img):
    try:
        return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    except:
        return img


def deskew(img):
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_not(gray)
        thresh = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))
        if coords.shape[0] < 50:
            return img
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        (h, w) = img.shape[:2]
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    except:
        return img


os.makedirs(OUT_ROOT, exist_ok=True)
images = list_images(INPUT_ROOT)
print("Found images:", len(images))

for p in images:
    try:
        arr = np.fromfile(p, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = resize_keep_aspect(img)
        img = denoise(img)
        img = deskew(img)
        rel = os.path.relpath(p, INPUT_ROOT)
        outp = os.path.join(OUT_ROOT, rel)
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        ext = Path(outp).suffix or '.jpg'
        _, enc = cv2.imencode(ext, img)
        with open(outp, 'wb') as f:
            enc.tofile(f)
    except Exception as e:
        print("ERR", p, e)

print("Preprocessing completed ->", OUT_ROOT)
