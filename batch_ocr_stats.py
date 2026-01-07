# batch_ocr_stats.py
import csv
import re
from pathlib import Path
import subprocess
import sys
import pytesseract
import cv2
import numpy as np
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def preprocess_for_numeric(img_path):
    arr = np.fromfile(str(img_path), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    # basic upscale + sharpen + grayscale + adaptive threshold
    img = cv2.resize(img, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    img = cv2.filter2D(img, -1, kernel)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 10)
    return th


def ocr_numeric_image(img_arr):
    pil = Image.fromarray(img_arr)
    config = "--oem 1 --psm 6 -c tessedit_char_whitelist=0123456789 -c dpi=300"
    return pytesseract.image_to_string(pil, config=config)


def extract_aadhaar_from_text(txt):
    digits = re.findall(r'\d', txt)
    if len(digits) >= 12:
        d = ''.join(digits)[:12]
        return f"{d[:4]} {d[4:8]} {d[8:12]}"
    return None


src = Path("dataset_preprocessed/aadhaar_real")
out_csv = Path("ocr_stats_aadhaar_real.csv")
rows = []
files = sorted(list(src.glob("*.*")))
print("Files to process:", len(files))
for p in files:
    try:
        img = preprocess_for_numeric(p)
        if img is None:
            rows.append([str(p), "", ""])
            continue
        txt = ocr_numeric_image(img)
        aad = extract_aadhaar_from_text(txt)
        rows.append([str(p), aad or "", txt.strip().replace("\n", " ")[:200]])
    except Exception as e:
        rows.append([str(p), "", f"ERR:{e}"])

# write results
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["path", "aadhaar_extracted", "numeric_ocr_preview"])
    w.writerows(rows)

# basic summary
total = len(rows)
found = sum(1 for r in rows if r[1])
print(f"Total: {total}  Aadhaar_found: {found}  Rate: {found/total:.3f}")
print("Wrote:", out_csv)
