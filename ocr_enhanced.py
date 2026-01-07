import cv2
import numpy as np
import pytesseract
import re
from pathlib import Path
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def upscale(img):
    return cv2.resize(img, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)


def sharpen(img):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)


def deskew(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)
    thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if coords.shape[0] < 20:
        return img
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess(img_path):
    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    img = deskew(img)
    img = upscale(img)
    img = sharpen(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 41, 10)
    return th


def ocr_full(img_path):
    img = preprocess(img_path)
    pil = Image.fromarray(img)
    config = "--oem 1 --psm 6 -c dpi=300"
    return pytesseract.image_to_string(pil, lang='eng', config=config)


def ocr_numeric(img_path):
    img = preprocess(img_path)
    pil = Image.fromarray(img)
    config = "--oem 1 --psm 6 -c tessedit_char_whitelist=0123456789 -c dpi=300"
    return pytesseract.image_to_string(pil, config=config)

# Aadhaar / PAN / DOB extractors


def extract_aadhaar(text):
    # find 12 digits even if broken by spaces
    digits = re.findall(r'\d', text)
    if len(digits) >= 12:
        d = ''.join(digits)
        if len(d) >= 12:
            d = d[:12]
            return f"{d[:4]} {d[4:8]} {d[8:12]}"
    return None


def extract_dob(text):
    p = r'(0?[1-9]|[12][0-9]|3[01])[/\-\.](0?[1-9]|1[0-2])[/\-\.](19|20)\d{2}'
    m = re.search(p, text)
    return m.group(0) if m else None


def extract_pan(text):
    p = r'\b[A-Z]{5}[0-9]{4}[A-Z]\b'
    m = re.search(p, text.replace(" ", ""))
    return m.group(0) if m else None


if __name__ == "__main__":
    import sys
    img = sys.argv[1]
    full = ocr_full(img)
    num = ocr_numeric(img)

    print("NUMERIC OCR:", num[:200])
    print("AADHAAR:", extract_aadhaar(num + full))
    print("DOB:", extract_dob(full))
    print("PAN:", extract_pan(full))
    print("FULL OCR:", full[:500])
