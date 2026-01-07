# verify_tesseract.py
import pytesseract
import sys
import random
from pathlib import Path
from PIL import Image

# Make sure this path matches your installation:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

print("Tesseract executable:", pytesseract.pytesseract.tesseract_cmd)
try:
    print("Tesseract version:", pytesseract.get_tesseract_version())
except Exception as e:
    print("Error calling tesseract:", e)
    sys.exit(1)

candidates = list(Path("dataset_preprocessed/aadhaar_real").glob("*.*"))
if not candidates:
    print("No preprocessed aadhaar images found. Check dataset_preprocessed/aadhaar_real")
    sys.exit(0)

sample = str(random.choice(candidates))
print("OCR test on:", sample)
txt = pytesseract.image_to_string(Image.open(sample), lang='eng')
print("----- OCR (first 500 chars) -----")
print(txt[:500])
