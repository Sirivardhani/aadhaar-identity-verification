import cv2
import pytesseract
import re

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def extract_aadhaar_text(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    text = pytesseract.image_to_string(gray, lang="eng")
    return text


def extract_key_fields(text):
    aadhaar = re.findall(r"\b\d{4}\s\d{4}\s\d{4}\b", text)
    dob = re.findall(r"\b\d{2}/\d{2}/\d{4}\b", text)

    return {
        "aadhaar_number": aadhaar[0] if aadhaar else None,
        "dob": dob[0] if dob else None,
        "raw_text": text[:300]
    }
