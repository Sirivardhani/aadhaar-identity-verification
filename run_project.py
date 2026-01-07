import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pytesseract
import cv2
import re
import os

# ---------------- CONFIG ----------------
MODEL_PATH = "fraud_model.pth"
CLASS_NAMES = ["fake", "non_aadhaar", "real"]
DEVICE = torch.device("cpu")

# ---------------- LOAD MODEL ----------------


def load_model():
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


model = load_model()

# ---------------- IMAGE TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------- QR PRESENCE CHECK ----------------


def detect_qr_presence(image_path):
    img = cv2.imread(image_path)
    detector = cv2.QRCodeDetector()
    _, points, _ = detector.detectAndDecode(img)
    return points is not None

# ---------------- OCR EXTRACTION ----------------


def extract_ocr_fields(image_path):
    text = pytesseract.image_to_string(Image.open(image_path))

    # Aadhaar number (masked)
    aadhaar_match = re.search(r"\b\d{4}\s\d{4}\s\d{4}\b", text)
    aadhaar = aadhaar_match.group(0) if aadhaar_match else "Not found"

    # DOB
    dob_match = re.search(r"\b\d{2}/\d{2}/\d{4}\b", text)
    dob = dob_match.group(0) if dob_match else "Not found"

    # Name (simple heuristic)
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 3]
    name = lines[0] if lines else "Not found"

    return name, dob, aadhaar

# ---------------- MAIN FUNCTION ----------------


def predict_document(image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        _, idx = torch.max(outputs, 1)

    prediction = CLASS_NAMES[idx.item()]

    if prediction == "real":
        decision = "VALID AADHAAR – PROCEED"
    elif prediction == "fake":
        decision = "FRAUD DETECTED – FAKE AADHAAR"
    else:
        decision = "NOT AN AADHAAR DOCUMENT"

    qr_present = detect_qr_presence(image_path)
    name, dob, aadhaar = extract_ocr_fields(image_path)

    return {
        "prediction": prediction,
        "decision": decision,
        "qr_present": qr_present,
        "name": name,
        "dob": dob,
        "aadhaar": aadhaar
    }


# ---------------- CLI SUPPORT ----------------
if __name__ == "__main__":
    import sys
    result = predict_document(sys.argv[1])
    for k, v in result.items():
        print(f"{k}: {v}")
