import cv2
import os


def decode_qr(image_path: str) -> dict:
    """
    Decode QR code from an image.
    Handles:
    - Standard QR
    - Aadhaar Secure (encrypted) QR
    - No QR
    """

    if not os.path.exists(image_path):
        return {
            "qr_detected": False,
            "message": "Image file not found"
        }

    img = cv2.imread(image_path)

    if img is None:
        return {
            "qr_detected": False,
            "message": "Unable to read image"
        }

    detector = cv2.QRCodeDetector()
    data, points, _ = detector.detectAndDecode(img)

    # Case 1: QR detected but encrypted (Aadhaar Secure QR)
    if points is not None and data == "":
        return {
            "qr_detected": True,
            "type": "Aadhaar Secure QR",
            "message": (
                "QR code detected, but content is encrypted "
                "and protected by UIDAI. Personal data cannot "
                "be decoded using open-source tools."
            )
        }

    # Case 2: Normal QR with readable data
    if data:
        return {
            "qr_detected": True,
            "type": "Standard QR",
            "decoded_data": data
        }

    # Case 3: No QR found
    return {
        "qr_detected": False,
        "message": "No QR code detected in the image"
    }


# ---------------- TEST BLOCK ----------------
if __name__ == "__main__":
    test_image = "test_qr.png"  # change to Aadhaar image to test

    result = decode_qr(test_image)

    print("\n===== QR DECODER RESULT =====")
    for key, value in result.items():
        print(f"{key}: {value}")
