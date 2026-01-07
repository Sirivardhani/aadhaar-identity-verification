import streamlit as st
import subprocess
import tempfile
import os


st.set_page_config(
    page_title="AI Aadhaar Verification System",
    layout="wide"
)

st.title("AI-Powered Identity Verification System")

st.markdown(
    """
    This is a **student demonstration project** using **synthetic Aadhaar-like documents**.
    No real Aadhaar or UIDAI data is accessed or verified.
    """
)

st.divider()

# -----------------------------
# USER CHOICE
# -----------------------------
option = st.radio(
    "Select Verification Type:",
    (
        "Aadhaar Image Verification (Real / Fake / Non-Aadhaar)",
        "Aadhaar QR Code Decoding"
    )
)

st.divider()

# -----------------------------
# OPTION 1: AADHAAR IMAGE
# -----------------------------
if option == "Aadhaar Image Verification (Real / Fake / Non-Aadhaar)":
    st.subheader("Upload Aadhaar Document Image")

    uploaded_file = st.file_uploader(
        "Upload Aadhaar / Document Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Image",
                 use_column_width=True)

        import subprocess

if st.button("Analyze Aadhaar Document"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
        temp.write(uploaded_file.read())
        temp_path = temp.name

    result = subprocess.run(
        ["python", "run_project.py", temp_path],
        capture_output=True,
        text=True
    )

    st.subheader("Model Output")
    st.text(result.stdout)


# -----------------------------
# OPTION 2: QR DECODER
# -----------------------------
elif option == "Aadhaar QR Code Decoding":

    st.subheader("Upload Aadhaar QR Code Image")

    qr_file = st.file_uploader(
        "Upload QR Image",
        type=["jpg", "jpeg", "png"]
    )

    if qr_file is not None:
        st.image(qr_file, caption="Uploaded QR Image", use_column_width=True)

        if st.button("Decode QR"):
            st.info("Decoding QR code...")

            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp:
                temp.write(qr_file.read())
                temp_path = temp.name

            result = subprocess.run(
                ["python", "qr_decoder.py", temp_path],
                capture_output=True,
                text=True
            )

            st.subheader("QR Decoded Output")
            st.text(result.stdout)

            os.remove(temp_path)
