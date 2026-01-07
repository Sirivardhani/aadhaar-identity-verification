# organize_dataset.py
import os
import shutil

# <-- adjust if needed
BASE = r"C:\Users\HP\Downloads\drive-download-20251210T034144Z-1-001"

real_src = os.path.join(BASE, "Aadhar")
fake_src = os.path.join(BASE, "fake_aadhaar")
non_src = os.path.join(BASE, "Non aadhar")

os.makedirs("dataset/aadhaar_real", exist_ok=True)
os.makedirs("dataset/aadhaar_fake", exist_ok=True)
os.makedirs("dataset/not_aadhaar", exist_ok=True)


def copy_files(src, dst):
    if not os.path.isdir(src):
        print("Source not found:", src)
        return
    for f in os.listdir(src):
        s = os.path.join(src, f)
        d = os.path.join(dst, f)
        if os.path.isfile(s):
            shutil.copy2(s, d)


copy_files(real_src, "dataset/aadhaar_real")
copy_files(fake_src, "dataset/aadhaar_fake")
copy_files(non_src,  "dataset/not_aadhaar")

print("Organized into dataset/:")
print("  - dataset/aadhaar_real ->", len(os.listdir("dataset/aadhaar_real")))
print("  - dataset/aadhaar_fake ->", len(os.listdir("dataset/aadhaar_fake")))
print("  - dataset/not_aadhaar  ->", len(os.listdir("dataset/not_aadhaar")))
