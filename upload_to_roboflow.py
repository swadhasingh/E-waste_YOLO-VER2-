# upload_to_roboflow.py
# pip install roboflow

from roboflow import Roboflow
import os

rf = Roboflow(api_key="BiqBO2iwlojARHtJFbIB")  # roboflow.com → settings → API key

# Create new project
project = rf.workspace("swadhas-workspace").project("ewaste-yolo-v2")

# Upload all your scraped images (no labels needed — Roboflow will auto-label)
IMAGE_DIR = "ewaste_scraped"

uploaded = 0
failed   = 0

for root, _, files in os.walk(IMAGE_DIR):
    for fname in files:
        if fname.lower().endswith((".jpg",".jpeg",".png",".webp")):
            fpath = os.path.join(root, fname)
            try:
                project.upload(fpath)
                uploaded += 1
                if uploaded % 50 == 0:
                    print(f"Uploaded {uploaded} images...")
            except Exception as e:
                failed += 1

print(f"\n✅ Done — {uploaded} uploaded, {failed} failed")
print("Now go to roboflow.com to run Auto-Label")