# clean_images.py
from PIL import Image
import os

BASE_DIR = "ewaste_scraped"
removed = 0
kept = 0

for root, dirs, files in os.walk(BASE_DIR):
    for fname in files:
        fpath = os.path.join(root, fname)
        try:
            img = Image.open(fpath)
            img.verify()
            kept += 1
        except Exception:
            print(f"Removing corrupt: {fpath}")
            os.remove(fpath)
            removed += 1

print(f"\n✅ Kept: {kept} | Removed: {removed} corrupt files")