# download_weights.py
import os, urllib.request

os.makedirs("weights", exist_ok=True)

print("Downloading Grounding DINO weights (~700MB)...")
urllib.request.urlretrieve(
    "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth",
    "weights/groundingdino_swint_ogc.pth"
)
print("✅ Done")