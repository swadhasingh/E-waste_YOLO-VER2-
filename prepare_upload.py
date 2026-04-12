# prepare_upload.py
import shutil, os

print("Zipping annotated dataset...")
shutil.make_archive("ewaste_annotated_yolo", "zip", "ewaste_annotated")
print("✅ Created: ewaste_annotated_yolo.zip")
print("\nNow go to:")
print("  kaggle.com/datasets → New Dataset")
print("  Upload: ewaste_annotated_yolo.zip")
print("  Name it: ewaste-annotated-yolo")
print("  Make it Private → Create")
```

Then on Kaggle:
```
kaggle.com → Datasets → New Dataset
→ Upload ewaste_annotated_yolo.zip
→ Name: ewaste-annotated-yolo
→ Private → Create Dataset
```

In your Kaggle training notebook, add it via **Add Data** and it appears at:
```
/kaggle/input/ewaste-annotated-yolo/
```

---

## Complete File Order to Run in VS Code
```
1. python download_weights.py     ← get Grounding DINO weights
2. python scrape.py               ← scrape ~1000 images
3. python clean_images.py         ← remove corrupt files
4. python auto_annotate.py        ← auto-label everything (takes ~20-40 min on CPU, ~5 min GPU)
5. python spot_check.py           ← visually verify quality
6. python prepare_upload.py       ← zip for Kaggle upload