# auto_annotate.py — fixed version

import os, cv2, torch, numpy as np
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO
import open_clip

INPUT_DIR   = "ewaste_scraped"
OUTPUT_DIR  = "ewaste_annotated"

SHORT_NAMES = [
    "Battery", "Keyboard", "Microwave", "Mobile", "Mouse",
    "PCB", "Player", "Printer", "Television", "Washing_Machine"
]

# Simpler, broader prompts — CLIP works better with these
CLIP_PROMPTS = [
    "battery",
    "keyboard",
    "microwave",
    "mobile phone",
    "computer mouse",
    "circuit board",
    "media player",
    "printer",
    "television",
    "washing machine",
]

# Much lower thresholds
YOLO_CONF    = 0.05   # very low — detect everything
CLIP_CONF    = 0.05   # very low — accept weak matches too
MIN_BOX_AREA = 0.002  # smaller minimum box

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Device: {device}")

print("Loading YOLOv8x...")
yolo = YOLO("yolov8x.pt")
print("✅ YOLOv8x ready")

print("Loading CLIP...")
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai"
)
clip_model = clip_model.to(device)
clip_model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")

with torch.no_grad():
    text_tokens   = tokenizer(CLIP_PROMPTS).to(device)
    text_features = clip_model.encode_text(text_tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

print("✅ CLIP ready\n")

def classify_crop(crop_bgr):
    if crop_bgr.size == 0:
        return 0, 0.0
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img  = Image.fromarray(crop_rgb)
    tensor   = clip_preprocess(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        img_features = clip_model.encode_image(tensor)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        sims  = (img_features @ text_features.T).squeeze(0)
        probs = sims.softmax(dim=-1)
    best_idx  = probs.argmax().item()
    best_conf = probs[best_idx].item()
    return best_idx, best_conf

# ── FOLDER-LEVEL FALLBACK LABEL ────────────────────────────────────────────────
# If YOLO finds nothing, use the whole image with a label inferred from folder name
FOLDER_CLASS_MAP = {
    "battery":        0,
    "keyboard":       1,
    "microwave":      2,
    "mobile":         3,
    "phone":          3,
    "mouse":          4,
    "pcb":            5,
    "circuit":        5,
    "hard_drive":     5,
    "hard":           5,
    "component":      5,
    "electronic":     5,
    "player":         6,
    "printer":        7,
    "television":     8,
    "monitor":        8,
    "tv":             8,
    "washing":        9,
    "washer":         9,
    "laptop":         3,
    "ewaste":         5,
    "scrap":          5,
    "graveyard":      5,
    "recycling":      5,
}

def folder_to_class(folder_name):
    folder = folder_name.lower()
    for keyword, cls_id in FOLDER_CLASS_MAP.items():
        if keyword in folder:
            return cls_id
    return None  # unknown

def whole_image_label(cls_id):
    """Use whole image as one bounding box (cx=0.5, cy=0.5, w=1.0, h=1.0)"""
    return f"{cls_id} 0.500000 0.500000 1.000000 1.000000"

# ── COLLECT IMAGES ─────────────────────────────────────────────────────────────

all_images = []
for root, _, files in os.walk(INPUT_DIR):
    for fname in files:
        if fname.lower().endswith((".jpg",".jpeg",".png",".webp")):
            all_images.append((root, fname))

print(f"Found {len(all_images)} images\n")

os.makedirs(f"{OUTPUT_DIR}/images",     exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/labels",     exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/visualized", exist_ok=True)

total = labeled = skipped = yolo_labeled = folder_labeled = 0

COLORS = [
    (0,255,0),(255,100,0),(0,100,255),(255,255,0),(0,255,255),
    (255,0,255),(128,255,0),(0,165,255),(255,128,0),(128,0,255)
]

for root, fname in tqdm(all_images, desc="Annotating"):
    img_path    = os.path.join(root, fname)
    folder_name = os.path.basename(root)

    try:
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            skipped += 1
            continue

        h, w  = img_bgr.shape[:2]
        img_area = h * w
        total += 1

        label_lines = []
        annotations = []
        method      = "none"

        # ── Method 1: YOLO + CLIP ──────────────────────────────────────────────
        results = yolo(img_bgr, conf=YOLO_CONF, verbose=False)[0]

        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                box_area = (x2-x1)*(y2-y1)
                if box_area / img_area < MIN_BOX_AREA:
                    continue
                x1=max(0,x1); y1=max(0,y1)
                x2=min(w,x2); y2=min(h,y2)
                if x2<=x1 or y2<=y1:
                    continue

                crop = img_bgr[y1:y2, x1:x2]
                cls_id, conf = classify_crop(crop)

                # Accept if conf > threshold OR folder strongly matches
                folder_cls = folder_to_class(folder_name)
                if conf < CLIP_CONF and folder_cls is None:
                    continue

                # If CLIP is uncertain but folder gives a hint, use folder class
                if conf < CLIP_CONF and folder_cls is not None:
                    cls_id = folder_cls
                    conf   = CLIP_CONF  # synthetic confidence

                cx = ((x1+x2)/2)/w
                cy = ((y1+y2)/2)/h
                bw = (x2-x1)/w
                bh = (y2-y1)/h
                label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                annotations.append((x1,y1,x2,y2,cls_id,conf))
                method = "yolo+clip"

        # ── Method 2: Whole-image fallback using folder name ──────────────────
        if not label_lines:
            folder_cls = folder_to_class(folder_name)
            if folder_cls is not None:
                label_lines.append(whole_image_label(folder_cls))
                method = "folder_fallback"
            else:
                skipped += 1
                continue

        # ── Save ──────────────────────────────────────────────────────────────
        base    = f"{folder_name}_{fname}"
        img_out = os.path.join(OUTPUT_DIR, "images", base)
        lbl_out = os.path.join(OUTPUT_DIR, "labels",
                               os.path.splitext(base)[0] + ".txt")

        cv2.imwrite(img_out, img_bgr)
        with open(lbl_out, "w") as f:
            f.write("\n".join(label_lines))

        labeled += 1
        if method == "yolo+clip":
            yolo_labeled += 1
        else:
            folder_labeled += 1

        # Visualize every 30
        if labeled % 30 == 0:
            viz = img_bgr.copy()
            for (x1,y1,x2,y2,cls_id,conf) in annotations:
                color = COLORS[cls_id % len(COLORS)]
                cv2.rectangle(viz,(x1,y1),(x2,y2),color,2)
                cv2.putText(viz,f"{SHORT_NAMES[cls_id]} {conf:.2f}",
                            (x1,max(y1-6,12)),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,2)
            if not annotations:  # folder fallback — draw full border
                cv2.rectangle(viz,(2,2),(w-2,h-2),COLORS[folder_to_class(folder_name)],3)
                cv2.putText(viz,SHORT_NAMES[folder_to_class(folder_name)],
                            (10,30),cv2.FONT_HERSHEY_SIMPLEX,1.0,
                            COLORS[folder_to_class(folder_name)],2)
            cv2.imwrite(os.path.join(OUTPUT_DIR,"visualized",base),viz)

    except Exception as e:
        tqdm.write(f"⚠️  {fname}: {e}")
        skipped += 1
        continue

with open(f"{OUTPUT_DIR}/classes.txt","w") as f:
    f.write("\n".join(SHORT_NAMES))

with open(f"{OUTPUT_DIR}/data.yaml","w") as f:
    f.write(f"""path: {os.path.abspath(OUTPUT_DIR)}
train: images
val:   images
nc:    {len(SHORT_NAMES)}
names: {SHORT_NAMES}
""")

print(f"""
╔══════════════════════════════════════════╗
  ✅  Annotation complete
  Processed      : {total}
  Labeled        : {labeled}
  → YOLO+CLIP    : {yolo_labeled}
  → Folder label : {folder_labeled}
  Skipped        : {skipped}
╚══════════════════════════════════════════╝
""")