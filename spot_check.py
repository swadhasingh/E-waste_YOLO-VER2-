# spot_check.py
# Opens 10 random annotated images so you can verify quality

import cv2, os, random

IMAGE_DIR = "ewaste_annotated/images"
LABEL_DIR = "ewaste_annotated/labels"
CLASSES   = ["Battery","Keyboard","Microwave","Mobile","Mouse",
             "PCB","Player","Printer","Television","Washing_Machine"]
COLORS    = [(0,255,0),(255,0,0),(0,0,255),(255,255,0),(0,255,255),
             (255,0,255),(128,255,0),(0,128,255),(255,128,0),(128,0,255)]

images = os.listdir(IMAGE_DIR)
samples = random.sample(images, min(10, len(images)))

for fname in samples:
    img_path = os.path.join(IMAGE_DIR, fname)
    lbl_path = os.path.join(LABEL_DIR, fname.rsplit(".", 1)[0] + ".txt")
    
    img = cv2.imread(img_path)
    if img is None or not os.path.exists(lbl_path):
        continue
    
    h, w = img.shape[:2]
    
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            
            # Convert YOLO to pixel coords
            x1 = int((cx - bw/2) * w)
            y1 = int((cy - bh/2) * h)
            x2 = int((cx + bw/2) * w)
            y2 = int((cy + bh/2) * h)
            
            color = COLORS[cls_id % len(COLORS)]
            cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
            cv2.putText(img, CLASSES[cls_id], (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    cv2.imshow(f"Check: {fname}", img)
    key = cv2.waitKey(0)
    if key == ord('q'):
        break

cv2.destroyAllWindows()