"""
E-Waste Urban Miner — ETL Pipeline
===================================
ETL = Extract → Transform → Load

EXTRACT : Download e-waste images from Bing / DuckDuckGo
TRANSFORM: Validate, clean, resize, deduplicate images
LOAD     : Organise into train/valid/test split with YOLO structure

Run modes:
  python etl_pipeline.py --mode full       # full pipeline
  python etl_pipeline.py --mode extract    # download only
  python etl_pipeline.py --mode transform  # clean only
  python etl_pipeline.py --mode load       # organise only
  python etl_pipeline.py --mode validate   # check existing dataset
"""

import os, sys, shutil, random, hashlib, logging, sqlite3, json
import argparse, time
from pathlib import Path
from datetime import datetime
from PIL import Image, UnidentifiedImageError

# ── LOGGING SETUP ─────────────────────────────────────────────────────────────

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / f"etl_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger("ETL")

# ── CONFIG ────────────────────────────────────────────────────────────────────

QUERIES = {
    "Battery":        ["battery recycling pile", "lithium battery scrap", "AA battery ewaste"],
    "Keyboard":       ["keyboard scrap heap", "old keyboard ewaste", "computer keyboard disposal"],
    "Microwave":      ["microwave oven scrap", "old microwave disposal", "microwave ewaste India"],
    "Mobile":         ["discarded mobile phones scrap", "smartphone ewaste pile", "broken phone dump"],
    "Mouse":          ["computer mouse scrap", "old mouse ewaste", "input device disposal"],
    "PCB":            ["PCB circuit board pile", "printed circuit board recycling", "green PCB scrap"],
    "Player":         ["DVD player scrap", "media player ewaste", "set top box disposal"],
    "Printer":        ["printer scrap India", "old inkjet printer dump", "laser printer ewaste"],
    "Television":     ["old television dump", "CRT monitor pile ewaste", "TV scrap yard"],
    "Washing_Machine":["washing machine scrap yard", "washer ewaste dump", "old appliance recycling"],
}

IMAGES_PER_QUERY = 50       # images per search query
MIN_IMAGE_SIZE   = (100, 100)  # minimum pixel dimensions
MAX_FILE_SIZE_MB = 10          # skip files larger than this

RAW_DIR    = Path("data/etl_raw")
CLEAN_DIR  = Path("data/etl_clean")
OUTPUT_DIR = Path("data/etl_output")
DB_PATH    = Path("logs/etl_pipeline.db")

TRAIN_RATIO = 0.70
VALID_RATIO = 0.20
TEST_RATIO  = 0.10

LABELS = list(QUERIES.keys())

# ── DATABASE SETUP ────────────────────────────────────────────────────────────

def init_db():
    """Initialise SQLite database for ETL run tracking."""
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS etl_runs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id      TEXT NOT NULL,
            stage       TEXT NOT NULL,
            started_at  TEXT NOT NULL,
            finished_at TEXT,
            status      TEXT DEFAULT 'running',
            details     TEXT
        );

        CREATE TABLE IF NOT EXISTS image_registry (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            filename     TEXT NOT NULL,
            class_label  TEXT NOT NULL,
            split        TEXT NOT NULL,
            file_hash    TEXT UNIQUE,
            width        INTEGER,
            height       INTEGER,
            source       TEXT,
            added_at     TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS etl_stats (
            run_id       TEXT NOT NULL,
            stage        TEXT NOT NULL,
            class_label  TEXT,
            count        INTEGER DEFAULT 0,
            metric       TEXT,
            recorded_at  TEXT NOT NULL
        );
    """)
    conn.commit()
    return conn

def log_run(conn, run_id, stage, status, details=None):
    cur = conn.cursor()
    cur.execute("""
        INSERT OR REPLACE INTO etl_runs (run_id, stage, started_at, status, details)
        VALUES (?, ?, ?, ?, ?)
    """, (run_id, stage, datetime.now().isoformat(), status, json.dumps(details or {})))
    conn.commit()

def log_stat(conn, run_id, stage, label, count, metric):
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO etl_stats (run_id, stage, class_label, count, metric, recorded_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (run_id, stage, label, count, metric, datetime.now().isoformat()))
    conn.commit()

# ── STAGE 1: EXTRACT ──────────────────────────────────────────────────────────

def extract(conn, run_id):
    """
    Download images from DuckDuckGo for each e-waste category.
    Saves raw images to data/etl_raw/<ClassName>/
    """
    log.info("=" * 60)
    log.info("STAGE 1: EXTRACT — Downloading images")
    log.info("=" * 60)

    try:
        from duckduckgo_search import DDGS
        import requests
    except ImportError:
        log.error("Missing packages. Run: pip install duckduckgo-search requests")
        sys.exit(1)

    HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    total_downloaded = 0

    for class_name, queries in QUERIES.items():
        class_dir = RAW_DIR / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        existing = len(list(class_dir.glob("*.*")))
        log.info(f"  [{class_name}] existing: {existing} images")

        downloaded = 0

        for query in queries:
            if downloaded >= IMAGES_PER_QUERY:
                break
            try:
                time.sleep(1.5)
                with DDGS() as ddgs:
                    results = list(ddgs.images(
                        keywords=query,
                        max_results=30,
                        type_image="photo",
                        size="Medium"
                    ))
                for i, result in enumerate(results):
                    url = result.get("image", "")
                    if not url:
                        continue
                    ext = url.split("?")[0].split(".")[-1].lower()
                    if ext not in ("jpg", "jpeg", "png", "webp"):
                        ext = "jpg"
                    fname = class_dir / f"{class_name}_{existing+downloaded:05d}.{ext}"
                    try:
                        r = requests.get(url, headers=HEADERS, timeout=8)
                        if r.status_code == 200 and "image" in r.headers.get("Content-Type",""):
                            with open(fname, "wb") as f:
                                f.write(r.content)
                            downloaded += 1
                    except Exception:
                        continue
                    if downloaded >= IMAGES_PER_QUERY:
                        break
            except Exception as e:
                log.warning(f"    Query '{query}' failed: {e}")

        log.info(f"  [{class_name}] downloaded: {downloaded} new images")
        log_stat(conn, run_id, "extract", class_name, downloaded, "downloaded")
        total_downloaded += downloaded

    log.info(f"\n✅ EXTRACT complete — {total_downloaded} total images downloaded")
    log_run(conn, run_id, "extract", "complete", {"total": total_downloaded})
    return total_downloaded

# ── STAGE 2: TRANSFORM ────────────────────────────────────────────────────────

def file_hash(path):
    """MD5 hash of file for deduplication."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def transform(conn, run_id):
    """
    Validate, clean and deduplicate images from RAW_DIR.
    Copies valid images to CLEAN_DIR.
    """
    log.info("=" * 60)
    log.info("STAGE 2: TRANSFORM — Cleaning and validating images")
    log.info("=" * 60)

    stats = {
        "total_scanned":  0,
        "valid":          0,
        "corrupt":        0,
        "too_small":      0,
        "too_large":      0,
        "duplicate":      0,
    }

    seen_hashes = set()

    for class_name in QUERIES.keys():
        raw_class_dir   = RAW_DIR   / class_name
        clean_class_dir = CLEAN_DIR / class_name
        clean_class_dir.mkdir(parents=True, exist_ok=True)

        if not raw_class_dir.exists():
            log.warning(f"  [{class_name}] raw folder not found — skipping")
            continue

        class_valid = 0

        for img_path in raw_class_dir.iterdir():
            if not img_path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                continue

            stats["total_scanned"] += 1

            # Check file size
            size_mb = img_path.stat().st_size / 1024 / 1024
            if size_mb > MAX_FILE_SIZE_MB:
                stats["too_large"] += 1
                log.debug(f"    SKIP (too large {size_mb:.1f}MB): {img_path.name}")
                continue

            # Check image validity
            try:
                img = Image.open(img_path)
                img.verify()
                img = Image.open(img_path)  # reopen after verify
                w, h = img.size
            except (UnidentifiedImageError, Exception):
                stats["corrupt"] += 1
                log.debug(f"    SKIP (corrupt): {img_path.name}")
                continue

            # Check minimum size
            if w < MIN_IMAGE_SIZE[0] or h < MIN_IMAGE_SIZE[1]:
                stats["too_small"] += 1
                log.debug(f"    SKIP (too small {w}×{h}): {img_path.name}")
                continue

            # Deduplication by hash
            fhash = file_hash(img_path)
            if fhash in seen_hashes:
                stats["duplicate"] += 1
                log.debug(f"    SKIP (duplicate): {img_path.name}")
                continue
            seen_hashes.add(fhash)

            # ── Transform: convert to RGB JPEG, resize if huge ──────────
            try:
                img = img.convert("RGB")
                # Cap at 1280px on longest side to save disk space
                if max(w, h) > 1280:
                    ratio = 1280 / max(w, h)
                    img   = img.resize((int(w*ratio), int(h*ratio)), Image.LANCZOS)
                    w, h  = img.size

                out_path = clean_class_dir / (img_path.stem + ".jpg")
                img.save(out_path, "JPEG", quality=90)

                stats["valid"] += 1
                class_valid   += 1

            except Exception as e:
                log.warning(f"    Transform failed for {img_path.name}: {e}")
                continue

        log.info(f"  [{class_name}] clean images: {class_valid}")
        log_stat(conn, run_id, "transform", class_name, class_valid, "clean_images")

    log.info(f"\n{'='*40}")
    log.info(f"  Total scanned:  {stats['total_scanned']}")
    log.info(f"  Valid:          {stats['valid']}")
    log.info(f"  Corrupt:        {stats['corrupt']}")
    log.info(f"  Too small:      {stats['too_small']}")
    log.info(f"  Duplicates:     {stats['duplicate']}")
    log.info(f"{'='*40}")
    log.info(f"\n✅ TRANSFORM complete")

    log_run(conn, run_id, "transform", "complete", stats)
    return stats

# ── STAGE 3: LOAD ─────────────────────────────────────────────────────────────

def load(conn, run_id):
    """
    Organise clean images into YOLOv8 dataset structure:
    etl_output/
      train/images/  train/labels/
      valid/images/  valid/labels/
      test/images/   test/labels/
      data.yaml
    Labels are whole-image boxes (cx=0.5, cy=0.5, w=1.0, h=1.0).
    Replace with Roboflow-exported labels for proper bounding boxes.
    """
    log.info("=" * 60)
    log.info("STAGE 3: LOAD — Building dataset structure")
    log.info("=" * 60)

    # Create output directories
    for split in ["train", "valid", "test"]:
        (OUTPUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    split_counts = {"train": 0, "valid": 0, "test": 0}
    registry_rows = []

    for idx, class_name in enumerate(LABELS):
        clean_class_dir = CLEAN_DIR / class_name
        if not clean_class_dir.exists():
            log.warning(f"  [{class_name}] clean folder missing — skipping")
            continue

        images = list(clean_class_dir.glob("*.jpg"))
        random.shuffle(images)

        n = len(images)
        train_end = int(n * TRAIN_RATIO)
        valid_end = int(n * (TRAIN_RATIO + VALID_RATIO))

        splits = {
            "train": images[:train_end],
            "valid": images[train_end:valid_end],
            "test":  images[valid_end:]
        }

        for split_name, split_images in splits.items():
            for img_path in split_images:
                # Copy image
                dst_img = OUTPUT_DIR / split_name / "images" / img_path.name
                shutil.copy2(img_path, dst_img)

                # Write whole-image YOLO label
                dst_lbl = OUTPUT_DIR / split_name / "labels" / (img_path.stem + ".txt")
                with open(dst_lbl, "w") as f:
                    f.write(f"{idx} 0.500000 0.500000 1.000000 1.000000\n")

                split_counts[split_name] += 1

                # Track in registry
                fhash = file_hash(img_path)
                registry_rows.append((
                    img_path.name, class_name, split_name,
                    fhash, None, None, "etl_pipeline",
                    datetime.now().isoformat()
                ))

        log.info(f"  [{class_name}] train:{len(splits['train'])} valid:{len(splits['valid'])} test:{len(splits['test'])}")
        log_stat(conn, run_id, "load", class_name, len(images), "total_loaded")

    # Register images in DB
    cur = conn.cursor()
    cur.executemany("""
        INSERT OR IGNORE INTO image_registry
        (filename, class_label, split, file_hash, width, height, source, added_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, registry_rows)
    conn.commit()

    # Write data.yaml
    yaml_content = f"""# E-Waste Urban Miner — YOLOv8 Dataset
# Generated by ETL Pipeline on {datetime.now().strftime('%Y-%m-%d %H:%M')}
# Replace whole-image labels with Roboflow bounding box labels for best results

path: {OUTPUT_DIR.resolve()}
train: train/images
val:   valid/images
test:  test/images

nc: {len(LABELS)}
names: {LABELS}

# Dataset Statistics
# Total images: {sum(split_counts.values())}
# Train: {split_counts['train']} | Valid: {split_counts['valid']} | Test: {split_counts['test']}
"""
    with open(OUTPUT_DIR / "data.yaml", "w") as f:
        f.write(yaml_content)

    log.info(f"\n{'='*40}")
    log.info(f"  Train images: {split_counts['train']}")
    log.info(f"  Valid images: {split_counts['valid']}")
    log.info(f"  Test  images: {split_counts['test']}")
    log.info(f"  Total:        {sum(split_counts.values())}")
    log.info(f"  Output:       {OUTPUT_DIR.resolve()}")
    log.info(f"{'='*40}")
    log.info(f"\n✅ LOAD complete — dataset ready at {OUTPUT_DIR}")

    log_run(conn, run_id, "load", "complete", split_counts)
    return split_counts

# ── STAGE 4: VALIDATE ─────────────────────────────────────────────────────────

def validate(conn, run_id):
    """
    Validate existing dataset — checks image/label pairing,
    class distribution, and dataset health.
    """
    log.info("=" * 60)
    log.info("STAGE 4: VALIDATE — Dataset health check")
    log.info("=" * 60)

    issues   = []
    report   = {}

    for split in ["train", "valid", "test"]:
        img_dir = OUTPUT_DIR / split / "images"
        lbl_dir = OUTPUT_DIR / split / "labels"

        if not img_dir.exists():
            log.warning(f"  [{split}] image directory not found")
            continue

        images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
        labels = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        img_stems = {p.stem for p in images}
        lbl_stems = {p.stem for p in labels}

        unlabeled = img_stems - lbl_stems
        orphan    = lbl_stems - img_stems

        if unlabeled:
            issues.append(f"{split}: {len(unlabeled)} images without labels")
        if orphan:
            issues.append(f"{split}: {len(orphan)} labels without images")

        report[split] = {
            "images":    len(images),
            "labels":    len(labels),
            "unlabeled": len(unlabeled),
            "orphaned":  len(orphan)
        }

        log.info(f"  [{split}] images:{len(images)} labels:{len(labels)} "
                 f"unlabeled:{len(unlabeled)} orphaned:{len(orphan)}")

    # Class distribution from DB
    cur = conn.cursor()
    cur.execute("""
        SELECT class_label, split, COUNT(*) as cnt
        FROM image_registry GROUP BY class_label, split
        ORDER BY class_label, split
    """)
    rows = cur.fetchall()
    if rows:
        log.info("\n  Class distribution (from registry):")
        for class_label, split, cnt in rows:
            log.info(f"    {class_label:<20} {split:<8} {cnt}")

    if issues:
        log.warning(f"\n⚠️  Issues found:")
        for issue in issues:
            log.warning(f"  - {issue}")
    else:
        log.info("\n✅ VALIDATE complete — no issues found")

    log_run(conn, run_id, "validate", "complete", {"report": report, "issues": issues})
    return report

# ── MAIN ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="E-Waste ETL Pipeline")
    parser.add_argument(
        "--mode",
        choices=["full", "extract", "transform", "load", "validate"],
        default="full",
        help="Pipeline stage to run"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    random.seed(args.seed)

    run_id = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log.info(f"\n{'='*60}")
    log.info(f"E-WASTE URBAN MINER — ETL PIPELINE")
    log.info(f"Run ID : {run_id}")
    log.info(f"Mode   : {args.mode.upper()}")
    log.info(f"Time   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"{'='*60}\n")

    conn = init_db()

    start = time.time()

    try:
        if args.mode in ("full", "extract"):
            extract(conn, run_id)

        if args.mode in ("full", "transform"):
            transform(conn, run_id)

        if args.mode in ("full", "load"):
            load(conn, run_id)

        if args.mode in ("full", "validate"):
            validate(conn, run_id)

    except KeyboardInterrupt:
        log.info("\nPipeline interrupted by user")
    except Exception as e:
        log.error(f"Pipeline failed: {e}", exc_info=True)
        log_run(conn, run_id, args.mode, "failed", {"error": str(e)})
        sys.exit(1)
    finally:
        elapsed = time.time() - start
        log.info(f"\n{'='*60}")
        log.info(f"Pipeline finished in {elapsed:.1f} seconds")
        log.info(f"Logs saved to: logs/")
        log.info(f"DB saved to:   {DB_PATH}")
        log.info(f"{'='*60}")
        conn.close()

if __name__ == "__main__":
    main()