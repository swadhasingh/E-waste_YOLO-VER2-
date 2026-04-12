# topup_scrape.py
from duckduckgo_search import DDGS
import requests, os, time
from pathlib import Path

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# Rephrase the failed queries — DDG is sensitive to exact wording
LOW_CATEGORIES = {
    "electronic components circuit parts":  "ewaste_scraped/electronic_components_pile",
    "old hard disk drive scrap metal":      "ewaste_scraped/hard_drive_scrap",
    "old computer monitor disposal":        "ewaste_scraped/monitor_dump_yard",
    "printed circuit board recycling":      "ewaste_scraped/scrap_PCB_boards_India",
    # Extra buffer queries for the same folders
    "electronic parts junk pile":           "ewaste_scraped/electronic_components_pile",
    "HDD hard drive ewaste":                "ewaste_scraped/hard_drive_scrap",
    "CRT LCD monitor waste dump":           "ewaste_scraped/monitor_dump_yard",
    "green PCB boards scrap yard":          "ewaste_scraped/scrap_PCB_boards_India",
}

def download_image(url, save_path):
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        if r.status_code == 200 and "image" in r.headers.get("Content-Type", ""):
            with open(save_path, "wb") as f:
                f.write(r.content)
            return True
    except Exception:
        pass
    return False

for query, save_dir_str in LOW_CATEGORIES.items():
    save_dir = Path(save_dir_str)
    save_dir.mkdir(parents=True, exist_ok=True)
    existing = len([f for f in os.listdir(save_dir)
                    if f.lower().endswith((".jpg",".jpeg",".png",".webp"))])
    needed = max(0, 70 - existing)

    if needed == 0:
        print(f"✅ Already full: {save_dir_str}")
        continue

    print(f"Scraping '{query}' → need {needed} images...")
    saved = 0

    try:
        with DDGS() as ddgs:
            results = ddgs.images(
                keywords=query,
                max_results=needed + 30,
                type_image="photo",
                size="Medium"
            )
            for i, result in enumerate(results):
                url = result.get("image", "")
                if not url:
                    continue
                ext = url.split("?")[0].split(".")[-1].lower()
                if ext not in ("jpg", "jpeg", "png", "webp"):
                    ext = "jpg"
                fname = save_dir / f"{query[:15].replace(' ','_')}_{existing+i:04d}.{ext}"
                if download_image(url, fname):
                    saved += 1
                if saved >= needed:
                    break

        print(f"  ✅ Saved {saved} → {save_dir_str}")

    except Exception as e:
        print(f"  ⚠️  Failed: {e}")

    time.sleep(2)  # be polite between queries

print("\n✅ Top-up done — run check_distribution.py again")