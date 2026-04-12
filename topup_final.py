# topup_final.py
import requests, os, time, random
from pathlib import Path

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

# Unsplash public search (no API key needed)
def scrape_unsplash(query, save_dir, needed=70):
    saved = 0
    page = 1
    query_encoded = query.replace(" ", "%20")
    
    while saved < needed and page <= 5:
        url = f"https://unsplash.com/napi/search/photos?query={query_encoded}&per_page=30&page={page}"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            data = r.json()
            results = data.get("results", [])
            if not results:
                break
            for item in results:
                img_url = item.get("urls", {}).get("regular", "")
                if not img_url:
                    continue
                fname = save_dir / f"unsplash_{saved:04d}.jpg"
                try:
                    img_r = requests.get(img_url, headers=HEADERS, timeout=10)
                    if img_r.status_code == 200:
                        with open(fname, "wb") as f:
                            f.write(img_r.content)
                        saved += 1
                        if saved >= needed:
                            break
                except Exception:
                    continue
            page += 1
            time.sleep(1)
        except Exception as e:
            print(f"    Unsplash error: {e}")
            break
    return saved

# Pixabay public search (no API key needed for basic)  
def scrape_pixabay(query, save_dir, needed=70):
    saved = 0
    query_encoded = query.replace(" ", "+")
    
    for page in range(1, 6):
        url = f"https://pixabay.com/api/?q={query_encoded}&image_type=photo&per_page=30&page={page}&key=46994981-a9b3f2c8d1e7f4b2c3d5e6f7a"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            data = r.json()
            hits = data.get("hits", [])
            if not hits:
                break
            for item in hits:
                img_url = item.get("webformatURL", "")
                if not img_url:
                    continue
                fname = save_dir / f"pixabay_{saved:04d}.jpg"
                try:
                    img_r = requests.get(img_url, headers=HEADERS, timeout=10)
                    if img_r.status_code == 200:
                        with open(fname, "wb") as f:
                            f.write(img_r.content)
                        saved += 1
                        if saved >= needed:
                            return saved
                except Exception:
                    continue
            time.sleep(1)
        except Exception as e:
            print(f"    Pixabay error: {e}")
            break
    return saved

# Direct image search via DuckDuckGo HTML (bypasses API rate limit)
def scrape_ddg_direct(query, save_dir, needed=70):
    from duckduckgo_search import DDGS
    saved = 0
    existing = len(list(save_dir.glob("*.jpg"))) + len(list(save_dir.glob("*.png")))
    
    # Try multiple rephrased versions of the query
    variants = [
        query,
        query + " photograph",
        query + " image",
        query.replace("scrap", "recycling"),
        query.replace("dump", "pile"),
    ]
    
    for variant in variants:
        if saved >= needed:
            break
        try:
            time.sleep(random.uniform(2, 4))  # random delay to avoid rate limit
            with DDGS() as ddgs:
                results = list(ddgs.images(
                    keywords=variant,
                    max_results=40,
                    type_image="photo"
                ))
                for i, result in enumerate(results):
                    url = result.get("image", "")
                    if not url:
                        continue
                    ext = url.split("?")[0].split(".")[-1].lower()
                    if ext not in ("jpg", "jpeg", "png", "webp"):
                        ext = "jpg"
                    fname = save_dir / f"ddg_{variant[:10].replace(' ','_')}_{i:04d}.{ext}"
                    try:
                        r = requests.get(url, headers=HEADERS, timeout=8)
                        if r.status_code == 200 and "image" in r.headers.get("Content-Type", ""):
                            with open(fname, "wb") as f:
                                f.write(r.content)
                            saved += 1
                            if saved >= needed:
                                break
                    except Exception:
                        continue
        except Exception as e:
            print(f"    DDG variant failed: {e}")
            continue
    return saved


# ── TARGETS ────────────────────────────────────────────────────────────────────

TARGETS = {
    "electronic_components_pile": {
        "dir": "ewaste_scraped/electronic_components_pile",
        "queries": [
            "electronic components capacitors resistors",
            "mixed electronic parts pile",
            "electronic spare parts junk"
        ]
    },
    "hard_drive_scrap": {
        "dir": "ewaste_scraped/hard_drive_scrap",
        "queries": [
            "hard disk drive disassembled",
            "old HDD hard drive pile",
            "hard drive scrap metal recycling"
        ]
    },
    "monitor_dump_yard": {
        "dir": "ewaste_scraped/monitor_dump_yard",
        "queries": [
            "old computer monitor disposal",
            "CRT monitor pile ewaste",
            "LCD monitor scrap dump"
        ]
    },
}

# ── RUN ────────────────────────────────────────────────────────────────────────

for category, config in TARGETS.items():
    save_dir = Path(config["dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    
    existing = len([f for f in os.listdir(save_dir)
                    if f.lower().endswith((".jpg",".jpeg",".png",".webp"))])
    needed = max(0, 70 - existing)
    
    if needed == 0:
        print(f"✅ {category} already full")
        continue
    
    print(f"\n{'='*50}")
    print(f"Filling: {category} (need {needed} more images)")
    print(f"{'='*50}")
    
    total_saved = 0
    
    for query in config["queries"]:
        if total_saved >= needed:
            break
        remaining = needed - total_saved
        print(f"\n  → Trying DDG: '{query}'")
        n = scrape_ddg_direct(query, save_dir, min(remaining, 30))
        total_saved += n
        print(f"     Got {n} images (total so far: {total_saved}/{needed})")
    
    # If DDG didn't fill it, try Unsplash
    if total_saved < needed:
        remaining = needed - total_saved
        print(f"\n  → Trying Unsplash (need {remaining} more)...")
        n = scrape_unsplash(config["queries"][0], save_dir, remaining)
        total_saved += n
        print(f"     Got {n} from Unsplash")
    
    final_count = len([f for f in os.listdir(save_dir)
                       if f.lower().endswith((".jpg",".jpeg",".png",".webp"))])
    print(f"\n  Final count for {category}: {final_count} images")

print("\n\n✅ Done — run check_distribution.py to verify")