# scrape.py — uses BingImageCrawler (works in 2025/2026)

from icrawler.builtin import BingImageCrawler
import os

BASE_DIR = "ewaste_scraped"

queries = [
    "e-waste pile India",
    "discarded mobile phones scrap",
    "PCB circuit board pile",
    "keyboard scrap heap",
    "old television dump",
    "printer scrap India",
    "washing machine scrap yard",
    "battery recycling pile",
    "electronic waste recycling center",
    "ewaste graveyard",
    "laptop scrap pile",
    "monitor dump yard",
    "hard drive scrap",
    "electronic components pile",
    "scrap PCB boards India"
]

for query in queries:
    folder_name = query.replace(" ", "_")[:30]
    save_path = os.path.join(BASE_DIR, folder_name)
    os.makedirs(save_path, exist_ok=True)

    print(f"\nScraping: {query}")
    try:
        crawler = BingImageCrawler(
            feeder_threads=1,
            parser_threads=2,
            downloader_threads=4,
            storage={"root_dir": save_path}
        )
        crawler.crawl(
            keyword=query,
            filters={"type": "photo"},   # skip illustrations/clipart
            max_num=100,
            min_size=(200, 200)          # skip tiny thumbnails
        )
        count = len(os.listdir(save_path))
        print(f"✅ Saved {count} images → {save_path}")
    except Exception as e:
        print(f"⚠️  Failed for '{query}': {e}")
        continue

# Final count
total = sum(
    len(files)
    for _, _, files in os.walk(BASE_DIR)
)
print(f"\n✅ Total images scraped: {total}")