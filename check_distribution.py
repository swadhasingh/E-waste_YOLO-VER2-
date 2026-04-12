# check_distribution.py
import os

BASE_DIR = "ewaste_scraped"

print(f"{'Folder':<35} {'Images':>7}")
print("-" * 44)

total = 0
empty = []

for folder in sorted(os.listdir(BASE_DIR)):
    folder_path = os.path.join(BASE_DIR, folder)
    if not os.path.isdir(folder_path):
        continue
    count = len([
        f for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ])
    status = "⚠️  LOW" if count < 30 else "✅"
    print(f"{folder:<35} {count:>7}  {status}")
    total += count
    if count == 0:
        empty.append(folder)

print("-" * 44)
print(f"{'TOTAL':<35} {total:>7}")

if empty:
    print(f"\n⚠️  Empty folders: {empty}")
    print("   Consider re-scraping these with scrape_ddg.py")