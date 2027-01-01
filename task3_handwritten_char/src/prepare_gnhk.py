import csv
import json
import random
from pathlib import Path

import cv2

SEED = 42
GNHK_ROOT = Path("data/gnhk")
CROPS_DIR = GNHK_ROOT / "crops"
OUT_CSV = Path("outputs/gnhk_manifest.csv")


def find_json_image_pairs(split_dir: Path):
    pairs = []
    for json_path in sorted(split_dir.rglob("*.json")):
        img_path = json_path.with_suffix(".jpg")
        if not img_path.exists():
            img_path = json_path.with_suffix(".png")
        if img_path.exists():
            pairs.append((json_path, img_path))
    return pairs


def process_split(pairs, split_name: str, val_pages: set, rows: list):
    skipped_tags = 0
    saved = 0

    for json_path, img_path in pairs:
        page_id = img_path.stem
        actual_split = "val" if (split_name == "train" and page_id in val_pages) else split_name

        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape[:2]

        with open(json_path, "r", encoding="utf-8", errors="ignore") as f:
            try:
                annotations = json.load(f)
            except json.JSONDecodeError:
                continue

        page_crop_dir = CROPS_DIR / actual_split / page_id
        page_crop_dir.mkdir(parents=True, exist_ok=True)

        for idx, item in enumerate(annotations):
            text = str(item.get("text", "")).strip()
            word_type = item.get("type", "H")
            poly = item.get("polygon", {})

            # Keep handwritten ASCII words only; skip %math%, %SC%, %NA%, empty, or very long strings
            if word_type != "H" or not text or "%" in text or len(text) > 20:
                skipped_tags += 1
                continue
            if not all(32 <= ord(c) <= 126 for c in text):
                skipped_tags += 1
                continue

            try:
                xs = [int(poly["x0"]), int(poly["x1"]), int(poly["x2"]), int(poly["x3"])]
                ys = [int(poly["y0"]), int(poly["y1"]), int(poly["y2"]), int(poly["y3"])]
            except (KeyError, TypeError, ValueError):
                continue

            x1, x2 = max(0, min(xs) - 2), min(w, max(xs) + 2)
            y1, y2 = max(0, min(ys) - 2), min(h, max(ys) + 2)
            if (x2 - x1) < 8 or (y2 - y1) < 8:
                continue

            crop = img[y1:y2, x1:x2]
            crop_path = page_crop_dir / f"{page_id}_{idx:04d}.png"
            cv2.imwrite(str(crop_path), crop)

            rows.append(
                {
                    "image_path": crop_path.as_posix(),
                    "label": text,
                    "source": "gnhk",
                    "split": actual_split,
                }
            )
            saved += 1

    return saved, skipped_tags


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    train_pairs = find_json_image_pairs(GNHK_ROOT / "train")
    test_pairs = find_json_image_pairs(GNHK_ROOT / "test")
    print(f"Found GNHK pages -> train: {len(train_pairs)} | test: {len(test_pairs)}")

    # Hold out 10% of train pages as a page-disjoint validation set
    train_page_ids = sorted({img_p.stem for _, img_p in train_pairs})
    rng = random.Random(SEED)
    rng.shuffle(train_page_ids)
    val_pages = set(train_page_ids[: max(1, int(0.10 * len(train_page_ids)))])

    rows = []
    tr_saved, tr_skip = process_split(train_pairs, "train", val_pages, rows)
    te_saved, te_skip = process_split(test_pairs, "test", set(), rows)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label", "source", "split"])
        writer.writeheader()
        writer.writerows(rows)

    counts = {"train": 0, "val": 0, "test": 0}
    for r in rows:
        counts[r["split"]] += 1

    print("\n=== GNHK Pre-Crop Summary ===")
    print(f"Saved word crops -> Train: {counts['train']:,} | Val: {counts['val']:,} | Test: {counts['test']:,}")
    print(f"Skipped non-word/special tags: {tr_skip + te_skip:,}")
    print(f"Saved manifest -> {OUT_CSV}")


if __name__ == "__main__":
    main()