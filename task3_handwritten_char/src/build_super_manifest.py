import csv
import json
import random
import string
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import EMNIST

SEED = 42
MAX_LABEL_LEN = 20

IAM_CSV = Path("outputs/dataset_manifest.csv")
GNHK_CSV = Path("outputs/gnhk_manifest.csv")
KAGGLE_DIR = Path("data/kaggle_413k")
CVL_DIR = Path("data/cvl/cvl-database-1-1")
EMNIST_DIR = Path("data/emnist")

OUT_MANIFEST = Path("outputs/super_manifest.csv")
OUT_VOCAB = Path("outputs/vocab.json")
OUT_GRID = Path("outputs/super_sample_grid.png")


def is_valid_label(text: str) -> bool:
    if not text or len(text) > MAX_LABEL_LEN:
        return False
    return all(32 <= ord(c) <= 126 for c in text)


def load_existing_manifest(csv_path: Path, source_name: str):
    rows = []
    if not csv_path.exists():
        print(f"[WARN] Missing {csv_path}, skipping {source_name}.")
        return rows
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            label = str(r.get("label", "")).strip()
            img_path = str(r.get("image_path", "")).strip()
            split = str(r.get("split", "train")).strip()
            if is_valid_label(label) and Path(img_path).exists():
                rows.append(
                    {
                        "image_path": Path(img_path).as_posix(),
                        "label": label,
                        "source": source_name,
                        "split": split,
                    }
                )
    return rows


def load_kaggle_413k():
    rows = []
    skipped = 0
    split_specs = [
        ("train", KAGGLE_DIR / "written_name_train_v2.csv", KAGGLE_DIR / "train_v2" / "train"),
        ("val", KAGGLE_DIR / "written_name_validation_v2.csv", KAGGLE_DIR / "validation_v2" / "validation"),
        ("test", KAGGLE_DIR / "written_name_test_v2.csv", KAGGLE_DIR / "test_v2" / "test"),
    ]
    for split, csv_path, img_dir in split_specs:
        if not csv_path.exists():
            print(f"[WARN] Missing {csv_path}")
            continue
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for r in reader:
                fname = str(r.get("FILENAME", "")).strip()
                label = str(r.get("IDENTITY", "")).strip()
                if not fname or not label or label.upper() in {"UNREADABLE", "EMPTY", "NAN"}:
                    skipped += 1
                    continue
                if not is_valid_label(label):
                    skipped += 1
                    continue
                img_path = img_dir / fname
                if not img_path.exists():
                    skipped += 1
                    continue
                rows.append(
                    {
                        "image_path": img_path.as_posix(),
                        "label": label,
                        "source": "kaggle_413k",
                        "split": split,
                    }
                )
    print(f"Kaggle 413k -> kept: {len(rows):,} | skipped (UNREADABLE/EMPTY/bad): {skipped:,}")
    return rows


def load_cvl():
    rows = []
    skipped = 0
    train_words_dir = CVL_DIR / "trainset" / "words"
    test_words_dir = CVL_DIR / "testset" / "words"

    if not train_words_dir.exists() or not test_words_dir.exists():
        print(f"[WARN] CVL words folders not found under {CVL_DIR}")
        return rows

    # Writer-disjoint 10% validation split from CVL trainset writers
    train_writers = sorted([p.name for p in train_words_dir.iterdir() if p.is_dir()])
    rng = random.Random(SEED)
    rng.shuffle(train_writers)
    val_writers = set(train_writers[: max(1, int(0.10 * len(train_writers)))])

    def scan_dir(base_dir: Path, is_test: bool):
        nonlocal skipped
        for img_path in sorted(base_dir.rglob("*.tif")):
            # CVL word filename format: <writer>-<text>-<line>-<word>-<GROUNDTRUTH>.tif
            parts = img_path.stem.split("-")
            if len(parts) < 5:
                skipped += 1
                continue
            writer_id = parts[0]
            label = "-".join(parts[4:]).strip()
            if not is_valid_label(label):
                skipped += 1
                continue
            if is_test:
                split = "test"
            else:
                split = "val" if writer_id in val_writers else "train"
            rows.append(
                {
                    "image_path": img_path.as_posix(),
                    "label": label,
                    "source": "cvl",
                    "split": split,
                }
            )

    scan_dir(train_words_dir, is_test=False)
    scan_dir(test_words_dir, is_test=True)
    print(f"CVL v1.1    -> kept: {len(rows):,} | skipped: {skipped:,} (val writers: {len(val_writers)})")
    return rows


def save_super_sample_grid(all_rows):
    """Save a 5x4 visual sanity grid: 4 random samples from each of the 5 datasets."""
    rng = random.Random(SEED)
    by_source = {src: [] for src in ["iam", "kaggle_413k", "gnhk", "cvl"]}
    for r in all_rows:
        if r["split"] == "train" and r["source"] in by_source:
            by_source[r["source"]].append(r)

    emnist_ds = EMNIST(root=str(EMNIST_DIR), split="byclass", train=True, download=False)
    emnist_chars = string.digits + string.ascii_uppercase + string.ascii_lowercase

    fig, axes = plt.subplots(5, 4, figsize=(14, 11))
    row_titles = [
        ("iam", "IAM Words"),
        ("kaggle_413k", "Kaggle 413k"),
        ("gnhk", "GNHK (Phone Photos)"),
        ("cvl", "CVL v1.1"),
    ]

    for row_idx, (src_key, title) in enumerate(row_titles):
        samples = rng.sample(by_source[src_key], min(4, len(by_source[src_key])))
        for col_idx in range(4):
            ax = axes[row_idx, col_idx]
            if col_idx < len(samples):
                s = samples[col_idx]
                img = cv2.imread(s["image_path"], cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    ax.imshow(img, cmap="gray")
                ax.set_title(f"{title}: '{s['label']}'", fontsize=9)
            ax.axis("off")

    # Row 5: EMNIST ByClass (transposed upright + inverted to black ink on white paper)
    for col_idx in range(4):
        ax = axes[4, col_idx]
        idx = rng.randint(0, len(emnist_ds) - 1)
        pil_img, target = emnist_ds[idx]
        arr = np.array(pil_img, dtype=np.uint8).T
        arr = 255 - arr  # black ink on white paper to match word datasets
        ax.imshow(arr, cmap="gray")
        ax.set_title(f"EMNIST ByClass: '{emnist_chars[target]}'", fontsize=9)
        ax.axis("off")

    plt.suptitle("5-Dataset Super-Mix — Visual Sanity Check (All Domains)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_GRID, dpi=150)
    plt.close()


def main():
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    iam_rows = load_existing_manifest(IAM_CSV, "iam")
    print(f"IAM Words   -> kept: {len(iam_rows):,}")

    gnhk_rows = load_existing_manifest(GNHK_CSV, "gnhk")
    print(f"GNHK Photos -> kept: {len(gnhk_rows):,}")

    kaggle_rows = load_kaggle_413k()
    cvl_rows = load_cvl()

    all_rows = iam_rows + kaggle_rows + gnhk_rows + cvl_rows

    # Build unified character vocabulary (index 0 reserved for CTC <blank>)
    chars = set(string.digits + string.ascii_uppercase + string.ascii_lowercase)
    for r in all_rows:
        chars.update(r["label"])
    sorted_chars = sorted(chars)
    char_to_idx = {ch: idx + 1 for idx, ch in enumerate(sorted_chars)}

    with open(OUT_VOCAB, "w", encoding="utf-8") as f:
        json.dump(
            {
                "blank_idx": 0,
                "chars": sorted_chars,
                "char_to_idx": char_to_idx,
            },
            f,
            indent=2,
        )

    with open(OUT_MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label", "source", "split"])
        writer.writeheader()
        writer.writerows(all_rows)

    # Print clean breakdown table
    counts = Counter((r["source"], r["split"]) for r in all_rows)
    print("\n=== Unified 5-Dataset Super-Mix Summary ===")
    print(f"{'Dataset':<14} {'Train':>10} {'Val':>10} {'Test':>10} {'Total':>10}")
    print("-" * 58)
    for src in ["iam", "kaggle_413k", "gnhk", "cvl"]:
        tr, va, te = counts[(src, "train")], counts[(src, "val")], counts[(src, "test")]
        print(f"{src:<14} {tr:>10,} {va:>10,} {te:>10,} {tr + va + te:>10,}")
    print(f"{'emnist_byclass':<14} {'697,932':>10} {'(in-mem)':>10} {'116,323':>10} {'814,255':>10}")
    print("-" * 58)
    print(f"Word-image manifest rows : {len(all_rows):,} -> {OUT_MANIFEST}")
    print(f"Unified vocabulary size  : {len(sorted_chars)} chars + <blank> -> {OUT_VOCAB}")

    save_super_sample_grid(all_rows)
    print(f"Saved 5-domain visual check -> {OUT_GRID}")


if __name__ == "__main__":
    main()