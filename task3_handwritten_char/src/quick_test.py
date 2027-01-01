import argparse
import os
import sys
from pathlib import Path

import cv2

from page_ocr import HAS_WORDFREQ, load_any_ocr_model, run_page_ocr

from page_ocr import load_any_ocr_model
from page_ocr_v2 import run_page_ocr

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(folder: Path, run_all: bool = False) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    imgs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    # Sort newest first so dropping a new photo always runs it automatically
    imgs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    if not imgs:
        return []
    return imgs if run_all else [imgs[0]]


def main():
    parser = argparse.ArgumentParser(description="One-line drop-folder OCR tester")
    parser.add_argument("--dir", default="test_drop", help="Folder to drop test images into")
    parser.add_argument("--all", action="store_true", help="Run on ALL images in test_drop/ instead of just the newest")
    parser.add_argument("--ckpt", default="outputs/crnn_model_v3.pt")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--no-lexicon", action="store_true")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the annotated image window")
    args = parser.parse_args()

    drop_dir = Path(args.dir)
    images = find_images(drop_dir, run_all=args.all)

    if not images:
        print(f"Created/checked '{drop_dir.resolve()}' — no images found yet.")
        print("Drop any .jpg, .jpeg, or .png photo into 'test_drop/' and run:  python src/quick_test.py")
        sys.exit(0)

    use_lexicon = (not args.no_lexicon) and HAS_WORDFREQ
    model, idx_to_char, device, is_v3, img_hw = load_any_ocr_model(ckpt_path=args.ckpt)

    out_dir = Path("outputs/quick_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    last_vis = None
    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[Skip] Could not decode: {img_path.name}")
            continue

        final_text, raw_text, vis, details = run_page_ocr(
            bgr, model, idx_to_char, device, is_v3, img_hw,
            beam_width=args.beam_width, use_lexicon=use_lexicon,
        )

        vis_path = out_dir / f"{img_path.stem}_vis.png"
        cv2.imwrite(str(vis_path), vis)
        last_vis = vis_path

        rescored_n = sum(1 for d in details if d["rescored"])
        print("=" * 55)
        print(f"Image      : {img_path.name}")
        print(f"Words Found: {len(details)} | Dictionary Corrected: {rescored_n}")
        print(f"Saved Vis  : {vis_path}")
        print("-" * 55)
        print("Raw CTC    :", raw_text or "(none)")
        if use_lexicon:
            print("Corrected  :", final_text or "(none)")

    # Auto-open the annotated image in Windows Photos
    if last_vis and (not args.no_open) and os.name == "nt":
        os.startfile(str(last_vis.resolve()))


if __name__ == "__main__":
    main()