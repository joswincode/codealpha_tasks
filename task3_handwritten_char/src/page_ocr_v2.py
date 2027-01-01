"""
page_ocr.py with component-based line grouping. page_ocr.py stays untouched, so you can A/B them.
Put this file and line_grouping.py in src/, then:
    python src/page_ocr_v2.py --image photo.jpg --no-lexicon
"""
import argparse

import cv2
import numpy as np

import line_grouping as lg
from page_ocr import clean_page_image, load_any_ocr_model, recognize_word_crop, remove_border_artifacts


def run_page_ocr(bgr_img, model, idx_to_char, device, is_v3, img_hw, beam_width=10, use_lexicon=True, gap_scale=1.0):
    """Same arguments and return values as page_ocr.run_page_ocr."""
    gray, _ = clean_page_image(bgr_img)
    ink = lg.binarise(gray)  # keeps faint pencil strokes whole
    angle = lg.estimate_skew(ink)
    if abs(angle) >= 0.5:
        gray, ink = lg.rotate(gray, angle, 255), lg.rotate(ink, angle, 0)
        ink = np.where(ink > 127, 255, 0).astype(np.uint8)
    ink = remove_border_artifacts(lg.remove_ruled_lines(ink))
    lines, owner = lg.segment(ink, gap_scale)

    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    final_lines, raw_lines, details = [], [], []
    for n, line in enumerate(lines, 1):
        line_final, line_raw = [], []
        for box in line["boxes"]:
            x, y, w, h = box
            if np.percentile(gray[y:y + h, x:x + w], 2) > 210:  # faint shadow or fold
                continue
            crop = lg.word_crop(gray, owner, line, box)
            text, raw, conf, changed = recognize_word_crop(
                crop, model, idx_to_char, device, is_v3, img_hw,
                beam_width=beam_width, use_lexicon=use_lexicon)
            if text:
                line_final.append(text)
            if raw:
                line_raw.append(raw)
            details.append({"line": n, "box": box, "raw": raw, "text": text,
                            "conf": conf, "rescored": changed})
            color = (200, 120, 0) if changed else (0, 180, 0)
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            cv2.putText(vis, f"{n}:{text}", (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, 2, cv2.LINE_AA)
        # Junk rows (edges, marks) read as lone symbols: keep a row only if some token has 2+ letters/digits
        if any(sum(c.isalnum() for c in t) >= 2 for t in line_raw):
            final_lines.append(" ".join(line_final))
            raw_lines.append(" ".join(line_raw))
    return "\n".join(final_lines), "\n".join(raw_lines), vis, details


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--ckpt", default="outputs/crnn_model_v3.pt")
    p.add_argument("--beam-width", type=int, default=10)
    p.add_argument("--no-lexicon", action="store_true")
    p.add_argument("--save-vis", default="outputs/page_ocr_v2_vis.png")
    p.add_argument("--gap-scale", type=float, default=1.0, help="below 1 splits words more readily")
    a = p.parse_args()

    bgr = cv2.imread(a.image)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {a.image}")
    model, idx_to_char, device, is_v3, img_hw = load_any_ocr_model(ckpt_path=a.ckpt)
    final, raw, vis, details = run_page_ocr(
        bgr, model, idx_to_char, device, is_v3, img_hw, a.beam_width, not a.no_lexicon, a.gap_scale)
    cv2.imwrite(a.save_vis, vis)
    print(f"Words: {len(details)} | boxes saved to {a.save_vis}\n")
    print(raw if a.no_lexicon else final)


if __name__ == "__main__":
    main()
