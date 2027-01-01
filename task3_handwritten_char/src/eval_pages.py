import argparse
import json
import re
from pathlib import Path

import cv2



from page_ocr import HAS_WORDFREQ, load_any_ocr_model
from page_ocr_v2 import run_page_ocr

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def edit_distance(seq1, seq2) -> int:
    """Standard Levenshtein distance for character or word sequences."""
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        a = seq1[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a == seq2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def normalize_text(text: str, lower: bool = False) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower() if lower else text


def compute_metrics(gt: str, pred: str, lower: bool = False) -> dict:
    gt_n = normalize_text(gt, lower=lower)
    pr_n = normalize_text(pred, lower=lower)

    char_edits = edit_distance(gt_n, pr_n)
    char_len = max(1, len(gt_n))

    gt_words = gt_n.split()
    pr_words = pr_n.split()
    word_edits = edit_distance(gt_words, pr_words)
    word_len = max(1, len(gt_words))

    return {
        "char_edits": char_edits,
        "char_len": len(gt_n),
        "cer": char_edits / char_len,
        "word_edits": word_edits,
        "word_len": len(gt_words),
        "wer": word_edits / word_len,
    }


def main():
    parser = argparse.ArgumentParser(description="End-to-End Real-Page OCR Benchmark (CER & WER)")
    parser.add_argument("--dir", default="data/real_pages", help="Folder with paired image + .txt ground truth")
    parser.add_argument("--ckpt", default="outputs/crnn_model_v3.pt")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--save-json", default="outputs/real_pages_eval.json")
    parser.add_argument("--save-vis-dir", default="outputs/real_pages_vis")
    args = parser.parse_args()

    eval_dir = Path(args.dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    pairs = []
    for p in sorted(eval_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            gt_path = p.with_suffix(".txt")
            if gt_path.exists():
                pairs.append((p, gt_path))
            else:
                print(f"[Skip] Missing ground-truth file: {gt_path.name}")

    if not pairs:
        print(f"No image + .txt pairs found in '{eval_dir.resolve()}'.")
        print("Add e.g. 'test.jpeg' and 'test.txt' (containing the exact handwritten text), then re-run.")
        return

    model, idx_to_char, device, is_v3, img_hw = load_any_ocr_model(ckpt_path=args.ckpt)
    vis_dir = Path(args.save_vis_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)

    tot_raw = {"char_edits": 0, "char_len": 0, "word_edits": 0, "word_len": 0}
    tot_lex = {"char_edits": 0, "char_len": 0, "word_edits": 0, "word_len": 0}
    tot_lex_ci = {"char_edits": 0, "char_len": 0, "word_edits": 0, "word_len": 0}

    results = []
    print(f"\nEvaluating {len(pairs)} real page(s) using {args.ckpt} (beam={args.beam_width})\n")
    print(f"{'Image':<22} | {'Raw CER':>8} | {'Lex CER':>8} | {'Raw WER':>8} | {'Lex WER':>8} | {'CI WER':>8}")
    print("-" * 78)

    for img_path, gt_path in pairs:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[Skip] Unreadable image: {img_path.name}")
            continue

        gt_text = gt_path.read_text(encoding="utf-8-sig").strip()
        final_text, raw_text, vis, details = run_page_ocr(
            bgr,
            model,
            idx_to_char,
            device,
            is_v3,
            img_hw,
            beam_width=args.beam_width,
            use_lexicon=HAS_WORDFREQ,
        )

        cv2.imwrite(str(vis_dir / f"{img_path.stem}_vis.png"), vis)

        m_raw = compute_metrics(gt_text, raw_text, lower=False)
        m_lex = compute_metrics(gt_text, final_text, lower=False)
        m_lex_ci = compute_metrics(gt_text, final_text, lower=True)

        for k in ("char_edits", "char_len", "word_edits", "word_len"):
            tot_raw[k] += m_raw[k]
            tot_lex[k] += m_lex[k]
            tot_lex_ci[k] += m_lex_ci[k]

        print(
            f"{img_path.name:<22} | {m_raw['cer']*100:>7.2f}% | {m_lex['cer']*100:>7.2f}% | "
            f"{m_raw['wer']*100:>7.2f}% | {m_lex['wer']*100:>7.2f}% | {m_lex_ci['wer']*100:>7.2f}%"
        )

        results.append({
            "image": img_path.name,
            "gt": normalize_text(gt_text),
            "raw_pred": normalize_text(raw_text),
            "lex_pred": normalize_text(final_text),
            "words_detected": len(details),
            "words_rescored": sum(1 for d in details if d["rescored"]),
            "raw_cer": round(m_raw["cer"] * 100, 2),
            "lex_cer": round(m_lex["cer"] * 100, 2),
            "raw_wer": round(m_raw["wer"] * 100, 2),
            "lex_wer": round(m_lex["wer"] * 100, 2),
            "lex_ci_wer": round(m_lex_ci["wer"] * 100, 2),
        })

    if not results:
        return

    ov_raw_cer = tot_raw["char_edits"] / max(1, tot_raw["char_len"]) * 100
    ov_lex_cer = tot_lex["char_edits"] / max(1, tot_lex["char_len"]) * 100
    ov_raw_wer = tot_raw["word_edits"] / max(1, tot_raw["word_len"]) * 100
    ov_lex_wer = tot_lex["word_edits"] / max(1, tot_lex["word_len"]) * 100
    ov_ci_wer = tot_lex_ci["word_edits"] / max(1, tot_lex_ci["word_len"]) * 100

    print("-" * 78)
    print(
        f"{'OVERALL (micro)':<22} | {ov_raw_cer:>7.2f}% | {ov_lex_cer:>7.2f}% | "
        f"{ov_raw_wer:>7.2f}% | {ov_lex_wer:>7.2f}% | {ov_ci_wer:>7.2f}%"
    )

    print("\n--- Side-by-Side Comparison ---")
    for r in results:
        print(f"\n[{r['image']}]")
        print(f"  GT  : {r['gt']}")
        print(f"  RAW : {r['raw_pred']}")
        print(f"  LEX : {r['lex_pred']}")

    report = {
        "ckpt": args.ckpt,
        "num_pages": len(results),
        "overall": {
            "raw_cer_pct": round(ov_raw_cer, 2),
            "lex_cer_pct": round(ov_lex_cer, 2),
            "raw_wer_pct": round(ov_raw_wer, 2),
            "lex_wer_pct": round(ov_lex_wer, 2),
            "lex_case_insensitive_wer_pct": round(ov_ci_wer, 2),
        },
        "pages": results,
    }
    Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved JSON report -> {args.save_json}")
    print(f"Saved visuals     -> {vis_dir}")


if __name__ == "__main__":
    main()