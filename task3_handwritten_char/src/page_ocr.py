import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import IMG_H as V2_H, IMG_W as V2_W, normalize_photo_lighting, resize_and_pad
from dataset_v3 import IMG_H as V3_H, IMG_W as V3_W, flatten_illumination, resize_and_pad_v3
from model import CRNN, ctc_greedy_decode
from model_v3 import CRNNv3

try:
    from wordfreq import zipf_frequency
    HAS_WORDFREQ = True
except ImportError:
    HAS_WORDFREQ = False

try:
    from spellchecker import SpellChecker
    _SPELL = SpellChecker(distance=2)
    HAS_SPELLCHECK = True
except ImportError:
    _SPELL = None
    HAS_SPELLCHECK = False

NEG_INF = -1e9


def log_add(a: float, b: float) -> float:
    if a <= NEG_INF / 2:
        return b
    if b <= NEG_INF / 2:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_prefix_beam_search_topk(
    log_probs_2d: torch.Tensor,
    idx_to_char: dict,
    beam_width: int = 10,
    top_k: int = 8,
) -> list[tuple[str, float]]:
    """Return top-N (text, ctc_log_prob) candidates for one word: log_probs_2d shape (T, C)."""
    T, C = log_probs_2d.shape
    lp = log_probs_2d.float().cpu()
    top_vals, top_idxs = torch.topk(lp, k=min(top_k, C), dim=-1)
    top_vals = top_vals.tolist()
    top_idxs = top_idxs.tolist()
    blank_lps = lp[:, 0].tolist()

    beams = {(): (0.0, NEG_INF)}

    for t in range(T):
        blank_p = blank_lps[t]
        if blank_p > -0.005:
            beams = {
                prefix: (log_add(pb + blank_p, pnb + blank_p), NEG_INF)
                for prefix, (pb, pnb) in beams.items()
            }
            continue

        next_beams = defaultdict(lambda: [NEG_INF, NEG_INF])
        vals_t = top_vals[t]
        idxs_t = top_idxs[t]

        for prefix, (pb, pnb) in beams.items():
            nb = next_beams[prefix]
            nb[0] = log_add(nb[0], pb + blank_p)
            nb[0] = log_add(nb[0], pnb + blank_p)

            last_c = prefix[-1] if prefix else None
            for p_c, c in zip(vals_t, idxs_t):
                if c == 0:
                    continue
                if c == last_c:
                    nb[1] = log_add(nb[1], pnb + p_c)
                    new_p = prefix + (c,)
                    nb_new = next_beams[new_p]
                    nb_new[1] = log_add(nb_new[1], pb + p_c)
                else:
                    new_p = prefix + (c,)
                    nb_new = next_beams[new_p]
                    nb_new[1] = log_add(nb_new[1], pb + p_c)
                    nb_new[1] = log_add(nb_new[1], pnb + p_c)

        ranked = sorted(
            next_beams.items(),
            key=lambda kv: log_add(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beams = {k: (v[0], v[1]) for k, v in ranked}

    ranked_final = sorted(
        beams.items(),
        key=lambda kv: log_add(kv[1][0], kv[1][1]),
        reverse=True,
    )
    return [
        ("".join(idx_to_char.get(i, "") for i in prefix), log_add(pb, pnb))
        for prefix, (pb, pnb) in ranked_final
    ]


def _lm_log_score(word: str) -> tuple[float, bool]:
    """Return (lm_log_score, is_known_word) using Zipf frequency."""
    low = word.lower()
    z = zipf_frequency(low, "en")
    min_z = 3.2 if len(low) <= 4 else 2.0
    if z >= min_z:
        return (z - 7.5) * 1.5, True
    return -11.0, False


def _match_casing(candidate: str, reference: str) -> str:
    if reference.isupper():
        return candidate.upper()
    if reference.istitle():
        return candidate.capitalize()
    return candidate


def _split_punct(token: str) -> tuple[str, str, str]:
    """Split leading/trailing punctuation (e.g. 'wosk?' -> ('', 'wosk', '?'))."""
    start, end = 0, len(token)
    while start < end and not token[start].isalnum():
        start += 1
    while end > start and not token[end - 1].isalnum():
        end -= 1
    return token[:start], token[start:end], token[end:]


def rescore_beams_with_lexicon(
    candidates: list[tuple[str, float]],
    conf: float,
    alpha: float = 0.45,
    max_ctc_gap: float = 2.5,
    min_margin: float = 0.5,
) -> tuple[str, str, bool]:
    """
    2-Stage Offline Dictionary Correction (punctuation-aware):
      Stage 1: Rescore top-K CTC beams using wordfreq.
      Stage 2: If still not a real English word, run edit-distance spellcheck fallback.
    Returns (final_text, raw_text, was_changed).
    """
    if not candidates:
        return "", "", False

    raw_text, raw_ctc = candidates[0]
    if not HAS_WORDFREQ:
        return raw_text, raw_text, False

    pre, raw_core, suf = _split_punct(raw_text)
    if len(raw_core) < 3 or not raw_core.isalpha():
        return raw_text, raw_text, False

    raw_lm, raw_known = _lm_log_score(raw_core)
    if raw_known and conf >= 0.92:
        return raw_text, raw_text, False

    # Stage 1: Top-K CTC Beam Rescoring
    raw_total = raw_ctc + alpha * raw_lm
    best_core = raw_core
    best_total = raw_total
    best_known = raw_known

    for cand_text, cand_ctc in candidates[1:]:
        _, cand_core, _ = _split_punct(cand_text)
        if len(cand_core) < 3 or not cand_core.isalpha():
            continue
        if (raw_ctc - cand_ctc) > max_ctc_gap:
            continue
        cand_lm, cand_known = _lm_log_score(cand_core)
        if not cand_known:
            continue
        cand_total = cand_ctc + alpha * cand_lm
        if cand_total > best_total + min_margin:
            best_total = cand_total
            best_core = _match_casing(cand_core, raw_core)
            best_known = True

    # Stage 2: Offline Edit-Distance Spellcheck Fallback
    if (not best_known) and HAS_SPELLCHECK and (conf < 0.94):
        low = best_core.lower()
        cands = _SPELL.edit_distance_1(low) if (best_core.istitle() or best_core.isupper()) else _SPELL.candidates(low)
        if cands:
            valid = [w for w in cands if w.isalpha() and zipf_frequency(w, "en") >= 3.2]
            if valid:
                pick = max(valid, key=lambda w: zipf_frequency(w, "en") - 0.5 * abs(len(w) - len(low)))
                best_core = _match_casing(pick, raw_core)

    final_text = f"{pre}{best_core}{suf}"
    return final_text, raw_text, (final_text != raw_text)


def load_any_ocr_model(ckpt_path: str = "outputs/crnn_model_v3.pt", vocab_path: str = "outputs/vocab.json", device=None):
    """Automatically loads either CRNN v2 (64x256) or CRNN v3 (64x384)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    chars = ckpt["chars"] if "chars" in ckpt else json.loads(Path(vocab_path).read_text(encoding="utf-8"))["chars"]
    idx_to_char = {i + 1: ch for i, ch in enumerate(chars)}

    is_v3 = ckpt.get("model_type") == "crnn_v3" or "stn.identity" in ckpt["state_dict"]
    if is_v3:
        model = CRNNv3(num_classes=len(chars) + 1).to(device)
        img_h, img_w = ckpt.get("img_h", V3_H), ckpt.get("img_w", V3_W)
    else:
        model = CRNN(num_classes=len(chars) + 1).to(device)
        img_h, img_w = V2_H, V2_W

    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, idx_to_char, device, is_v3, (img_h, img_w)


def remove_notebook_lines(binary_ink: np.ndarray) -> np.ndarray:
    """Erase horizontal ruled lines & vertical margin lines while reconnecting letter tails (y, p, g)."""
    h, w = binary_ink.shape[:2]
    cleaned = binary_ink.copy()

    # Detect long horizontal ruled lines (>= 35% of page width, within +-6 deg)
    h_lines = cv2.HoughLinesP(
        cleaned, 1, np.pi / 180.0, threshold=80,
        minLineLength=max(120, int(w * 0.35)), maxLineGap=40,
    )
    if h_lines is not None:
        for x1, y1, x2, y2 in h_lines.reshape(-1, 4):
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if dx > dy * 9:  # near-horizontal
                cv2.line(cleaned, (x1, y1), (x2, y2), 0, thickness=3)

    # Detect long vertical margin lines (>= 40% of page height, within +-6 deg)
    v_lines = cv2.HoughLinesP(
        cleaned, 1, np.pi / 180.0, threshold=80,
        minLineLength=max(120, int(h * 0.40)), maxLineGap=30,
    )
    if v_lines is not None:
        for x1, y1, x2, y2 in v_lines.reshape(-1, 4):
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if dy > dx * 9:  # near-vertical
                cv2.line(cleaned, (x1, y1), (x2, y2), 0, thickness=3)

    # Bridge vertical pen strokes (y, p, g, q) back across the 3px erased ruled line
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((7, 2), np.uint8))
    return cleaned


def remove_border_artifacts(binary_ink: np.ndarray) -> np.ndarray:
    """Remove dark table edges, corner shadows, and thin strips touching the image border."""
    h, w = binary_ink.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_ink, connectivity=8)
    cleaned = binary_ink.copy()

    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        touches_border = (x <= 2) or (y <= 2) or (x + bw >= w - 2) or (y + bh >= h - 2)
        if not touches_border:
            continue
        # Never delete a huge region that spans across the page (protects words near lines)
        if bw > w * 0.35 and bh > 25:
            continue

        fill_ratio = area / max(1, bw * bh)
        aspect = max(bw / max(1, bh), bh / max(1, bw))
        is_tiny = (bw < 30 and bh < 30) or area < 150
        is_edge_wedge_or_strip = (fill_ratio > 0.35) or (fill_ratio < 0.12) or (aspect > 3.0)

        if is_tiny or is_edge_wedge_or_strip:
            cleaned[labels == lbl] = 0

    return cleaned


def clean_page_image(bgr_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten shadows and return (cleaned_gray, binary_ink_mask)."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY) if bgr_img.ndim == 3 else bgr_img.copy()

    h, w = gray.shape[:2]
    k = max(31, (min(h, w) // 12) | 1)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    flat = np.clip((gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0, 0, 255).astype(np.uint8)

    binary = cv2.adaptiveThreshold(
        flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blockSize=31, C=15
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return flat, binary


def deskew_page(flat_gray: np.ndarray, binary_ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Straighten tilted notebook/phone photos (up to +-12 deg) using Hough lines + minAreaRect fallback."""
    h, w = flat_gray.shape[:2]
    angle = 0.0

    # 1. Prefer long near-horizontal lines (e.g. notebook ruled lines)
    lines = cv2.HoughLinesP(
        binary_ink, 1, np.pi / 180.0, threshold=100,
        minLineLength=max(80, int(w * 0.25)), maxLineGap=20,
    )
    if lines is not None:
        h_angles = []
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) > abs(dy) * 2:
                ang = float(np.degrees(np.arctan2(dy, dx)))
                if abs(ang) <= 12.0:
                    h_angles.append(ang)
        if h_angles:
            angle = float(np.median(h_angles))

    # 2. Fallback for plain paper without ruled lines
    if abs(angle) < 0.3:
        coords = np.column_stack(np.where(binary_ink > 0))
        if len(coords) >= 200:
            a = cv2.minAreaRect(coords)[-1]
            a = -(90 + a) if a < -45 else -a
            if 0.5 <= abs(a) <= 12.0:
                angle = float(a)

    if abs(angle) < 0.5 or abs(angle) > 12.0:
        return flat_gray, binary_ink

    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rot_gray = cv2.warpAffine(flat_gray, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    rot_bin = cv2.warpAffine(binary_ink, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rot_gray, rot_bin


def deskew_word_crop(crop_gray: np.ndarray, crop_bin: np.ndarray) -> np.ndarray:
    """Straighten steeply tilted single words (up to +-35 deg) using ink PCA."""
    h, w = crop_gray.shape[:2]
    if w < h * 1.35:
        return crop_gray

    ys, xs = np.where(crop_bin > 0)
    if len(xs) < 80:
        return crop_gray

    pts = np.column_stack([xs, ys]).astype(np.float32)
    _, eigenvectors = cv2.PCACompute(pts, mean=None)
    vx, vy = float(eigenvectors[0, 0]), float(eigenvectors[0, 1])
    if vx < 0:
        vx, vy = -vx, -vy

    angle = float(np.degrees(np.arctan2(vy, vx)))
    if abs(angle) < 2.5 or abs(angle) > 35.0:
        return crop_gray

    rad = np.radians(abs(angle))
    new_w = int(np.ceil(w * np.cos(rad) + h * np.sin(rad)))
    new_h = int(np.ceil(h * np.cos(rad) + w * np.sin(rad)))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    M[0, 2] += (new_w - w) / 2.0
    M[1, 2] += (new_h - h) / 2.0

    rot_gray = cv2.warpAffine(crop_gray, M, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    rot_bin = cv2.warpAffine(crop_bin, M, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    rys, rxs = np.where(rot_bin > 0)
    if len(rxs) == 0:
        return crop_gray
    x1, x2 = max(0, int(rxs.min()) - 4), min(new_w, int(rxs.max()) + 5)
    y1, y2 = max(0, int(rys.min()) - 4), min(new_h, int(rys.max()) + 5)
    return rot_gray[y1:y2, x1:x2]


def segment_lines_and_words(binary_ink: np.ndarray) -> list[list[tuple[int, int, int, int]]]:
    """
    Returns a list of lines; each line is a left-to-right list of (x, y, w, h) word boxes.
    Scales dilation & filtering to median character height so multi-line pages never collapse.
    """
    h, w = binary_ink.shape[:2]

    # Estimate typical character height from connected components
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary_ink, connectivity=8)
    char_hs = [
        int(stats[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, len(stats))
        if 8 <= stats[i, cv2.CC_STAT_HEIGHT] <= h * 0.25 and stats[i, cv2.CC_STAT_AREA] >= 20
    ]
    med_h = int(np.median(char_hs)) if char_hs else max(18, int(h * 0.04))

    # 1. Horizontal ink projection to find text lines
    row_proj = np.sum(binary_ink > 0, axis=1)
    thresh = max(3, int(w * 0.005))
    in_line = False
    line_spans = []
    start_y = 0

    for y, val in enumerate(row_proj):
        if val >= thresh and not in_line:
            in_line = True
            start_y = y
        elif val < thresh and in_line:
            in_line = False
            if y - start_y >= max(10, int(med_h * 0.5)):
                line_spans.append((start_y, y))
    if in_line and (h - start_y) >= max(10, int(med_h * 0.5)):
        line_spans.append((start_y, h))

    if not line_spans:
        line_spans = [(0, h)]

    # Merge spans separated by a tiny gap (e.g. a 3px erased ruled line or floating i-dots)
    merged_spans = [line_spans[0]]
    max_gap = max(10, int(med_h * 0.45))
    for sy, ey in line_spans[1:]:
        prev_sy, prev_ey = merged_spans[-1]
        if (sy - prev_ey) <= max_gap:
            merged_spans[-1] = (prev_sy, ey)
        else:
            merged_spans.append((sy, ey))
    line_spans = merged_spans

    # 2. Extract all word boxes across spans
    all_boxes = []
    for y1, y2 in line_spans:
        pad_y = max(4, int(med_h * 0.25))
        ly1, ly2 = max(0, y1 - pad_y), min(h, y2 + pad_y)
        line_strip = binary_ink[ly1:ly2, :]

        dil_w = max(8, int(med_h * 0.58))
        dil_h = max(3, int(med_h * 0.25))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (dil_w, dil_h))
        merged = cv2.dilate(line_strip, kernel, iterations=1)

        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_bh = max(10, int(med_h * 0.45))
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 8 or bh < min_bh:
                continue
            all_boxes.append((x, ly1 + y, bw, bh))

    # Drop tiny detached strokes nested inside a larger word box
    filtered = []
    for i, (x1, y1_b, w1, h1) in enumerate(all_boxes):
        area1 = max(1, w1 * h1)
        is_nested = False
        for j, (x2, y2_b, w2, h2) in enumerate(all_boxes):
            if i == j or (w2 * h2) <= area1:
                continue
            ix = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            iy = max(0, min(y1_b + h1, y2_b + h2) - max(y1_b, y2_b))
            if (ix * iy) / area1 > 0.60:
                is_nested = True
                break
        if not is_nested:
            filtered.append((x1, y1_b, w1, h1))

    if not filtered:
        return []

    # 3. Cluster boxes into reading-order lines by vertical center (prevents Line 1 & 2 interleaving)
    filtered.sort(key=lambda b: b[1] + b[3] * 0.5)
    line_tol = max(14, int(med_h * 0.75))
    lines_boxes = [[filtered[0]]]
    line_cys = [filtered[0][1] + filtered[0][3] * 0.5]

    for box in filtered[1:]:
        cy = box[1] + box[3] * 0.5
        if abs(cy - line_cys[-1]) <= line_tol:
            lines_boxes[-1].append(box)
            line_cys[-1] = float(np.mean([b[1] + b[3] * 0.5 for b in lines_boxes[-1]]))
        else:
            lines_boxes.append([box])
            line_cys.append(cy)

    # Sort each line left-to-right by x
    for line in lines_boxes:
        line.sort(key=lambda b: b[0])

    return lines_boxes


@torch.inference_mode()
def recognize_word_crop(
    crop_gray: np.ndarray,
    model,
    idx_to_char: dict,
    device: torch.device,
    is_v3: bool,
    img_hw: tuple[int, int],
    beam_width: int = 10,
    use_lexicon: bool = True,
) -> tuple[str, str, float, bool]:
    pad = 6
    img = cv2.copyMakeBorder(crop_gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    img = flatten_illumination(img) if is_v3 else normalize_photo_lighting(img)
    img = resize_and_pad_v3(img, img_hw[0], img_hw[1]) if is_v3 else resize_and_pad(img, img_hw[0], img_hw[1])

    tensor = torch.from_numpy((img.astype(np.float32) / 127.5) - 1.0).unsqueeze(0).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        log_probs = model(tensor)

    conf = float(log_probs.exp().max(dim=2).values.squeeze(1).mean().item())

    if beam_width > 1:
        candidates = ctc_prefix_beam_search_topk(log_probs[:, 0, :], idx_to_char, beam_width=beam_width)
        if use_lexicon:
            final_text, raw_text, changed = rescore_beams_with_lexicon(candidates, conf=conf)
        else:
            raw_text = candidates[0][0] if candidates else ""
            final_text, changed = raw_text, False
    else:
        raw_text = ctc_greedy_decode(log_probs, idx_to_char)[0]
        final_text, changed = raw_text, False

    return final_text, raw_text, conf, changed


def run_page_ocr(
    bgr_img: np.ndarray,
    model,
    idx_to_char: dict,
    device: torch.device,
    is_v3: bool,
    img_hw: tuple[int, int],
    beam_width: int = 10,
    use_lexicon: bool = True,
) -> tuple[str, str, np.ndarray, list[dict]]:
    """Full-page OCR: returns (final_text, raw_text, annotated_bgr_image, word_details)."""
    flat_gray, binary_ink = clean_page_image(bgr_img)
    flat_gray, binary_ink = deskew_page(flat_gray, binary_ink)
    binary_ink = remove_notebook_lines(binary_ink)
    binary_ink = remove_border_artifacts(binary_ink)
    lines_boxes = segment_lines_and_words(binary_ink)

    vis = cv2.cvtColor(flat_gray, cv2.COLOR_GRAY2BGR)
    final_lines, raw_lines = [], []
    details = []
    img_h_full, img_w_full = flat_gray.shape[:2]

    for line_idx, boxes in enumerate(lines_boxes, start=1):
        line_final, line_raw = [], []
        for x, y, bw, bh in boxes:
            crop_gray = flat_gray[y : y + bh, x : x + bw]
            crop_bin = binary_ink[y : y + bh, x : x + bw]

            # Drop faint shadows / paper folds (real pen ink has dark pixels well below 210)
            ink_darkness = float(np.percentile(crop_gray, 2))
            touches_border = (x <= 3) or (y <= 3) or (x + bw >= img_w_full - 3) or (y + bh >= img_h_full - 3)
            if ink_darkness > 210 or (touches_border and ink_darkness > 175):
                continue

            crop_gray = deskew_word_crop(crop_gray, crop_bin)

            final_text, raw_text, conf, changed = recognize_word_crop(
                crop_gray, model, idx_to_char, device, is_v3, img_hw,
                beam_width=beam_width, use_lexicon=use_lexicon,
            )
            # Drop tiny orphan i/j dots that got boxed on their own
            if bw < 22 and bh < 22 and raw_text.strip() in {".", ":", ",", "'", "-", "="}:
                continue
            if touches_border and raw_text.strip() in {"-", "_", ".", ",", "|", "/", "\\"}:
                continue

            if final_text:
                line_final.append(final_text)
            if raw_text:
                line_raw.append(raw_text)

            details.append({
                "line": line_idx,
                "box": (x, y, bw, bh),
                "raw": raw_text,
                "text": final_text,
                "conf": conf,
                "rescored": changed,
            })

            color = (200, 120, 0) if changed else (0, 180, 0)
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, 2)
            cv2.putText(
                vis, final_text, (x, max(16, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
            )
        if line_final:
            final_lines.append(" ".join(line_final))
        if line_raw:
            raw_lines.append(" ".join(line_raw))

    return "\n".join(final_lines), "\n".join(raw_lines), vis, details


def main():
    parser = argparse.ArgumentParser(description="Full-Page Handwriting OCR (Pure OpenCV + From-Scratch CRNN)")
    parser.add_argument("--image", required=True, help="Path to photo of a handwritten page")
    parser.add_argument("--ckpt", default="outputs/crnn_model_v3.pt", help="Checkpoint (v2 or v3)")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--no-lexicon", action="store_true", help="Disable statistical lexicon rescoring")
    parser.add_argument("--save-vis", default="outputs/page_ocr_vis.png", help="Where to save annotated box image")
    args = parser.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    use_lexicon = (not args.no_lexicon) and HAS_WORDFREQ
    if (not args.no_lexicon) and (not HAS_WORDFREQ):
        print("[Note] 'wordfreq' not installed -> running raw CTC beam search (run: pip install wordfreq)")

    model, idx_to_char, device, is_v3, img_hw = load_any_ocr_model(ckpt_path=args.ckpt)
    final_text, raw_text, vis, details = run_page_ocr(
        bgr, model, idx_to_char, device, is_v3, img_hw,
        beam_width=args.beam_width, use_lexicon=use_lexicon,
    )

    cv2.imwrite(args.save_vis, vis)
    rescored_n = sum(1 for d in details if d["rescored"])
    print(f"Model      : {'CRNN v3 (64x384)' if is_v3 else 'CRNN v2 (64x256)'} [{args.ckpt}]")
    print(f"Words Found: {len(details)} | Lexicon Rescored: {rescored_n}")
    print(f"Visual Proof Saved -> {args.save_vis}\n")
    print("=== Raw CTC Output ===")
    print(raw_text or "(no text detected)")
    if use_lexicon:
        print("\n=== Lexicon-Rescored Output ===")
        print(final_text or "(no text detected)")


if __name__ == "__main__":
    main()