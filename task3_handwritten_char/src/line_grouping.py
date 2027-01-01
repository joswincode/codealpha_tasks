"""
Line and word grouping from connected components (pure OpenCV + NumPy).
Input everywhere: `ink` = uint8 mask, 255 = pen, 0 = paper.

Steps: deskew -> erase ruled lines -> seed lines from normal-sized blobs ->
cut blobs that reach two lines -> attach dots/commas -> split words by gaps.
"""
import cv2
import numpy as np


# ---------- 0. Binarise ----------
def binarise(gray):
    """Keeps faint pencil: light pixels survive only if their stroke also has dark ones."""
    def threshold(c):
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 51, c)
    strong, weak = threshold(18), threshold(9)
    _, labels = cv2.connectedComponents(weak, connectivity=8)
    keep = np.unique(labels[strong > 0])
    return np.where(np.isin(labels, keep[keep > 0]), 255, 0).astype(np.uint8)


# ---------- 1. Skew ----------
def estimate_skew(ink, limit=12.0, step=0.5):
    """Try angles; the one giving the sharpest row profile wins. Returns degrees."""
    scale = min(1.0, 800.0 / max(ink.shape))
    small = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    best, best_score = 0.0, -1.0
    for a in np.arange(-limit, limit + step, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        rows = cv2.warpAffine(small, M, (w, h), flags=cv2.INTER_LINEAR).sum(axis=1, dtype=np.float64)
        score = float(np.sum(np.diff(rows) ** 2))
        if score > best_score:
            best, best_score = float(a), score
    return best


def rotate(img, angle, border):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=border)


# ---------- 2. Ruled lines ----------
def remove_ruled_lines(ink):
    """Erase long straight runs at any small tilt, then repair pen strokes ONLY where erased.

    Notebook lines in a phone photo are rarely level or parallel, so several angles are tried.
    """
    h, w = ink.shape
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
    thick = cv2.dilate(joined, np.ones((3, 1), np.uint8))
    long_run = np.ones((1, max(120, w // 10)), np.uint8)
    found = np.zeros_like(ink)
    for a in np.arange(-4.0, 4.5, 0.5):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        turned = cv2.warpAffine(thick, M, (w, h), flags=cv2.INTER_NEAREST)
        runs = cv2.morphologyEx(turned, cv2.MORPH_OPEN, long_run)
        back = cv2.warpAffine(runs, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        found = cv2.bitwise_or(found, back)
    v_thick = cv2.dilate(ink, np.ones((1, 3), np.uint8))
    v_run = np.ones((max(150, h // 4), 1), np.uint8)
    for a in np.arange(-4.0, 4.5, 0.5):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        turned = cv2.warpAffine(v_thick, M, (w, h), flags=cv2.INTER_NEAREST)
        runs = cv2.morphologyEx(turned, cv2.MORPH_OPEN, v_run)
        back = cv2.warpAffine(runs, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        found = cv2.bitwise_or(found, back)
    erase = cv2.bitwise_and(found, ink)
    cleaned = cv2.subtract(ink, erase)
    bridged = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    return cv2.bitwise_or(cleaned, cv2.bitwise_and(bridged, erase))


# ---------- 3. Lines ----------
def _centre(line, x):
    """Vertical centre of a line at position x (fitted through its blobs)."""
    pts = np.array(line["pts"])
    if len(pts) < 3 or np.ptp(pts[:, 0]) < 1:
        return float(np.median(pts[:, 1]))
    x = float(np.clip(x, pts[:, 0].min(), pts[:, 0].max()))
    degree = 2 if len(pts) >= 8 else 1  # degree 2 follows curved pages
    return float(np.polyval(np.polyfit(pts[:, 0], pts[:, 1], degree), x))


def _min_ink_seam(band):
    """Left-to-right path through the band that crosses the least ink. Returns row per column."""
    H, W = band.shape
    cost = band.astype(np.float32) * 100
    cost += np.abs(np.arange(H) - H / 2)[:, None] / max(H, 1)  # prefer the middle
    back = np.zeros((H, W), np.int8)
    for x in range(1, W):
        prev = cost[:, x - 1]
        options = np.stack([np.r_[np.inf, prev[:-1]], prev, np.r_[prev[1:], np.inf]])
        pick = options.argmin(axis=0)
        cost[:, x] += options[pick, np.arange(H)]
        back[:, x] = pick - 1
    path = np.empty(W, int)
    path[-1] = cost[:, -1].argmin()
    for x in range(W - 1, 0, -1):
        path[x - 1] = path[x] + back[path[x], x]
    return path


def group_lines(ink):
    """Return (owner, med_h, count). owner[y, x] = line number 1..count, top to bottom; 0 = none."""
    # Faint pencil breaks into fragments, so join tiny breaks before looking at shapes
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3)))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(joined, connectivity=8)
    owner = np.zeros(ink.shape, np.int32)
    big = sorted((stats[i, 3], stats[i, 4]) for i in range(1, n) if stats[i, 4] >= 20)
    if not big:
        return owner, 0, 0
    # area-weighted median: letters count for more than crumbs
    total = np.cumsum([area for _, area in big])
    med_h = float(big[int(np.searchsorted(total, total[-1] / 2))][0])
    edge = max(4, int(0.008 * ink.shape[1]))

    core, tall, small = [], [], []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 6 or (w < med_h / 2 and (x <= edge or x + w >= ink.shape[1] - edge)):
            continue  # crumbs, and streaks along the page edge
        if h > 1.5 * med_h:
            tall.append(i)
        elif h >= 0.3 * med_h and area >= 20:
            core.append(i)
        else:
            small.append(i)

    # Seed lines from normal blobs, left to right
    lines = []
    for i in sorted(core, key=lambda i: stats[i, 0]):
        cx, cy = cents[i]
        gaps = [abs(cy - _centre(l, cx)) for l in lines]
        if gaps and min(gaps) < 0.90 * med_h:
            line = lines[int(np.argmin(gaps))]
        else:
            line = {"pts": [], "ids": []}
            lines.append(line)
        line["pts"].append((cx, cy))
        line["ids"].append(i)

    # Fold stray fragments (detached ascender/descender pieces) into the real line beside them
    ink_of = lambda l: sum(stats[i, 4] for i in l["ids"])
    if len(lines) > 1:
        typical = float(np.percentile([ink_of(l) for l in lines], 75))
        for frag in sorted(lines, key=ink_of):
            if ink_of(frag) >= 0.25 * typical:
                continue
            fx, fy = np.median(np.array(frag["pts"]), axis=0)
            others = [l for l in lines if l is not frag and ink_of(l) >= 0.25 * typical]
            gaps = [abs(fy - _centre(l, fx)) for l in others]
            if gaps and min(gaps) < 1.3 * med_h:
                others[int(np.argmin(gaps))]["ids"] += frag["ids"]
                lines = [l for l in lines if l is not frag]

    # Tall blobs: either reach two or more lines (cut them) or belong to one
    cuts = []
    for i in tall:
        x, y, w, h, _ = stats[i]
        cx, cy = cents[i]
        hit = [l for l in lines
               if y + 0.2 * med_h < _centre(l, cx) < y + h - 0.2 * med_h]
        if len(hit) >= 2:
            cuts.append((i, hit))
            continue
        gaps = [abs(cy - _centre(l, cx)) for l in lines]
        if gaps and min(gaps) < 1.2 * med_h:
            lines[int(np.argmin(gaps))]["ids"].append(i)
        else:
            lines.append({"pts": [(cx, cy)], "ids": [i]})

    lines.sort(key=lambda l: _centre(l, ink.shape[1] / 2))
    for k, line in enumerate(lines, 1):
        owner[np.isin(labels, line["ids"])] = k

    for i, hit in cuts:
        x, y, w, h, _ = stats[i]
        mask = labels[y:y + h, x:x + w] == i
        hit = sorted(hit, key=lambda l: _centre(l, cents[i][0]))
        ids = [next(k for k, l in enumerate(lines, 1) if l is line) for line in hit]
        part = np.full(mask.shape, ids[0])
        for upper, lower, k in zip(hit, hit[1:], ids[1:]):
            cu, cl = _centre(upper, cents[i][0]) - y, _centre(lower, cents[i][0]) - y
            top = int(np.clip(cu + 0.2 * (cl - cu), 0, h - 2))
            bot = int(np.clip(cl - 0.2 * (cl - cu), top + 2, h))
            seam = _min_ink_seam(mask[top:bot]) + top
            part[np.arange(h)[:, None] >= seam[None, :]] = k
        owner[y:y + h, x:x + w][mask] = part[mask]

    # Dots, commas, hyphens join the line whose ink is nearest; they never start a line
    body = owner.copy()
    reach = int(1.2 * med_h)
    for i in small:
        x, y, w, h, _ = stats[i]
        top, left = max(0, y - reach), max(0, x - int(med_h))
        win = body[top:y + h + reach, left:x + w + int(med_h)]
        ys, xs = np.nonzero(win)
        if len(ys) == 0:
            continue
        dy = ys + top - (y + h / 2)
        dx = xs + left - (x + w / 2)
        # ink BELOW counts as closer, because i-dots float above their own letter
        dist = np.hypot(dx, np.where(dy > 0, dy * 0.7, dy))
        j = dist.argmin()
        if dist[j] <= reach:
            owner[y:y + h, x:x + w][labels[y:y + h, x:x + w] == i] = win[ys[j], xs[j]]
    owner[ink == 0] = 0
    return owner, med_h, len(lines)


# ---------- 4. Words ----------
def _body_band(mask):
    """True for pixels in the line's x-height zone, so long tails (y, j, g) are ignored."""
    ys, xs = np.nonzero(mask)
    slope = np.polyfit(xs, ys, 1)[0] if np.ptp(xs) > 0 else 0.0
    level = np.round(ys - slope * xs).astype(int)
    profile = np.bincount(level - level.min()).astype(float)
    profile = np.convolve(profile, np.ones(5) / 5, mode="same")
    peak = lo = hi = int(profile.argmax())
    while lo > 0 and profile[lo - 1] >= 0.35 * profile[peak]:
        lo -= 1
    while hi < len(profile) - 1 and profile[hi + 1] >= 0.35 * profile[peak]:
        hi += 1
    inside = (level - level.min() >= lo) & (level - level.min() <= hi)
    band = np.zeros(mask.shape, bool)
    band[ys[inside], xs[inside]] = True
    return band


def _words(mask, med_h, limit):
    """Return a list of (box, pixel_mask), left to right. Gaps are measured in the body band only."""
    if not mask.any():
        return []
    band = _body_band(mask)
    cols = np.nonzero(band.any(axis=0))[0]
    breaks = np.nonzero(np.diff(cols) > 1)[0]
    starts = np.r_[cols[0], cols[breaks + 1]]
    ends = np.r_[cols[breaks], cols[-1]] + 1
    spans = [[starts[0], ends[0]]]
    for s, e in zip(starts[1:], ends[1:]):
        if s - spans[-1][1] < limit:
            spans[-1][1] = e
        else:
            spans.append([s, e])

    # Each whole stroke goes to the word whose body it overlaps most (or the nearest one)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    members = [[] for _ in spans]
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        here = (labels[y:y + h, x:x + w] == i) & band[y:y + h, x:x + w]
        bx = np.nonzero(here)[1] + x
        if len(bx):
            k = int(np.argmax([((bx >= s) & (bx < e)).sum() for s, e in spans]))
        else:
            cx = cents[i][0]
            k = int(np.argmin([max(s - cx, cx - e, 0) for s, e in spans]))
        members[k].append(i)

    words = []
    for ids in members:
        if not ids:
            continue
        pix = np.isin(labels, ids)
        ys, xs = np.nonzero(pix)
        box = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
        tiny = box[2] < 0.35 * med_h and box[3] < 0.35 * med_h
        # a lone full stop or comma belongs to the word before it
        if tiny and words and box[0] - (words[-1][0][0] + words[-1][0][2]) < med_h:
            prev, prev_pix = words[-1]
            x0, y0 = min(prev[0], box[0]), min(prev[1], box[1])
            x1 = max(prev[0] + prev[2], box[0] + box[2])
            y1 = max(prev[1] + prev[3], box[1] + box[3])
            words[-1] = ([x0, y0, x1 - x0, y1 - y0], prev_pix | pix)
        elif box[3] >= 0.35 * med_h and pix.sum() >= 0.025 * med_h * med_h:  # keeps "I", drops specks
            words.append((box, pix))
    return [(tuple(b), p) for b, p in words]


def segment(ink, gap_scale=1.0):
    """Return (lines, word_map). Each line = {"angle", "boxes": [(x, y, w, h)], "ids": {box: word number}}."""
    owner, med_h, count = group_lines(ink)
    word_map = np.zeros(ink.shape, np.int32)
    # One word-gap limit for the whole page, relative to the height of the small letters
    x_heights = [np.ptp(np.nonzero(_body_band(owner == k))[0])
                 for k in range(1, count + 1) if (owner == k).sum() > med_h * med_h / 4]
    limit = gap_scale * 0.38 * float(np.median(x_heights)) if x_heights else 0.3 * med_h
    lines, next_id = [], 1
    for k in range(1, count + 1):
        mask = owner == k
        words = _words(mask, med_h, limit)
        if not words:
            continue
        ys, xs = np.nonzero(mask)
        angle = 0.0
        if np.ptp(xs) > 6 * med_h:  # long enough to trust the slope
            angle = float(np.degrees(np.arctan(np.polyfit(xs, ys, 1)[0])))
        line = {"angle": angle, "boxes": [], "ids": {}}
        for box, pix in words:
            word_map[pix] = next_id
            line["boxes"].append(box)
            line["ids"][box] = next_id
            next_id += 1
        lines.append(line)
    return lines, word_map


def word_crop(gray, owner, line, box, pad=4):
    """Crop one word, paint OTHER words' strokes white, and level it using the line's slope."""
    x, y, w, h = box
    y0, x0 = max(0, y - pad), max(0, x - pad)
    crop = gray[y0:y + h + pad, x0:x + w + pad].copy()
    own = owner[y0:y + h + pad, x0:x + w + pad]
    k = np.ones((3, 3), np.uint8)
    mine = cv2.dilate((own == line["ids"][box]).astype(np.uint8), k)
    other = cv2.dilate(((own > 0) & (own != line["ids"][box])).astype(np.uint8), k)
    crop[(other > 0) & (mine == 0)] = 255
    if 2.0 <= abs(line["angle"]) <= 20.0:
        crop = rotate(crop, line["angle"], 255)
    return crop
