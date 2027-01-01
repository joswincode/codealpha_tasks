import csv
import json
import random
import string

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import EMNIST

IMG_H = 64
IMG_W = 384
EMNIST_CHARS = string.digits + string.ascii_uppercase + string.ascii_lowercase


def flatten_illumination(img: np.ndarray) -> np.ndarray:
    """Remove uneven phone-camera shadows by dividing by a smooth background estimate + mild CLAHE."""
    h, w = img.shape[:2]
    k = max(15, (min(h, w) // 2) | 1)
    bg = cv2.GaussianBlur(img, (k, k), 0)
    norm = np.clip((img.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    return clahe.apply(norm)


def center_single_glyph(img: np.ndarray) -> np.ndarray:
    """Tightly crop ink bounding box on isolated single characters with balanced padding."""
    ys, xs = np.where(img < 220)
    if len(xs) == 0 or len(ys) == 0:
        return img
    x1, x2 = max(0, xs.min() - 2), min(img.shape[1], xs.max() + 3)
    y1, y2 = max(0, ys.min() - 2), min(img.shape[0], ys.max() + 3)
    crop = img[y1:y2, x1:x2]
    pad = max(4, int(round(0.20 * max(crop.shape))))
    return np.pad(crop, ((pad, pad), (pad, pad)), mode="constant", constant_values=255)


def resize_and_pad_v3(
    img: np.ndarray,
    target_h: int = IMG_H,
    target_w: int = IMG_W,
    random_x_shift: bool = False,
) -> np.ndarray:
    """Aspect-ratio-preserving resize onto a 64x384 white canvas."""
    if img is None or img.size == 0:
        return np.full((target_h, target_w), 255, dtype=np.uint8)

    h, w = img.shape[:2]
    scale = min(target_h / max(1, h), target_w / max(1, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(
        img, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    canvas = np.full((target_h, target_w), 255, dtype=np.uint8)
    y_off = (target_h - new_h) // 2
    x_off = 0
    if random_x_shift and (target_w - new_w) > 8:
        x_off = random.randint(0, min(48, target_w - new_w))
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def _elastic_distort(img: np.ndarray, alpha: float = 2.5, sigma: float = 5.0) -> np.ndarray:
    """Local pen-stroke wobble (simulates natural human cursive variation)."""
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur((np.random.rand(h, w).astype(np.float32) * 2 - 1), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((np.random.rand(h, w).astype(np.float32) * 2 - 1), (0, 0), sigma) * alpha
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, x + dx, y + dy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _perspective_warp(img: np.ndarray, max_jitter: float = 0.05) -> np.ndarray:
    """Mild 3D phone-camera angle warp."""
    h, w = img.shape[:2]
    dx = w * max_jitter
    dy = h * max_jitter
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([
        [random.uniform(-dx, dx), random.uniform(-dy, dy)],
        [w - 1 + random.uniform(-dx, dx), random.uniform(-dy, dy)],
        [w - 1 + random.uniform(-dx, dx), h - 1 + random.uniform(-dy, dy)],
        [random.uniform(-dx, dx), h - 1 + random.uniform(-dy, dy)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _add_ruled_lines(img: np.ndarray) -> np.ndarray:
    """Draw faint notebook horizontal lines so all datasets teach the CNN to ignore lined paper."""
    out = img.copy()
    h, w = out.shape[:2]
    line_color = random.randint(155, 220)
    y_pos = random.randint(int(h * 0.65), int(h * 0.92))
    cv2.line(out, (0, y_pos), (w - 1, y_pos), line_color, thickness=1)
    if random.random() < 0.35:
        y_top = random.randint(int(h * 0.08), int(h * 0.28))
        cv2.line(out, (0, y_top), (w - 1, y_top), line_color, thickness=1)
    return out


def augment_handwriting_v3(img: np.ndarray, source: str = "word") -> np.ndarray:
    """Competition-grade domain-aware augmentation for handwritten words and glyphs."""
    out = img.copy()
    is_single_char = source == "emnist_byclass"

    # 1. Rotation & slant/shear
    if random.random() < 0.65:
        h, w = out.shape[:2]
        angle = random.uniform(-4.0, 4.0) if is_single_char else random.uniform(-6.0, 6.0)
        shear = random.uniform(-0.10, 0.10) if is_single_char else random.uniform(-0.18, 0.18)
        M_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        M_rot[0, 1] += shear
        out = cv2.warpAffine(out, M_rot, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # 2. Elastic stroke distortion (words & cursive)
    if not is_single_char and random.random() < 0.35:
        out = _elastic_distort(out, alpha=random.uniform(1.5, 3.0), sigma=random.uniform(4.5, 6.5))

    # 3. Mild 3D perspective warp (simulates phone camera angle)
    if not is_single_char and random.random() < 0.30:
        out = _perspective_warp(out, max_jitter=0.04)

    # 4. Synthetic notebook ruled lines (helps generalize to real judge notebook pages)
    if not is_single_char and random.random() < 0.25:
        out = _add_ruled_lines(out)

    # 5. Pen thickness variation (skip on single glyphs to preserve thin strokes)
    if not is_single_char and random.random() < 0.30:
        k = random.choice([2, 3])
        kernel = np.ones((k, k), np.uint8)
        out = cv2.erode(out, kernel, iterations=1) if random.random() < 0.5 else cv2.dilate(out, kernel, iterations=1)

    # 6. Simulated phone shadow gradient
    if not is_single_char and random.random() < 0.45:
        h, w = out.shape[:2]
        if random.random() < 0.5:
            grad = np.linspace(random.uniform(0.68, 0.94), 1.0, w, dtype=np.float32)[None, :]
        else:
            grad = np.linspace(random.uniform(0.68, 0.94), 1.0, h, dtype=np.float32)[:, None]
        if random.random() < 0.5:
            grad = grad[:, ::-1] if grad.shape[1] > 1 else grad[::-1, :]
        out = np.clip(out.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    # 7. Brightness / contrast jitter + mild sensor noise
    if random.random() < 0.50:
        alpha = random.uniform(0.82, 1.18)
        beta = random.uniform(-18, 18)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if not is_single_char and random.random() < 0.20:
        out = cv2.GaussianBlur(out, (3, 3), 0)

    return out


class SuperHandwritingDatasetV3(Dataset):
    """Unified 5-dataset loader for 64x384 from-scratch v3 OCR training."""

    def __init__(
        self,
        manifest_rows: list,
        char_to_idx: dict,
        augment: bool = False,
        include_emnist: bool = False,
        emnist_root: str = "data/emnist",
        emnist_train: bool = True,
        enhance_gnhk: bool = True,
        center_emnist: bool = True,
    ):
        self.rows = manifest_rows
        self.char_to_idx = char_to_idx
        self.augment = augment
        self.enhance_gnhk = enhance_gnhk
        self.center_emnist = center_emnist

        self.emnist_ds = None
        if include_emnist:
            self.emnist_ds = EMNIST(root=emnist_root, split="byclass", train=emnist_train, download=False)

        self.n_words = len(self.rows)
        self.n_emnist = len(self.emnist_ds) if self.emnist_ds is not None else 0

    def __len__(self) -> int:
        return self.n_words + self.n_emnist

    def encode_label(self, text: str) -> list:
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def __getitem__(self, idx: int):
        if idx < self.n_words:
            row = self.rows[idx]
            img = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
            label_str = row["label"]
            source = row["source"]
            if img is not None and source == "gnhk" and self.enhance_gnhk:
                img = flatten_illumination(img)
        else:
            pil_img, target = self.emnist_ds[idx - self.n_words]
            img = 255 - np.array(pil_img, dtype=np.uint8).T
            if self.center_emnist:
                img = center_single_glyph(img)
            label_str = EMNIST_CHARS[target]
            source = "emnist_byclass"

        img = resize_and_pad_v3(
            img, IMG_H, IMG_W, random_x_shift=(self.augment and source == "emnist_byclass")
        )
        if self.augment:
            img = augment_handwriting_v3(img, source=source)

        tensor = torch.from_numpy((img.astype(np.float32) / 127.5) - 1.0).unsqueeze(0)
        encoded = self.encode_label(label_str)
        return tensor, torch.tensor(encoded, dtype=torch.long), label_str, source


def ctc_collate_fn(batch):
    images, targets, label_strs, sources = zip(*batch)
    images = torch.stack(images, dim=0)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets_concat = torch.cat(targets, dim=0)
    return images, targets_concat, target_lengths, list(label_strs), list(sources)


def load_manifest_and_vocab(manifest_path="outputs/super_manifest.csv", vocab_path="outputs/vocab.json"):
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    splits = {"train": [], "val": [], "test": []}
    with open(manifest_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sp = r["split"]
            if sp in splits:
                splits[sp].append(r)

    return splits, vocab