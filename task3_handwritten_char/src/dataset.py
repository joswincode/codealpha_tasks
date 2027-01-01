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
IMG_W = 256
EMNIST_CHARS = string.digits + string.ascii_uppercase + string.ascii_lowercase


def normalize_photo_lighting(img: np.ndarray) -> np.ndarray:
    """Apply CLAHE local contrast enhancement to reduce phone-camera shadows & lined-paper haze."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def center_single_glyph(img: np.ndarray) -> np.ndarray:
    """Tightly crop ink bounding box on isolated single characters and add clean balanced padding."""
    ys, xs = np.where(img < 220)
    if len(xs) == 0 or len(ys) == 0:
        return img
    x1, x2 = max(0, xs.min() - 2), min(img.shape[1], xs.max() + 3)
    y1, y2 = max(0, ys.min() - 2), min(img.shape[0], ys.max() + 3)
    crop = img[y1:y2, x1:x2]
    pad = max(4, int(round(0.18 * max(crop.shape))))
    return np.pad(crop, ((pad, pad), (pad, pad)), mode="constant", constant_values=255)


def resize_and_pad(img: np.ndarray, target_h: int = IMG_H, target_w: int = IMG_W) -> np.ndarray:
    """Aspect-ratio-preserving resize with right-side white padding (255)."""
    if img is None or img.size == 0:
        return np.full((target_h, target_w), 255, dtype=np.uint8)

    h, w = img.shape[:2]
    scale = min(target_h / max(1, h), target_w / max(1, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w), 255, dtype=np.uint8)
    y_off = (target_h - new_h) // 2
    canvas[y_off : y_off + new_h, :new_w] = resized
    return canvas


def augment_handwriting(img: np.ndarray, source: str = "word") -> np.ndarray:
    """Domain-aware training augmentation (gentler on 1-char glyphs; shadow-aware on words/photos)."""
    out = img.copy()
    is_single_char = source == "emnist_byclass"

    # 1. Slight rotation and horizontal slant/shear (no flips)
    if random.random() < 0.6:
        h, w = out.shape[:2]
        angle = random.uniform(-3.5, 3.5) if is_single_char else random.uniform(-5.5, 5.5)
        shear = random.uniform(-0.10, 0.10) if is_single_char else random.uniform(-0.16, 0.16)
        M_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        M_rot[0, 1] += shear
        out = cv2.warpAffine(out, M_rot, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    # 2. Pen thickness variation (skip heavy erosion/dilation on tiny single glyphs)
    if not is_single_char and random.random() < 0.35:
        k = random.choice([2, 3])
        kernel = np.ones((k, k), np.uint8)
        out = cv2.erode(out, kernel, iterations=1) if random.random() < 0.5 else cv2.dilate(out, kernel, iterations=1)

    # 3. Simulated phone-camera shadow gradient (left-to-right or top-to-bottom illumination drop)
    if not is_single_char and random.random() < 0.45:
        h, w = out.shape[:2]
        if random.random() < 0.5:
            grad = np.linspace(random.uniform(0.72, 0.95), 1.0, w, dtype=np.float32)[None, :]
        else:
            grad = np.linspace(random.uniform(0.72, 0.95), 1.0, h, dtype=np.float32)[:, None]
        if random.random() < 0.5:
            grad = grad[:, ::-1] if grad.shape[1] > 1 else grad[::-1, :]
        out = np.clip(out.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    # 4. Brightness / contrast jitter
    if random.random() < 0.5:
        alpha = random.uniform(0.85, 1.15)
        beta = random.uniform(-15, 15)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 5. Subtle camera defocus (word images only)
    if not is_single_char and random.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), 0)

    return out


class SuperHandwritingDataset(Dataset):
    """Unified dataset reading word images from super_manifest.csv + optional in-memory EMNIST."""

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
                img = normalize_photo_lighting(img)
        else:
            pil_img, target = self.emnist_ds[idx - self.n_words]
            img = 255 - np.array(pil_img, dtype=np.uint8).T
            if self.center_emnist:
                img = center_single_glyph(img)
            label_str = EMNIST_CHARS[target]
            source = "emnist_byclass"

        img = resize_and_pad(img, IMG_H, IMG_W)
        if self.augment:
            img = augment_handwriting(img, source=source)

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