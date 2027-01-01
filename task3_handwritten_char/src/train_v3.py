import argparse
import copy
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset_v3 import IMG_H, IMG_W, SuperHandwritingDatasetV3, ctc_collate_fn, load_manifest_and_vocab
from model_v3 import CRNNv3, compute_ocr_metrics, ctc_greedy_decode

SEED = 42
BEST_CKPT = Path("outputs/crnn_model_v3.pt")
LAST_CKPT = Path("outputs/crnn_v3_last.pt")

# Balanced domain mix with healthy focus on harder real-world & cursive domains
DOMAIN_WEIGHTS_V3 = {
    "gnhk": 0.28,
    "cvl": 0.22,
    "iam": 0.22,
    "kaggle_413k": 0.16,
    "emnist_byclass": 0.12,
}


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Exponential Moving Average of model weights for smoother, lower-CER evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def build_sampler(ds: SuperHandwritingDatasetV3, samples_per_epoch: int) -> WeightedRandomSampler:
    counts = Counter(r["source"] for r in ds.rows)
    if ds.n_emnist > 0:
        counts["emnist_byclass"] = ds.n_emnist

    weights = np.zeros(len(ds), dtype=np.float64)
    for i, r in enumerate(ds.rows):
        src = r["source"]
        weights[i] = DOMAIN_WEIGHTS_V3.get(src, 0.1) / max(1, counts[src])
    if ds.n_emnist > 0:
        weights[ds.n_words :] = DOMAIN_WEIGHTS_V3["emnist_byclass"] / max(1, ds.n_emnist)

    return WeightedRandomSampler(torch.from_numpy(weights), num_samples=samples_per_epoch, replacement=True)


def subsample_per_source(rows: list, max_per_source: int, seed: int = SEED) -> list:
    rng = random.Random(seed)
    grouped = {}
    for r in rows:
        grouped.setdefault(r["source"], []).append(r)
    selected = []
    for _, items in grouped.items():
        selected.extend(rng.sample(items, max_per_source) if len(items) > max_per_source else items)
    return selected


@torch.inference_mode()
def evaluate_all_domains(model, loader, idx_to_char, device):
    model.eval()
    by_src_preds, by_src_targets = {}, {}
    all_preds, all_targets = [], []

    for images, _, _, label_strs, sources in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            log_probs = model(images)
        preds = ctc_greedy_decode(log_probs, idx_to_char)

        all_preds.extend(preds)
        all_targets.extend(label_strs)
        for p, t, s in zip(preds, label_strs, sources):
            by_src_preds.setdefault(s, []).append(p)
            by_src_targets.setdefault(s, []).append(t)

    overall_cer, overall_acc = compute_ocr_metrics(all_preds, all_targets)
    per_source = {}
    for s in sorted(by_src_preds.keys()):
        cer, acc = compute_ocr_metrics(by_src_preds[s], by_src_targets[s])
        ci_acc = sum(p.lower() == t.lower() for p, t in zip(by_src_preds[s], by_src_targets[s])) / max(1, len(by_src_targets[s]))
        per_source[s] = (cer, acc, ci_acc, len(by_src_targets[s]))
    return overall_cer, overall_acc, per_source


def main():
    parser = argparse.ArgumentParser(description="Train Competition From-Scratch CRNN v3")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=2, help="Effective batch = batch_size * grad_accum")
    parser.add_argument("--samples-per-epoch", type=int, default=100000)
    parser.add_argument("--max-lr", type=float, default=1.2e-3)
    parser.add_argument("--resume", action="store_true", help="Resume from outputs/crnn_v3_last.pt")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training CRNN v3 (100% From Scratch) on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    splits, vocab = load_manifest_and_vocab()
    char_to_idx = vocab["char_to_idx"]
    idx_to_char = {int(v): k for k, v in char_to_idx.items()}
    num_classes = len(vocab["chars"]) + 1

    train_ds = SuperHandwritingDatasetV3(splits["train"], char_to_idx, augment=True, include_emnist=True, emnist_train=True)
    val_rows = subsample_per_source(splits["val"], max_per_source=2500)
    val_ds = SuperHandwritingDatasetV3(val_rows, char_to_idx, augment=False, include_emnist=False)

    sampler = build_sampler(train_ds, samples_per_epoch=args.samples_per_epoch)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0,
        pin_memory=(device.type == "cuda"), collate_fn=ctc_collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda"), collate_fn=ctc_collate_fn,
    )

    model = CRNNv3(num_classes=num_classes).to(device)
    ema = ModelEMA(model, decay=0.999)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: CRNNv3 (STN + ResNet-SE + BiLSTM + Transformer, {IMG_H}x{IMG_W}) | Params: {n_params:.2f}M")

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr / 10.0, weight_decay=1e-2)
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_opt_steps = args.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.max_lr,
        total_steps=total_opt_steps,
        pct_start=0.08,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=100.0,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch = 1
    best_val_cer = float("inf")
    opt_steps_done = 0

    if args.resume and LAST_CKPT.exists():
        state = torch.load(LAST_CKPT, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        ema.ema.load_state_dict(state["ema"])
        ema.updates = state["ema_updates"]
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_val_cer = state["best_val_cer"]
        opt_steps_done = state["opt_steps_done"]
        print(f"Resumed from {LAST_CKPT} at Epoch {start_epoch} (Best Val CER so far: {best_val_cer*100:.2f}%)")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (images, targets, target_lengths, _, _) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                log_probs = model(images)
                input_lengths = torch.full((images.size(0),), log_probs.size(0), dtype=torch.long, device=device)
                loss = criterion(log_probs, targets, input_lengths, target_lengths) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                opt_steps_done += 1
                if opt_steps_done < total_opt_steps:
                    scheduler.step()

            if step % 300 == 0 or step == len(train_loader):
                cur_lr = optimizer.param_groups[0]["lr"]
                print(f"  v3 Epoch {epoch:02d} | Step {step:04d}/{len(train_loader)} | Loss: {running_loss / step:.4f} | LR: {cur_lr:.2e}")

        # Evaluate using EMA shadow weights
        val_cer, val_acc, val_per_src = evaluate_all_domains(ema.ema, val_loader, idx_to_char, device)
        elapsed = time.time() - t0
        src_summary = " | ".join(f"{s}: {c*100:.1f}% CER" for s, (c, _, _, _) in val_per_src.items())
        print(
            f"==> v3 Epoch {epoch:02d}/{args.epochs} ({elapsed:.0f}s) | "
            f"Train Loss: {running_loss / len(train_loader):.4f} | "
            f"EMA Val CER: {val_cer*100:.2f}% | EMA Val Word Acc: {val_acc*100:.2f}%\n"
            f"    [{src_summary}]"
        )

        # Save resumable state every epoch
        torch.save(
            {
                "epoch": epoch,
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "ema": {k: v.cpu() for k, v in ema.ema.state_dict().items()},
                "ema_updates": ema.updates,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_val_cer": best_val_cer,
                "opt_steps_done": opt_steps_done,
            },
            LAST_CKPT,
        )

        if val_cer < best_val_cer:
            best_val_cer = val_cer
            torch.save(
                {
                    "state_dict": {k: v.cpu() for k, v in ema.ema.state_dict().items()},
                    "model_type": "crnn_v3",
                    "img_h": IMG_H,
                    "img_w": IMG_W,
                    "chars": list(vocab["chars"]),
                    "char_to_idx": dict(char_to_idx),
                    "best_val_cer": float(best_val_cer),
                    "epoch": int(epoch),
                },
                BEST_CKPT,
            )
            print(f"    *** Saved NEW BEST v3 checkpoint -> {BEST_CKPT} (EMA Val CER: {best_val_cer*100:.2f}%) ***\n")

    print("\n=== Final Unseen Test Evaluation (CRNN v3 From-Scratch EMA Checkpoint) ===")
    ckpt = torch.load(BEST_CKPT, map_location=device, weights_only=True)
    eval_model = CRNNv3(num_classes=num_classes).to(device)
    eval_model.load_state_dict(ckpt["state_dict"])

    test_rows = subsample_per_source(splits["test"], max_per_source=5000)
    test_ds = SuperHandwritingDatasetV3(
        test_rows, char_to_idx, augment=False, include_emnist=True, emnist_train=False
    )
    rng = random.Random(SEED)
    emnist_test_indices = [test_ds.n_words + i for i in rng.sample(range(test_ds.n_emnist), min(5000, test_ds.n_emnist))]
    test_subset = torch.utils.data.Subset(test_ds, list(range(test_ds.n_words)) + emnist_test_indices)
    test_loader = DataLoader(
        test_subset, batch_size=args.batch_size, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda"), collate_fn=ctc_collate_fn,
    )

    _, _, test_per_src = evaluate_all_domains(eval_model, test_loader, idx_to_char, device)
    print(f"{'Dataset':<16} {'Samples':>8} {'CER (Lower=Better)':>20} {'Exact Acc':>12} {'Case-Insens Acc':>17}")
    print("-" * 77)
    for src, (cer, acc, ci_acc, n) in test_per_src.items():
        print(f"{src:<16} {n:>8,} {cer*100:>19.2f}% {acc*100:>11.2f}% {ci_acc*100:>16.2f}%")


if __name__ == "__main__":
    main()