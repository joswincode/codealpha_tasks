import argparse
import math
import random
import time
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset_v3 import SuperHandwritingDatasetV3, ctc_collate_fn, load_manifest_and_vocab
from model_v3 import CRNNv3, compute_ocr_metrics, ctc_greedy_decode

SEED = 42
NEG_INF = -1e9


def log_add(a: float, b: float) -> float:
    if a <= NEG_INF / 2:
        return b
    if b <= NEG_INF / 2:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_prefix_beam_search_single(log_probs_2d: torch.Tensor, idx_to_char: dict, beam_width: int = 5, top_k: int = 8) -> str:
    """Fast CTC prefix beam search for one sample: log_probs_2d shape (T, C)."""
    T, C = log_probs_2d.shape
    lp = log_probs_2d.cpu()
    top_vals, top_idxs = torch.topk(lp, k=min(top_k, C), dim=-1)
    top_vals = top_vals.tolist()
    top_idxs = top_idxs.tolist()
    blank_lps = lp[:, 0].tolist()

    # prefix (tuple of char indices) -> (prob_blank, prob_non_blank) in log space
    beams = {(): (0.0, NEG_INF)}

    for t in range(T):
        blank_p = blank_lps[t]
        # Skip near-certain blank frames for 10x speedup with virtually identical output
        if blank_p > -0.005:
            next_beams = {}
            for prefix, (pb, pnb) in beams.items():
                next_beams[prefix] = (log_add(pb + blank_p, pnb + blank_p), NEG_INF)
            beams = next_beams
            continue

        next_beams = defaultdict(lambda: [NEG_INF, NEG_INF])
        vals_t = top_vals[t]
        idxs_t = top_idxs[t]

        for prefix, (pb, pnb) in beams.items():
            # 1. Extend with blank
            nb = next_beams[prefix]
            nb[0] = log_add(nb[0], pb + blank_p)
            nb[0] = log_add(nb[0], pnb + blank_p)

            # 2. Extend with top-k non-blank characters
            last_c = prefix[-1] if prefix else None
            for p_c, c in zip(vals_t, idxs_t):
                if c == 0:
                    continue
                if c == last_c:
                    # Same char: stay on prefix via non-blank, or append new char only via blank
                    nb[1] = log_add(nb[1], pnb + p_c)
                    new_p = prefix + (c,)
                    nb_new = next_beams[new_p]
                    nb_new[1] = log_add(nb_new[1], pb + p_c)
                else:
                    new_p = prefix + (c,)
                    nb_new = next_beams[new_p]
                    nb_new[1] = log_add(nb_new[1], pb + p_c)
                    nb_new[1] = log_add(nb_new[1], pnb + p_c)

        # Keep top beam_width prefixes
        ranked = sorted(
            next_beams.items(),
            key=lambda kv: log_add(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beams = {k: (v[0], v[1]) for k, v in ranked}

    best_prefix = max(beams.items(), key=lambda kv: log_add(kv[1][0], kv[1][1]))[0]
    return "".join(idx_to_char.get(i, "") for i in best_prefix)


def ctc_beam_decode_batch(log_probs: torch.Tensor, idx_to_char: dict, beam_width: int = 5) -> list[str]:
    """log_probs shape: (T, B, C)."""
    T, B, C = log_probs.shape
    preds = []
    for b in range(B):
        preds.append(ctc_prefix_beam_search_single(log_probs[:, b, :], idx_to_char, beam_width=beam_width))
    return preds


def make_tta_batch(images: torch.Tensor) -> torch.Tensor:
    """Mild contrast-boosted TTA view in normalized [-1, 1] space."""
    return torch.clamp(images * 1.12, -1.0, 1.0)


def subsample_per_source(rows: list, max_per_source: int, seed: int = SEED) -> list:
    rng = random.Random(seed)
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    out = []
    for s in sorted(by_src.keys()):
        items = by_src[s]
        if len(items) > max_per_source:
            items = rng.sample(items, max_per_source)
        out.extend(items)
    return out


@torch.inference_mode()
def run_eval(model, loader, idx_to_char, device, beam_width: int = 1, use_tta: bool = False):
    model.eval()
    by_src_preds, by_src_targets = defaultdict(list), defaultdict(list)

    for images, _, _, label_strs, sources in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            lp1 = model(images)  # (T, B, C)
            if use_tta:
                lp2 = model(make_tta_batch(images))
                # Average in probability space, then back to log-prob
                probs = 0.5 * (lp1.float().exp() + lp2.float().exp())
                log_probs = torch.log(probs.clamp_min(1e-8))
            else:
                log_probs = lp1.float()

        if beam_width <= 1:
            preds = ctc_greedy_decode(log_probs, idx_to_char)
        else:
            preds = ctc_beam_decode_batch(log_probs, idx_to_char, beam_width=beam_width)

        for p, t, s in zip(preds, label_strs, sources):
            by_src_preds[s].append(p)
            by_src_targets[s].append(t)

    results = {}
    for s in sorted(by_src_preds.keys()):
        cer, acc = compute_ocr_metrics(by_src_preds[s], by_src_targets[s])
        results[s] = (cer, acc, len(by_src_targets[s]))
    return results


def main():
    parser = argparse.ArgumentParser(description="Benchmark Greedy vs Beam Search vs Beam+TTA on CRNN v3")
    parser.add_argument("--ckpt", type=str, default="outputs/crnn_model_v3.pt")
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--max-per-source", type=int, default=5000, help="Use 5000 for full unseen test")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    char_to_idx = ckpt["char_to_idx"]
    idx_to_char = {v: k for k, v in char_to_idx.items()}
    num_classes = max(char_to_idx.values()) + 1

    model = CRNNv3(num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    splits, _ = load_manifest_and_vocab()
    test_rows = subsample_per_source(splits["test"], max_per_source=args.max_per_source)
    test_ds = SuperHandwritingDatasetV3(
        test_rows, char_to_idx, augment=False, include_emnist=True, emnist_train=False
    )
    rng = random.Random(SEED)
    emnist_idx = [test_ds.n_words + i for i in rng.sample(range(test_ds.n_emnist), min(args.max_per_source, test_ds.n_emnist))]
    test_subset = torch.utils.data.Subset(test_ds, list(range(test_ds.n_words)) + emnist_idx)
    loader = DataLoader(
        test_subset, batch_size=args.batch_size, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda"), collate_fn=ctc_collate_fn,
    )

    print(f"Loaded {args.ckpt} (Epoch {ckpt.get('epoch')}, Val CER {ckpt.get('best_val_cer', 0)*100:.2f}%)")
    print(f"Evaluating {len(test_subset):,} unseen test samples on {device}...\n")

    t0 = time.time()
    res_greedy = run_eval(model, loader, idx_to_char, device, beam_width=1, use_tta=False)
    print(f"[1/3] Greedy done in {time.time() - t0:.1f}s")

    t0 = time.time()
    res_beam = run_eval(model, loader, idx_to_char, device, beam_width=args.beam_width, use_tta=False)
    print(f"[2/3] Beam (w={args.beam_width}) done in {time.time() - t0:.1f}s")

    t0 = time.time()
    res_tta = run_eval(model, loader, idx_to_char, device, beam_width=args.beam_width, use_tta=True)
    print(f"[3/3] Beam (w={args.beam_width}) + TTA done in {time.time() - t0:.1f}s\n")

    print(f"{'Dataset':<15} {'Greedy CER':>11} {'Beam CER':>11} {'Beam+TTA CER':>13} | {'Greedy Acc':>10} {'Beam+TTA Acc':>13}")
    print("-" * 82)
    for s in sorted(res_greedy.keys()):
        g_cer, g_acc, _ = res_greedy[s]
        b_cer, b_acc, _ = res_beam[s]
        t_cer, t_acc, _ = res_tta[s]
        print(f"{s:<15} {g_cer*100:>10.2f}% {b_cer*100:>10.2f}% {t_cer*100:>12.2f}% | {g_acc*100:>9.2f}% {t_acc*100:>12.2f}%")


if __name__ == "__main__":
    main()