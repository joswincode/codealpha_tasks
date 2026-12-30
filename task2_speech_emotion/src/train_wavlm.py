import argparse
import glob
import json
import os
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoFeatureExtractor, AutoModel

SEED = 42
SAMPLE_RATE = 16000
MAX_SECONDS = 6.0
MODEL_NAME = "microsoft/wavlm-base-plus"
CACHE_PATH = "outputs/wavlm_embeddings.npz"

RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "neutral",  # merged calm -> neutral to align with TESS (7 classes)
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

TESS_EMOTIONS = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fearful",
    "happy": "happy",
    "neutral": "neutral",
    "ps": "surprised",
    "sad": "sad",
}


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_all_clips(ravdess_dir: str = "data/RAVDESS", tess_dir: str = "data/TESS"):
    """Collect deduplicated RAVDESS Speech (parts[1] == '01') and TESS clips."""
    paths, labels, actors = [], [], []

    seen_rav = set()
    for path in sorted(glob.glob(os.path.join(ravdess_dir, "**", "*.wav"), recursive=True)):
        fname = os.path.basename(path).lower()
        if fname in seen_rav:
            continue
        parts = Path(path).stem.split("-")
        if len(parts) == 7 and parts[1] == "01" and parts[2] in RAVDESS_EMOTIONS:
            seen_rav.add(fname)
            paths.append(path)
            labels.append(RAVDESS_EMOTIONS[parts[2]])
            actors.append(int(parts[6]))

    seen_tess = set()
    for path in sorted(glob.glob(os.path.join(tess_dir, "**", "*.wav"), recursive=True)):
        fname = os.path.basename(path).lower()
        if fname in seen_tess:
            continue
        token = Path(path).stem.lower().split("_")[-1]
        if token in TESS_EMOTIONS:
            seen_tess.add(fname)
            paths.append(path)
            labels.append(TESS_EMOTIONS[token])
            actors.append(0)  # 0 = TESS

    rav_n = sum(a > 0 for a in actors)
    tess_n = sum(a == 0 for a in actors)
    print(f"Found clips -> RAVDESS Speech: {rav_n} | TESS: {tess_n} | Total: {len(paths)}")
    if rav_n == 0:
        raise FileNotFoundError("No RAVDESS Speech .wav files found in data/RAVDESS.")
    return np.array(paths), np.array(labels), np.array(actors, dtype=np.int32)


def load_or_extract_embeddings(device: torch.device, force_extract: bool = False):
    """Extract mean+std pooled WavLM embeddings once on GPU and cache to disk."""
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(CACHE_PATH) and not force_extract:
        print(f"Loading cached WavLM embeddings from {CACHE_PATH}...")
        data = np.load(CACHE_PATH, allow_pickle=True)
        return data["embeddings"], data["labels"], data["actors"]

    paths, labels, actors = collect_all_clips()
    print(f"Loading pretrained {MODEL_NAME} on {device}...")
    feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    backbone = AutoModel.from_pretrained(MODEL_NAME).to(device)
    backbone.eval()

    embeddings = []
    max_samples = int(SAMPLE_RATE * MAX_SECONDS)

    with torch.inference_mode():
        for idx, path in enumerate(paths, start=1):
            signal, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
            trimmed, _ = librosa.effects.trim(signal, top_db=25)
            signal = trimmed if len(trimmed) > 0 else signal

            if len(signal) < 1600:
                signal = np.pad(signal, (0, 1600 - len(signal)))
            elif len(signal) > max_samples:
                signal = signal[:max_samples]

            inputs = feature_extractor(signal, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            out = backbone(inputs.input_values.to(device), output_hidden_states=True)

            # Average across all transformer hidden states, then mean + std pool over time -> (1536,)
            hidden = torch.stack(out.hidden_states, dim=0).mean(dim=0).squeeze(0)
            mean_pool = hidden.mean(dim=0)
            std_pool = hidden.std(dim=0, unbiased=False)
            emb = torch.cat([mean_pool, std_pool], dim=0).cpu().numpy().astype(np.float32)
            embeddings.append(emb)

            if idx % 250 == 0 or idx == len(paths):
                print(f"  Extracted {idx}/{len(paths)} clips...")

    embeddings = np.stack(embeddings, axis=0)
    np.savez_compressed(CACHE_PATH, embeddings=embeddings, labels=labels, actors=actors)
    print(f"Saved cached embeddings to {CACHE_PATH} -> shape {embeddings.shape}")
    return embeddings, labels, actors


class EmotionHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.45),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_one_fold(X_tr, y_tr, X_va, y_va, num_classes: int, device: torch.device, seed: int):
    set_seed(seed)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)

    weights = compute_class_weight("balanced", classes=np.arange(num_classes), y=y_tr)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )

    model = EmotionHead(X_tr.shape[1], num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    X_tr_t = torch.tensor(X_tr_s, device=device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    X_va_t = torch.tensor(X_va_s, device=device)
    y_va_t = torch.tensor(y_va, dtype=torch.long, device=device)

    best_loss = float("inf")
    best_state = None
    patience_left = 15
    batch_size = 64

    for _ in range(120):
        model.train()
        perm = torch.randperm(len(X_tr_t), device=device)
        for i in range(0, len(X_tr_t), batch_size):
            idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            val_loss = criterion(model(X_va_t), y_va_t).item()
        scheduler.step(val_loss)

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_left = 15
        else:
            patience_left -= 1
            if patience_left == 0:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, scaler


def run_cv(embeddings, y, actors, class_names, device: torch.device, include_tess: bool):
    tag = "RAVDESS + TESS" if include_tess else "RAVDESS only"
    print(f"\n=== 6-Fold Actor-Disjoint CV ({tag}) ===")

    # 6 gender-balanced groups of 4 RAVDESS actors (odd=male, even=female)
    actor_groups = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
        [13, 14, 15, 16],
        [17, 18, 19, 20],
        [21, 22, 23, 24],
    ]

    fold_accs, fold_f1s = [], []
    all_true, all_pred = [], []
    final_checkpoint = None

    for fold_idx in range(6):
        test_actors = actor_groups[fold_idx]
        val_actors = actor_groups[(fold_idx - 1) % 6]

        test_m = np.isin(actors, test_actors)
        val_m = np.isin(actors, val_actors)
        if include_tess:
            train_m = ~(test_m | val_m)
        else:
            train_m = (actors > 0) & ~(test_m | val_m)

        model, scaler = train_one_fold(
            embeddings[train_m], y[train_m],
            embeddings[val_m], y[val_m],
            num_classes=len(class_names),
            device=device,
            seed=SEED + fold_idx,
        )

        X_te_s = scaler.transform(embeddings[test_m]).astype(np.float32)
        with torch.inference_mode():
            logits = model(torch.tensor(X_te_s, device=device))
            preds = logits.argmax(dim=1).cpu().numpy()

        y_te = y[test_m]
        acc = accuracy_score(y_te, preds)
        f1 = f1_score(y_te, preds, average="macro")
        fold_accs.append(acc)
        fold_f1s.append(f1)
        all_true.append(y_te)
        all_pred.append(preds)

        print(f"  Fold {fold_idx + 1} (Test Actors {test_actors[0]:02d}-{test_actors[-1]:02d}): "
              f"Acc = {acc * 100:5.2f}% | Macro F1 = {f1:.4f}")

        # Keep Fold 6 (Actors 21-24 unseen) model for live inference testing
        if fold_idx == 5:
            final_checkpoint = {
                "model_name": str(MODEL_NAME),
                "class_names": [str(c) for c in class_names],
                "in_dim": int(embeddings.shape[1]),
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "scaler_mean": torch.tensor(scaler.mean_, dtype=torch.float32),
                "scaler_scale": torch.tensor(scaler.scale_, dtype=torch.float32),
                "trained_with_tess": bool(include_tess),
            }

    all_true = np.concatenate(all_true)
    all_pred = np.concatenate(all_pred)
    mean_acc, std_acc = np.mean(fold_accs) * 100, np.std(fold_accs) * 100
    mean_f1, std_f1 = np.mean(fold_f1s), np.std(fold_f1s)

    print(f"\n[{tag}] 6-Fold Mean Accuracy : {mean_acc:.2f}% ± {std_acc:.2f}%")
    print(f"[{tag}] 6-Fold Mean Macro F1 : {mean_f1:.4f} ± {std_f1:.4f}\n")
    print(classification_report(all_true, all_pred, target_names=class_names))

    suffix = "ravdess_tess" if include_tess else "ravdess_only"
    cm_path = f"outputs/confusion_matrix_wavlm_{suffix}.png"
    cm = confusion_matrix(all_true, all_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"WavLM 6-Fold Unseen-Speaker Confusion Matrix ({tag})")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()

    return mean_f1, final_checkpoint


def main(force_extract: bool = False):
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    embeddings, y_raw, actors = load_or_extract_embeddings(device, force_extract=force_extract)

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    class_names = list(encoder.classes_)
    with open("outputs/label_classes.json", "w") as f:
        json.dump(class_names, f)

    # Compare RAVDESS-only vs RAVDESS+TESS on the same 6 actor folds,
    # and always save the RAVDESS-only head (never pick saved weights using test scores).
    _, ckpt_rav = run_cv(embeddings, y, actors, class_names, device, include_tess=False)
    if np.any(actors == 0):
        run_cv(embeddings, y, actors, class_names, device, include_tess=True)

    torch.save(ckpt_rav, "outputs/wavlm_head.pt")
    print("Saved RAVDESS-only classifier head to outputs/wavlm_head.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-extract", action="store_true", help="Re-extract WavLM embeddings")
    args = parser.parse_args()
    main(force_extract=args.force_extract)