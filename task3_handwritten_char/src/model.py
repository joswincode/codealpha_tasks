import torch
import torch.nn as nn


class CRNN(nn.Module):
    """2D CNN (height 64->1, width 256->64) + 2-Layer BiLSTM + Linear CTC Head."""

    def __init__(self, num_classes: int, rnn_hidden: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            # (B, 1, 64, 256) -> (B, 64, 32, 128)
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # -> (B, 128, 16, 64)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # -> (B, 256, 8, 64)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            # -> (B, 512, 4, 64)
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            # -> (B, 512, 1, 64)
            nn.Conv2d(512, 512, kernel_size=(4, 1), padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.15),
        )

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=rnn_hidden,
            num_layers=2,
            bidirectional=True,
            dropout=0.25,
            batch_first=False,
        )
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)                 # (B, 512, 1, 64)
        feat = feat.squeeze(2)             # (B, 512, 64)
        feat = feat.permute(2, 0, 1)       # (T=64, B, 512)
        seq, _ = self.rnn(feat)            # (T=64, B, 512)
        logits = self.fc(seq)              # (T=64, B, num_classes)
        return logits.log_softmax(dim=2)


def ctc_greedy_decode(log_probs: torch.Tensor, idx_to_char: dict, blank_idx: int = 0) -> list:
    """Collapse consecutive duplicates and strip <blank> tokens."""
    preds = log_probs.argmax(dim=2).permute(1, 0).cpu().tolist()  # (B, T)
    decoded = []
    for seq in preds:
        chars = []
        prev = None
        for idx in seq:
            if idx != blank_idx and idx != prev:
                chars.append(idx_to_char.get(idx, ""))
            prev = idx
        decoded.append("".join(chars))
    return decoded


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr = [i]
        for j, c2 in enumerate(s2, start=1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_ocr_metrics(preds: list, targets: list) -> tuple:
    """Return (CER, Exact Word Accuracy) as floats in [0, 1]."""
    total_edits = 0
    total_chars = 0
    exact_matches = 0
    for p, t in zip(preds, targets):
        total_edits += levenshtein_distance(p, t)
        total_chars += max(1, len(t))
        if p == t:
            exact_matches += 1
    cer = total_edits / max(1, total_chars)
    acc = exact_matches / max(1, len(targets))
    return cer, acc