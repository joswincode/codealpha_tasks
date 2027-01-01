import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AffineSTN(nn.Module):
    """Bounded Spatial Transformer Network (from scratch) to auto-deskew and un-slant text crops."""

    def __init__(self):
        super().__init__()
        self.localization = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 6)),
        )
        self.fc_loc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 6, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 6),
        )
        # Initialize strictly to identity transform so early training is 100% stable
        nn.init.zeros_(self.fc_loc[-1].weight)
        nn.init.zeros_(self.fc_loc[-1].bias)
        self.register_buffer("identity", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        # Run grid_sample in float32 to prevent AMP half-precision artifacts
        with torch.amp.autocast("cuda", enabled=False):
            x_f = x.float()
            delta = 0.25 * torch.tanh(self.fc_loc(self.localization(x_f)))
            theta = (self.identity.unsqueeze(0) + delta).view(-1, 2, 3)
            grid = F.affine_grid(theta, x_f.size(), align_corners=False)
            warped = F.grid_sample(x_f, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return warped.to(orig_dtype)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention: suppresses ruled lines/noise, amplifies ink strokes."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResSEBlock(nn.Module):
    """Residual convolutional block with SE channel attention (trained from scratch)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.act(out + self.shortcut(x))


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class CRNNv3(nn.Module):
    """
    Competition From-Scratch OCR Architecture:
    Input (B, 1, 64, 384) -> AffineSTN -> ResNet-SE Backbone -> (B, 96, 256)
    -> 2-Layer BiLSTM (local strokes) -> 2-Layer Transformer Encoder (global word context)
    -> CTC Log-Probabilities (T=96, B, num_classes).
    """

    def __init__(self, num_classes: int, d_model: int = 256, dropout: float = 0.2):
        super().__init__()
        self.stn = AffineSTN()

        self.backbone = nn.Sequential(
            # Stem: 64 x 384 -> 64 x 384
            nn.Conv2d(1, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            # Stage 1: -> 32 x 192
            nn.MaxPool2d((2, 2)),
            ResSEBlock(48, 64),
            ResSEBlock(64, 64),
            # Stage 2: -> 16 x 96
            nn.MaxPool2d((2, 2)),
            ResSEBlock(64, 128),
            ResSEBlock(128, 128),
            # Stage 3: height-only pool -> 8 x 96
            nn.MaxPool2d((2, 1)),
            ResSEBlock(128, 256),
            ResSEBlock(256, 256),
            # Stage 4: height-only pool -> 4 x 96
            nn.MaxPool2d((2, 1)),
            ResSEBlock(256, 384),
            ResSEBlock(384, 384),
            # Collapse height 4 -> 1 while preserving 96 horizontal steps
            nn.Conv2d(384, d_model, kernel_size=(4, 1), bias=False),
            nn.BatchNorm2d(d_model),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.15),
        )

        # Local sequential stroke modeling
        self.bilstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.lstm_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        # Global word-level self-attention
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=256)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stn(x)
        feat = self.backbone(x)  # (B, d_model, 1, T=96)
        seq = feat.squeeze(2).permute(0, 2, 1)  # (B, T, d_model)

        lstm_out, _ = self.bilstm(seq)
        seq = seq + self.lstm_proj(lstm_out)
        seq = self.transformer(self.pos_enc(seq))

        logits = self.head(seq)  # (B, T, C)
        return F.log_softmax(logits.permute(1, 0, 2), dim=2)  # (T, B, C)


def ctc_greedy_decode(log_probs: torch.Tensor, idx_to_char: dict, blank_idx: int = 0) -> list[str]:
    best_paths = log_probs.argmax(dim=2).permute(1, 0).cpu().tolist()
    decoded = []
    for path in best_paths:
        chars = []
        prev = blank_idx
        for idx in path:
            if idx != blank_idx and idx != prev:
                ch = idx_to_char.get(idx, "")
                if ch:
                    chars.append(ch)
            prev = idx
        decoded.append("".join(chars))
    return decoded


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_ocr_metrics(preds: list[str], targets: list[str]) -> tuple[float, float]:
    total_edits, total_chars, exact_matches = 0, 0, 0
    for p, t in zip(preds, targets):
        total_edits += levenshtein_distance(p, t)
        total_chars += max(1, len(t))
        if p == t:
            exact_matches += 1
    cer = total_edits / max(1, total_chars)
    word_acc = exact_matches / max(1, len(targets))
    return cer, word_acc