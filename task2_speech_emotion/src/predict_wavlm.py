import argparse
import librosa
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModel

SAMPLE_RATE = 16000
MAX_SECONDS = 6.0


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


class WavLMEmotionPredictor:
    def __init__(self, ckpt_path: str = "outputs/wavlm_head.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)

        self.class_names = ckpt["class_names"]
        mean = ckpt["scaler_mean"]
        scale = ckpt["scaler_scale"]
        self.scaler_mean = mean.detach().cpu().numpy() if hasattr(mean, "detach") else np.asarray(mean, dtype=np.float32)
        self.scaler_scale = scale.detach().cpu().numpy() if hasattr(scale, "detach") else np.asarray(scale, dtype=np.float32)

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(ckpt["model_name"])
        self.backbone = AutoModel.from_pretrained(ckpt["model_name"]).to(self.device).eval()

        self.head = EmotionHead(ckpt["in_dim"], len(self.class_names)).to(self.device)
        self.head.load_state_dict(ckpt["state_dict"])
        self.head.eval()

    def predict(self, audio_path: str) -> dict:
        signal, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        trimmed, _ = librosa.effects.trim(signal, top_db=25)
        signal = trimmed if len(trimmed) > 0 else signal

        max_samples = int(SAMPLE_RATE * MAX_SECONDS)
        if len(signal) < 1600:
            signal = np.pad(signal, (0, 1600 - len(signal)))
        elif len(signal) > max_samples:
            signal = signal[:max_samples]

        with torch.inference_mode():
            inputs = self.feature_extractor(signal, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            out = self.backbone(inputs.input_values.to(self.device), output_hidden_states=True)
            hidden = torch.stack(out.hidden_states, dim=0).mean(dim=0).squeeze(0)
            emb = torch.cat([hidden.mean(dim=0), hidden.std(dim=0, unbiased=False)], dim=0)
            emb_np = emb.cpu().numpy().astype(np.float32)

            emb_scaled = (emb_np - self.scaler_mean) / (self.scaler_scale + 1e-8)
            logits = self.head(torch.tensor(emb_scaled, device=self.device).unsqueeze(0))
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        return {label: float(prob) for label, prob in zip(self.class_names, probs)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict emotion using WavLM + trained classifier head")
    parser.add_argument("--audio", required=True, help="Path to a .wav audio file")
    args = parser.parse_args()

    predictor = WavLMEmotionPredictor()
    scores = predictor.predict(args.audio)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    print(f"\nAudio: {args.audio}")
    for label, prob in ranked[:3]:
        print(f"  {label:<10}: {prob * 100:6.2f}%")