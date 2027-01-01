# Task 2: Speech Emotion Recognition (SER)

7-class Speech Emotion Recognition (`angry`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, `surprised`) using frozen **WavLM-Base+** speech representations and a lightweight PyTorch classifier head, evaluated with strict **6-fold actor-disjoint cross-validation**.

## Key Results & Experiment Progression

| Experiment | Validation Protocol | Accuracy | Macro F1 | Key Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| Conv1D + BiLSTM (MFCC + Delta + RMS) | Random 80/20 (RAVDESS + TESS) | 88.2% | 0.8821 | Inflated by speaker overlap (2 TESS voices) & validation leakage |
| Conv1D + BiLSTM (MFCC + Delta + RMS) | Unseen actors (Test: Actors 21–24, Val: 17–20) | 44.0% | 0.3571 | True baseline once speaker & validation leakage were removed |
| Conv1D + BiLSTM (Fixed preprocessing & Avg+Max pooling, RAVDESS only) | Unseen actors (Test: Actors 21–24, Val: 17–20) | 46.0% | ~0.44 | Real-audio normalization & pooling fixed silence-padding bias |
| **WavLM-Base+ + MLP Head (RAVDESS only)** | **6-Fold Actor-Disjoint CV (all 24 actors, 1,440 clips)** | **77.7% ± 6.0%** | **0.770 ± 0.060** | **Final model (80.8% on Actors 21–24 vs. 46% MFCC on the same split)** |
| WavLM-Base+ + MLP Head (RAVDESS + TESS) | 6-Fold Actor-Disjoint CV (all 24 RAVDESS actors) | 76.8% ± 5.3% | 0.764 ± 0.054 | Adding 2-speaker TESS made no measurable difference |

- **Strongest emotions (6-fold):** `angry` (0.87 F1), `disgust` (0.84), `neutral` (0.84), `surprised` (0.83)
- **Hardest emotions:** `sad` (0.56 F1) and `happy` (0.69 F1)
- **Confusion Matrix:** `outputs/confusion_matrix_wavlm_ravdess_only.png`

![Confusion Matrix](outputs/confusion_matrix_wavlm_ravdess_only.png)

## Limitations & Real-World Generalization

- **Unseen speakers, not unseen sentences:** RAVDESS actors read only two fixed English sentences, so generalization to arbitrary wording is not measured here.
- **7-class alignment:** RAVDESS `calm` was merged into `neutral` to align with TESS; 7-class scores are not directly comparable to 8-class RAVDESS benchmarks.
- **Microphone domain shift:** Trained on clean studio speech; live recordings on a laptop microphone are unreliable (often collapsing toward `fearful`) due to room acoustics, noise suppression, and delivery differences.
- **Saved checkpoint:** `outputs/wavlm_head.pt` is the Fold 6 head (trained on 16 actors, evaluated on unseen Actors 21–24).

## Setup & Usage

```bash
pip install -r requirements.txt

# 1. Run inference on a .wav file (uses committed outputs/wavlm_head.pt)
python src/predict_wavlm.py --audio path/to/sample.wav

# 2. Launch the local Gradio web demo
python src/app.py

# 3. Retrain from scratch (requires RAVDESS Speech in data/RAVDESS/)
python src/train_wavlm.py
```

## Repository Layout

```text
task2_speech_emotion/
├── src/
│   ├── features.py
│   ├── train.py
│   ├── predict.py
│   ├── train_wavlm.py
│   ├── predict_wavlm.py
│   └── app.py
├── outputs/
│   ├── wavlm_head.pt
│   ├── label_classes.json
│   └── confusion_matrix_wavlm_ravdess_only.png
├── requirements.txt
└── README.md
```