# CodeAlpha Machine Learning Internship (`codealpha_tasks`)

Machine learning projects completed for the **CodeAlpha Machine Learning Internship**, organized with task-level source code, environment specs, evaluation artifacts, and documentation.

## Tasks Overview

| Task | Folder | Approach | Validation / Split | Status & Key Results |
| :--- | :--- | :--- | :--- | :--- |
| **Task 2: Emotion Recognition from Speech** | `task2_speech_emotion/` | Frozen **WavLM-Base+** embeddings + PyTorch MLP head (benchmarked against MFCC `Conv1D` + `BiLSTM` baselines) | Strict 6-fold actor-disjoint CV (RAVDESS Speech, 24 actors, 1,440 clips, 7 classes) | **77.7% ± 6.0% accuracy** (`0.770 ± 0.060` Macro F1); `outputs/wavlm_head.pt` + Gradio demo |
| **Task 3: Handwritten Character Recognition** | `task3_handwritten_char/` | PyTorch 2D CNN with handwriting-safe affine augmentation (no flips), upright transpose fix, and `1–26` → `0–25` label shift | Stratified train/val split with held-out EMNIST Letters test set (20,800 images, A–Z) | Planned / ready to train (`src/train.py`, `outputs/emnist_cnn.pt`) |

## Repository Structure

```text
codealpha_tasks/
├── README.md
├── .gitignore
├── task2_speech_emotion/
│   ├── src/
│   │   ├── features.py
│   │   ├── train.py
│   │   ├── predict.py
│   │   ├── train_wavlm.py
│   │   ├── predict_wavlm.py
│   │   └── app.py
│   ├── outputs/
│   │   ├── wavlm_head.pt
│   │   ├── label_classes.json
│   │   └── confusion_matrix_wavlm_ravdess_only.png
│   ├── requirements.txt
│   └── README.md
└── task3_handwritten_char/
    ├── src/
    │   └── train.py
    ├── outputs/
    ├── requirements.txt
    └── README.md