# CodeAlpha Machine Learning Internship (`codealpha_tasks`)

Machine learning projects completed for the **CodeAlpha Machine Learning Internship**, organized with task-level source code, environment specs, evaluation artifacts, and documentation.

## Tasks Overview

| Task | Folder | Summary | Status |
| :--- | :--- | :--- | :--- |
| **Task 2** | `task2_speech_emotion/` | Speech Emotion Recognition pipeline & documentation | Completed |
| **Task 3** | `task3_handwritten_char/` | From-scratch **CRNNv3** handwriting OCR (`6.08%` EMA Val CER, `80.22%` Word Acc, `5.88%` IAM CER), OpenCV lined-page OCR (`page_ocr.py`), `quick_test.py`, `eval_pages.py`, and Gradio web app (`app.py`) | Completed |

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