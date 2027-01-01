# CodeAlpha Machine Learning Internship (`codealpha_tasks`)

Machine learning projects completed for the **CodeAlpha Machine Learning Internship**, organized with task-level source code, environment specs, evaluation artifacts, and interactive local Gradio demos.

## Tasks Overview

| Task | Folder | Summary | Status |
| :--- | :--- | :--- | :--- |
| **Task 2** | [`task2_speech_emotion/`](task2_speech_emotion/) | 7-class Speech Emotion Recognition using frozen **WavLM-Base+** embeddings + PyTorch MLP head (`77.7% ± 6.0%` strict 6-fold unseen-speaker accuracy, `0.770` Macro F1), CLI predictor, and Gradio web app | Completed |
| **Task 3** | [`task3_handwritten_char/`](task3_handwritten_char/) | From-scratch **CRNNv3** handwriting OCR (`6.08%` EMA Val CER, `80.22%` Word Acc, `5.88%` IAM CER), OpenCV multi-line page engine (`5.08%` real-page CER), and **[Live Streamlit Web App](https://scriptlens-ocr.streamlit.app)** (Upload, Camera & Blank Slate Canvas) | Completed |

## Repository Structure

```text
codealpha_tasks/
├── .streamlit/
│   └── config.toml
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
    ├── streamlit_app.py
    ├── assets/
    │   ├── demo_notebook_ui.png
    │   ├── demo_notebook_boxes.png
    │   ├── demo_raw_format.png
    │   └── demo_excel_pbi.png
    ├── src/
    │   ├── model_v3.py
    │   ├── dataset_v3.py
    │   ├── train_v3.py
    │   ├── line_grouping.py
    │   ├── page_ocr_v2.py
    │   ├── page_ocr.py
    │   ├── eval_pages.py
    │   ├── eval_v3_decoding.py
    │   ├── quick_test.py
    │   ├── app.py
    │   ├── build_super_manifest.py
    │   ├── prepare_gnhk.py
    │   ├── model.py
    │   └── dataset.py
    ├── requirements.txt
    └── README.md
```
