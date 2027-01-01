# Task 3: Handwritten Character & Page OCR (CRNNv3)

# Task 3: Handwritten Character & Page OCR (`CRNNv3`)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-6366F1?style=for-the-badge&logo=streamlit&logoColor=white)](https://scriptlens-ocr.streamlit.app)
[![Model Weights](https://img.shields.io/badge/Weights-v3--weights%20Release-10B981?style=for-the-badge&logo=github)](https://github.com/joswincode/codealpha_tasks/releases/tag/v3-weights)

> **Try it live in your browser:** [https://scriptlens-ocr.streamlit.app](https://scriptlens-ocr.streamlit.app) *(Upload a notebook photo, use your camera, or write on the Blank Slate canvas — hosted on free CPU tier, so click "Wake up app" if asleep).*

End-to-end handwriting OCR system built from scratch in PyTorch and OpenCV, featuring a **CRNNv3** word recognizer, a component-based multi-line page segmentation engine (`line_grouping.py` + `page_ocr_v2.py`), a 2-stage offline dictionary rescorer, a batch drop-folder tester, and a local Gradio web app (Upload, Webcam, and Sketchpad Canvas).

## Model & Benchmarks

- **Architecture (`src/model_v3.py`):** `CRNNv3` (12.64M parameters, `64×384` grayscale input, `AffineSTN` + `ResNet-SE` backbone + 2-layer BiLSTM + 2-layer Transformer Encoder + CTC loss), trained on a leak-free 5-dataset super-mix (IAM, Kaggle 413k, GNHK, EMNIST ByClass, and CVL).
- **Validation & Test Results:** Finalized at Epoch 35 with **`6.08%` EMA Val CER** and **`80.22%` Exact Word Accuracy** (**`5.88%` CER** on unseen IAM test with beam search + TTA).
- **Real-Page Evaluation (`src/eval_pages.py`):** Achieves **`5.08%` CER** on real 2-line ruled notebook photos and **`8.22%` overall micro CER** across the real-page evaluation set, with clean reading order on 4-line handwritten paragraphs.

## Pipeline Highlights

- **Binarization & Deskew (`src/line_grouping.py`):** Illumination flattening + hysteresis binarization (`binarise`) to preserve faint pen/pencil strokes, paired with projection-sharpness page deskewing (`±12°`).
- **Multi-Angle Ruled & Margin Line Removal:** Sweeps horizontal ruled lines and vertical margin lines across `-4°` to `+4°` and applies vertical morphological repair **only** to erased pixels so descenders (`y`, `p`, `g`, `q`) stay intact without gluing adjacent lines.
- **Component-Based Line & Word Grouping (`src/page_ocr_v2.py`):** Chains connected components into curved/slanted baselines, cuts touching multi-line blobs along a minimum-ink seam, post-assigns floating `i`/`j` dots and punctuation, splits words using x-height body-band gaps, and isolates each word crop by masking out neighboring strokes.
- **Decoding & Post-Processing (`src/page_ocr.py`):** Log-space CTC Prefix Beam Search (`beam_width=10`) + punctuation-aware 2-stage offline dictionary (`wordfreq` Zipf rescoring + `pyspellchecker` fallback with casing guardrails).
- **Canvas / Clean-Word Path (`src/app.py`):** Dedicated global-threshold path (`gray < 200`) for digital images and Sketchpad drawings so thick ink is never hollowed out.

## Setup & Usage

> **Note:** Trained `.pt` checkpoints are excluded from Git via `.gitignore`. Place `crnn_model_v3.pt` in `outputs/` (or train from scratch with `python src/train_v3.py`).

```bash
pip install -r requirements.txt

# 1. Batch drop-folder tester (reads newest or all images in test_drop/)
python src/quick_test.py
python src/quick_test.py --all

# 2. Single-page OCR CLI (saves bounding-box overlay)
python src/page_ocr_v2.py --image path/to/page.jpg --save-vis outputs/page_vis.png

# 3. Real-page CER/WER benchmark
python src/eval_pages.py

# 4. Local Gradio web app (Upload, Webcam, Sketchpad Canvas)
python src/app.py

# Live Streamlit web app (auto-downloads crnn_model_v3.pt from GitHub Releases)
streamlit run streamlit_app.py

# Local Gradio web app (Upload, Webcam, Sketchpad Canvas)
python src/app.py
```

## Demo Screenshots

### Multi-Line Ruled Notebook OCR (Gradio UI & Word Boxes)
![Notebook UI](assets/demo_notebook_ui.png)
![Notebook Boxes](assets/demo_notebook_boxes.png)

### Handwritten Ink & Dictionary Correction
![Raw Format](assets/demo_raw_format.png)
![Excel vs PBI](assets/demo_excel_pbi.png)

## Limitations & Future Work

- Proper nouns and out-of-vocabulary names rely purely on visual stroke accuracy.
- Very tightly spaced short tokens (e.g., `b/w Excel &`) or short vertically cropped margin lines can occasionally merge or appear as edge symbols.
- Planned v4 exploration (separate branch): non-blank CTC confidence calibration, bigram Viterbi beam reranking, and a line-level CRNN (`64×1536`).
