# Task 3: Handwritten Character & Page OCR (`CRNNv3`)

End-to-end handwriting OCR system built from scratch in PyTorch and OpenCV, featuring a **CRNNv3** word recognizer, a classical OpenCV lined-page segmentation pipeline, a 2-stage offline dictionary rescorer, a 1-line drop-folder tester, and a local Gradio web app (Upload, Webcam, and Sketchpad Canvas).

## Model & Benchmarks
- **Architecture:** `CRNNv3` (12.64M parameters, `64×384` grayscale input, STN + CNN backbone + sequence encoder + CTC loss)
- **Training / Validation:** Finalized at Epoch 35 with **6.08% EMA Val CER** and **80.22% Word Accuracy** (IAM unseen test down to **5.88% CER** with beam search + TTA)
- **Real-Page Evaluation (`src/eval_pages.py`):** Tracks both **Raw CTC** and **Lexicon-Corrected** CER/WER across paired page photos + `.txt` ground truth

## Pipeline Highlights (`src/page_ocr.py`)
- **Lighting & Deskew:** Gaussian background flattening + `HoughLinesP` page deskewing ($\pm 12^\circ$) with `minAreaRect` fallback
- **Notebook Line Removal:** `HoughLinesP` ruled-line & margin removal with a `7×2` vertical morphological close to preserve `y`/`p`/`g`/`q` tails
- **Segmentation & Cleanup:** `med_h`-scaled word grouping, tiny-gap line merging, vertical-center line clustering, nested-box filtering, 2nd-percentile contrast checks, and per-word PCA deskewing ($\pm 35^\circ$)
- **Decoding & Post-Processing:** Log-space CTC Prefix Beam Search (`beam_width=10`) + punctuation-aware 2-stage offline dictionary (`wordfreq` Zipf rescoring + `pyspellchecker` fallback with Title-Case/ALL-CAPS proper-noun guardrails)
- **Canvas / Clean-Word Path (`src/app.py`):** Dedicated global-threshold path (`gray < 200`) that avoids hollowing out thick ink on digital images and Sketchpad drawings



## Setup & Usage
```bash
pip install -r requirements.txt

# 1-line drop-folder tester (reads newest image in test_drop/)
python src/quick_test.py
python src/quick_test.py --all

# Real-page CER/WER benchmark
python src/eval_pages.py

# Local Gradio web app (Upload, Webcam, Sketchpad Canvas)
python src/app.py



## Demo Screenshots

### Multi-Line Ruled Notebook OCR (Gradio UI & Word Boxes)
![Notebook UI](assets/demo_notebook_ui.png)
![Notebook Boxes](assets/demo_notebook_boxes.png)

### Handwritten Ink & Dictionary Correction
![Raw Format](assets/demo_raw_format.png)
![Excel vs PBI](assets/demo_excel_pbi.png)