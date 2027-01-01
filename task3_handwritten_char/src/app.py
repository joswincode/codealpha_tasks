import cv2
import gradio as gr
import numpy as np


from page_ocr import HAS_WORDFREQ,recognize_word_crop, load_any_ocr_model
from page_ocr_v2 import run_page_ocr

CKPT_PATH = "outputs/crnn_model_v3.pt"
MODEL, IDX_TO_CHAR, DEVICE, IS_V3, IMG_HW = load_any_ocr_model(ckpt_path=CKPT_PATH)


def _extract_rgb(image_input):
    """Handle both plain numpy RGB images and Gradio Sketchpad dicts."""
    if image_input is None:
        return None
    if isinstance(image_input, dict):
        img = image_input.get("composite")
        if img is None:
            return None
    else:
        img = image_input

    arr = np.asarray(img)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if arr.shape[2] == 4:
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        rgb = arr[:, :, :3].astype(np.float32)
        white = np.full_like(rgb, 255.0)
        return np.clip(rgb * alpha + white * (1.0 - alpha), 0, 255).astype(np.uint8)
    return arr[:, :, :3]


def run_clean_canvas_ocr(
    rgb: np.ndarray,
    use_lexicon: bool,
    beam_width: int,
    single_word: bool = True,
):
    """
    Fast, clean path for Blank Canvas drawings and clean white-background word images.
    Skips shadow flattening, adaptive thresholding, and notebook line removal.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    binary = (gray < 200).astype(np.uint8) * 255

    ys, xs = np.where(binary > 0)
    if len(xs) < 15:
        return rgb, "(no ink detected)", "(no ink detected)", "Draw or upload darker ink."

    h, w = gray.shape[:2]
    vis = rgb.copy()

    if single_word:
        x1, x2 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 9)
        y1, y2 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 9)
        boxes = [(x1, y1, x2 - x1, y2 - y1)]
    else:
        # Group letters into words using clean horizontal dilation (no adaptive threshold hollowing)
        ink_h = int(ys.max() - ys.min()) + 1
        dil_w = max(10, int(ink_h * 0.45))
        dil_h = max(6, int(ink_h * 0.35))
        merged = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (dil_w, dil_h)), iterations=1)
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours if cv2.boundingRect(c)[2] >= 8 and cv2.boundingRect(c)[3] >= 10]
        boxes.sort(key=lambda b: b[0])

    raw_words, final_words = [], []
    rescored_n = 0

    for x, y, bw, bh in boxes:
        crop = gray[y : y + bh, x : x + bw]
        final_text, raw_text, conf, changed = recognize_word_crop(
            crop,
            MODEL,
            IDX_TO_CHAR,
            DEVICE,
            IS_V3,
            IMG_HW,
            beam_width=int(beam_width),
            use_lexicon=(bool(use_lexicon) and HAS_WORDFREQ),
        )
        if raw_text:
            raw_words.append(raw_text)
        if final_text:
            final_words.append(final_text)
        if changed:
            rescored_n += 1

        color = (0, 120, 220) if changed else (0, 180, 0)
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(vis, final_text, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    status = f"[Clean Path] Words: {len(boxes)} | Dictionary corrected: {rescored_n} | Device: {DEVICE}"
    return vis, " ".join(raw_words) or "(none)", " ".join(final_words) or "(none)", status


def predict_upload(image_input, use_lexicon: bool, beam_width: int, clean_word_mode: bool):
    rgb = _extract_rgb(image_input)
    if rgb is None:
        return None, "", "", "Upload an image first."

    if clean_word_mode:
        return run_clean_canvas_ocr(rgb, use_lexicon, beam_width, single_word=True)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    final_text, raw_text, vis_bgr, details = run_page_ocr(
        bgr,
        MODEL,
        IDX_TO_CHAR,
        DEVICE,
        IS_V3,
        IMG_HW,
        beam_width=int(beam_width),
        use_lexicon=(bool(use_lexicon) and HAS_WORDFREQ),
    )
    vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
    rescored_n = sum(1 for d in details if d["rescored"])
    status = f"[Page Path] Words: {len(details)} | Dictionary corrected: {rescored_n} | Device: {DEVICE}"
    return vis_rgb, raw_text or "(no text detected)", final_text or "(no text detected)", status


def predict_canvas(image_input, use_lexicon: bool, beam_width: int, multi_word_canvas: bool):
    rgb = _extract_rgb(image_input)
    if rgb is None:
        return None, "", "", "Draw on the canvas first."
    return run_clean_canvas_ocr(rgb, use_lexicon, beam_width, single_word=(not multi_word_canvas))


with gr.Blocks(title="Handwriting OCR — CRNN v3") as demo:
    gr.Markdown(
        "# Handwriting OCR (From-Scratch CRNN v3)\n"
        "Upload a photo, capture from webcam, or write directly on the blank canvas."
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Tabs():
                with gr.Tab("Upload Photo"):
                    upload_in = gr.Image(type="numpy", sources=["upload"], label="Upload Handwritten Photo")
                    clean_word_chk = gr.Checkbox(
                        value=False,
                        label="Single Word / Clean White-Background Image (skips page line-removal)",
                    )
                    upload_btn = gr.Button("Recognize Uploaded Photo", variant="primary")

                with gr.Tab("Webcam / Click Photo"):
                    cam_in = gr.Image(type="numpy", sources=["webcam"], label="Capture from Camera")
                    cam_btn = gr.Button("Recognize Camera Photo", variant="primary")

                with gr.Tab("Draw on Blank Canvas"):
                    canvas_in = gr.Sketchpad(
                        type="numpy",
                        brush=gr.Brush(default_size=6, colors=["#000000"], default_color="#000000"),
                        canvas_size=(700, 260),
                        label="Write Here (Black Ink on White Canvas)",
                    )
                    multi_canvas_chk = gr.Checkbox(value=False, label="Multiple Words on Canvas")
                    draw_btn = gr.Button("Recognize Drawing", variant="primary")

            use_lex = gr.Checkbox(value=True, label="Enable Offline Dictionary Correction (CTC Beam + Spellcheck)")
            beam_slider = gr.Slider(minimum=1, maximum=10, value=10, step=1, label="CTC Beam Width")

        with gr.Column(scale=1):
            vis_out = gr.Image(type="numpy", label="Detected Word Boxes (Green = Raw, Blue = Corrected)")
            raw_out = gr.Textbox(label="Raw CTC Output", lines=3)
            corr_out = gr.Textbox(label="Dictionary-Corrected Output", lines=3)
            status_out = gr.Textbox(label="Status", interactive=False)

    upload_btn.click(
        predict_upload,
        [upload_in, use_lex, beam_slider, clean_word_chk],
        [vis_out, raw_out, corr_out, status_out],
    )
    cam_btn.click(
        lambda img, lex, bw: predict_upload(img, lex, bw, False),
        [cam_in, use_lex, beam_slider],
        [vis_out, raw_out, corr_out, status_out],
    )
    draw_btn.click(
        predict_canvas,
        [canvas_in, use_lex, beam_slider, multi_canvas_chk],
        [vis_out, raw_out, corr_out, status_out],
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)