import json
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import quote_plus

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from streamlit_drawable_canvas import st_canvas

# Ensure `src/` is importable both locally and on Streamlit Cloud
APP_DIR = Path(__file__).resolve().parent
SRC_DIR = APP_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from page_ocr import load_any_ocr_model  # type: ignore
from page_ocr_v2 import run_page_ocr  # type: ignore

# --- Config ---
MODEL_PATH = APP_DIR / "outputs" / "crnn_model_v3.pt"
MODEL_URL = (
    "https://github.com/joswincode/codealpha_tasks/"
    "releases/download/v3-weights/crnn_model_v3.pt"
)
GITHUB_URL = "https://github.com/joswincode/codealpha_tasks"


def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: #090B10;
            color: #F3F4F6;
        }

        #MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stDecoration"] {
            display: none !important;
            visibility: hidden !important;
        }

        .block-container {
            max-width: 1220px;
            padding-top: 1.5rem !important;
            padding-bottom: 4rem !important;
        }

        .stApp {
            background:
                radial-gradient(900px 420px at 15% -5%, rgba(99, 102, 241, 0.14), transparent 60%),
                radial-gradient(700px 380px at 85% 0%, rgba(16, 185, 129, 0.08), transparent 55%),
                #090B10;
        }

        .nav-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 14px 22px;
            background: rgba(17, 21, 32, 0.72);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            margin-bottom: 28px;
        }
        .nav-brand { display: flex; align-items: center; gap: 12px; }
        .nav-logo {
            width: 36px; height: 36px; border-radius: 10px;
            background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 50%, #06B6D4 100%);
            display: flex; align-items: center; justify-content: center;
            font-weight: 800; font-size: 16px; color: #fff;
            box-shadow: 0 0 20px rgba(99, 102, 241, 0.35);
        }
        .nav-title { font-size: 17px; font-weight: 700; letter-spacing: -0.02em; color: #F9FAFB; }
        .nav-badge {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px; padding: 3px 9px; border-radius: 999px;
            background: rgba(99, 102, 241, 0.16);
            border: 1px solid rgba(99, 102, 241, 0.35);
            color: #A5B4FC; margin-left: 4px;
        }
        .nav-links { display: flex; align-items: center; gap: 12px; }
        .nav-pill {
            font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #9CA3AF;
            padding: 6px 12px; border-radius: 10px;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.07);
        }
        .nav-btn {
            text-decoration: none !important; font-size: 13px; font-weight: 600;
            color: #F9FAFB !important; background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.12);
            padding: 7px 14px; border-radius: 10px; transition: all 0.2s ease;
        }
        .nav-btn:hover { background: rgba(99, 102, 241, 0.22); border-color: rgba(99, 102, 241, 0.5); }

        .hero-wrap { text-align: center; max-width: 780px; margin: 0 auto 28px auto; }
        .hero-eyebrow {
            display: inline-block; font-family: 'JetBrains Mono', monospace;
            font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase;
            color: #34D399; background: rgba(16, 185, 129, 0.10);
            border: 1px solid rgba(16, 185, 129, 0.25);
            padding: 5px 14px; border-radius: 999px; margin-bottom: 14px;
        }
        .hero-h1 {
            font-size: clamp(2rem, 4vw, 3rem); font-weight: 800;
            letter-spacing: -0.035em; line-height: 1.12; margin: 0 0 12px 0;
            background: linear-gradient(180deg, #FFFFFF 20%, #9CA3AF 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .hero-sub { font-size: 15.5px; line-height: 1.6; color: #9CA3AF; margin: 0; }

        .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 30px; }
        @media (max-width: 768px) {
            .kpi-grid { grid-template-columns: repeat(2, 1fr); }
            .nav-pill { display: none; }
        }
        .kpi-card {
            background: rgba(17, 21, 32, 0.65);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 14px; padding: 16px 18px;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .kpi-card:hover { border-color: rgba(99, 102, 241, 0.4); transform: translateY(-2px); }
        .kpi-label { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.06em; color: #6B7280; font-weight: 600; margin-bottom: 6px; }
        .kpi-val { font-family: 'JetBrains Mono', monospace; font-size: 22px; font-weight: 700; color: #F9FAFB; }
        .kpi-note { font-size: 12px; color: #818CF8; margin-top: 3px; }

        .panel-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
        .panel-title { font-size: 14px; font-weight: 700; letter-spacing: 0.02em; text-transform: uppercase; color: #D1D5DB; }
        .status-chip {
            font-family: 'JetBrains Mono', monospace; font-size: 11.5px;
            padding: 4px 10px; border-radius: 8px;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.3); color: #34D399;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 8px; background: rgba(17, 21, 32, 0.7);
            padding: 6px; border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.07);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px; padding: 10px 18px; font-weight: 600;
            font-size: 14px; color: #9CA3AF; border: none !important;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #6366F1, #4F46E5) !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
        }
        .stTabs [data-baseweb="tab-highlight"] { display: none !important; }

        [data-testid="stFileUploader"] {
            background: rgba(17, 21, 32, 0.55);
            border: 1.5px dashed rgba(99, 102, 241, 0.4);
            border-radius: 16px; padding: 18px;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #6366F1 0%, #4F46E5 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.14) !important;
            border-radius: 12px !important; padding: 0.7rem 1.4rem !important;
            font-weight: 700 !important; font-size: 15px !important;
            letter-spacing: -0.01em;
            box-shadow: 0 8px 24px rgba(99, 102, 241, 0.32);
            transition: all 0.2s ease !important;
        }
        .stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 28px rgba(99, 102, 241, 0.45);
        }

        .stTextArea textarea {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 15px !important; line-height: 1.6 !important;
            background-color: #0E121B !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 14px !important; color: #F9FAFB !important; padding: 14px !important;
        }
        .stTextArea textarea:focus { border-color: #6366F1 !important; box-shadow: 0 0 0 1px #6366F1 !important; }

        [data-testid="stImage"] img { border-radius: 14px; border: 1px solid rgba(255, 255, 255, 0.08); }

        .arch-footer {
            margin-top: 42px; padding: 22px 26px;
            background: rgba(17, 21, 32, 0.55);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 16px; display: flex; flex-wrap: wrap;
            justify-content: space-between; align-items: center;
            gap: 12px; font-size: 13px; color: #9CA3AF;
        }
        .arch-footer strong { color: #E5E7EB; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Initializing CRNNv3 Neural Engine...")
def get_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        with st.spinner("Downloading CRNNv3 weights (~48 MB, first boot only)..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return load_any_ocr_model(ckpt_path=str(MODEL_PATH))


def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def canvas_rgba_to_pil(rgba: np.ndarray) -> Image.Image | None:
    """Convert canvas RGBA array to crisp white-background RGB PIL image; return None if blank."""
    if rgba is None:
        return None
    img = rgba.astype(np.uint8)
    # Composite onto white background using alpha channel
    if img.shape[-1] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    else:
        rgb = img[:, :, :3]
    # Check if user actually drew any non-white stroke
    if np.all(rgb > 245):
        return None
    return Image.fromarray(rgb)


def render_action_bar(text: str):
    safe_text = json.dumps(text.strip())
    search_url = json.dumps(f"https://www.google.com/search?q={quote_plus(text.strip())}")
    html = f"""
    <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:center; font-family:'Plus Jakarta Sans',sans-serif;">
      <button id="copyBtn" onclick="copyText()" style="
        background:#161B29; color:#E5E7EB; border:1px solid rgba(255,255,255,0.12);
        padding:9px 16px; border-radius:10px; cursor:pointer; font-size:13.5px; font-weight:600;">
        📋 Copy Text
      </button>
      <button onclick="speakText()" style="
        background:#161B29; color:#E5E7EB; border:1px solid rgba(255,255,255,0.12);
        padding:9px 16px; border-radius:10px; cursor:pointer; font-size:13.5px; font-weight:600;">
        🔊 Speak Aloud
      </button>
      <button onclick="window.speechSynthesis.cancel()" style="
        background:rgba(239,68,68,0.12); color:#FCA5A5; border:1px solid rgba(239,68,68,0.3);
        padding:9px 14px; border-radius:10px; cursor:pointer; font-size:13.5px; font-weight:600;">
        ⏹ Stop
      </button>
      <a href={search_url} target="_blank" rel="noopener noreferrer" style="
        text-decoration:none; background:linear-gradient(135deg,#6366F1,#4F46E5); color:#fff;
        padding:9px 18px; border-radius:10px; font-size:13.5px; font-weight:600;
        box-shadow:0 4px 14px rgba(99,102,241,0.35);">
        🔍 Search on Google ↗
      </a>
    </div>
    <script>
      function copyText() {{
        const txt = {safe_text};
        if (!txt) return;
        navigator.clipboard.writeText(txt).then(() => {{
          const btn = document.getElementById('copyBtn');
          btn.innerText = '✓ Copied!';
          btn.style.borderColor = '#34D399';
          btn.style.color = '#34D399';
          setTimeout(() => {{
            btn.innerText = '📋 Copy Text';
            btn.style.borderColor = 'rgba(255,255,255,0.12)';
            btn.style.color = '#E5E7EB';
          }}, 1800);
        }});
      }}
      function speakText() {{
        const txt = {safe_text};
        if (!txt) return;
        window.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(txt);
        u.lang = 'en-US';
        u.rate = 1.0;
        window.speechSynthesis.speak(u);
      }}
    </script>
    """
    components.html(html, height=54)


def main():
    st.set_page_config(
        page_title="ScriptLens · From-Scratch Handwritten Page OCR",
        page_icon="✍️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    if "canvas_key" not in st.session_state:
        st.session_state["canvas_key"] = 0

    model, idx_to_char, device, is_v3, img_hw = get_model()
    device_label = str(device).upper()

    # --- Top Navbar ---
    st.markdown(
        f"""
        <div class="nav-bar">
          <div class="nav-brand">
            <div class="nav-logo">SL</div>
            <div class="nav-title">ScriptLens <span class="nav-badge">CRNNv3 · From Scratch</span></div>
          </div>
          <div class="nav-links">
            <div class="nav-pill">Runtime: {device_label}</div>
            <a class="nav-btn" href="{GITHUB_URL}" target="_blank">GitHub Repo ↗</a>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Hero Section ---
    st.markdown(
        """
        <div class="hero-wrap">
          <div class="hero-eyebrow">Zero Pretrained OCR APIs · Pure PyTorch + OpenCV</div>
          <h1 class="hero-h1">Read Real Handwritten Pages.<br/>Built 100% From Scratch.</h1>
          <p class="hero-sub">
            Upload a notebook photo, snap one with your camera, or write directly on the blank slate.
            Our custom <strong>CRNNv3</strong> (AffineSTN + ResNet-SE + BiLSTM + Transformer) and
            component-based OpenCV segmenter strip ruled lines, isolate words, and decode cursive end-to-end.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- KPI Strip ---
    st.markdown(
        """
        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="kpi-label">Architecture</div>
            <div class="kpi-val">12.64M</div>
            <div class="kpi-note">STN · ResNet-SE · BiLSTM · ViT</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Validation CER</div>
            <div class="kpi-val">6.08%</div>
            <div class="kpi-note">80.22% Exact Word Accuracy</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">IAM Unseen Test</div>
            <div class="kpi-val">5.88%</div>
            <div class="kpi-note">5.08% on Real Notebook Photos</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Training Corpus</div>
            <div class="kpi-val">~1.4M</div>
            <div class="kpi-note">IAM · CVL · GNHK · Kaggle · EMNIST</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Inline Engine Controls ---
    with st.expander("⚙️ Engine Controls (CTC Beam Search & Offline Lexicon)", expanded=False):
        ctrl1, ctrl2 = st.columns([2, 1])
        with ctrl1:
            beam_width = st.slider(
                "CTC Prefix Beam Width (higher = more accurate, slightly slower)",
                min_value=1,
                max_value=10,
                value=5,
            )
        with ctrl2:
            st.write("")
            use_lexicon = st.toggle("Offline Dictionary Rescoring", value=True)

    # --- Input Tabs (Upload, Camera, Blank Slate) ---
    tab_upload, tab_cam, tab_slate = st.tabs(
        ["📤 Upload Notebook Photo", "📷 Camera Capture", "✏️ Draw on Blank Slate"]
    )

    selected_image = None

    with tab_upload:
        uploaded = st.file_uploader(
            "Drop a handwritten page or word photo (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            selected_image = Image.open(uploaded)

    with tab_cam:
        cam_photo = st.camera_input("Hold your handwritten note steady in good lighting")
        if cam_photo is not None:
            selected_image = Image.open(cam_photo)

    with tab_slate:
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            stroke_width = st.slider("Pen Thickness", min_value=2, max_value=16, value=6)
        with c2:
            stroke_color = st.color_picker("Ink Color", value="#111111")
        with c3:
            st.write("")
            if st.button("🧹 Clear Slate", use_container_width=True):
                st.session_state["canvas_key"] += 1
                st.session_state.pop("ocr_vis", None)
                st.rerun()

        canvas_result = st_canvas(
            fill_color="rgba(0, 0, 0, 0)",
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            background_color="#FFFFFF",
            height=280,
            width=760,
            drawing_mode="freedraw",
            update_streamlit=True,
            return_image_data=True,
            key=f"blank_slate_{st.session_state['canvas_key']}",
        )
        drawn_pil = canvas_rgba_to_pil(canvas_result.image_data)
        if drawn_pil is not None:
            selected_image = drawn_pil

    if selected_image is None:
        st.markdown(
            """
            <div class="arch-footer">
              <div><strong>Pipeline:</strong> Illumination Flattening → Multi-Angle Ruled-Line Removal → Connected-Component Baseline Chaining → CRNNv3 (64×384) → CTC Beam + Offline Lexicon</div>
              <div>Built by <strong>Joswin D'Souza</strong> · CodeAlpha ML Internship</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # --- Workspace: Trigger ---
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    run_clicked = st.button(
        "✨ Run Handwriting Recognition",
        type="primary",
        use_container_width=True,
    )

    if run_clicked:
        t0 = time.perf_counter()
        with st.spinner("Removing ruled lines, chaining baselines & decoding words..."):
            bgr = pil_to_bgr(selected_image)
            result = run_page_ocr(
                bgr,
                model,
                idx_to_char,
                device,
                is_v3,
                img_hw,
                beam_width=beam_width,
                use_lexicon=use_lexicon,
            )
            if len(result) == 4:
                full_text, raw_text, vis_bgr, details = result
            else:
                full_text, vis_bgr, details = result
                raw_text = full_text
        elapsed = time.perf_counter() - t0

        st.session_state["ocr_text"] = full_text or ""
        st.session_state["ocr_raw"] = raw_text or ""
        st.session_state["ocr_vis"] = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        st.session_state["ocr_details"] = details or []
        st.session_state["ocr_elapsed"] = elapsed

    # --- Visual Comparison ---
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown(
            '<div class="panel-header"><span class="panel-title">Original Input</span></div>',
            unsafe_allow_html=True,
        )
        st.image(selected_image, use_container_width=True)

    with col2:
        if "ocr_vis" in st.session_state:
            n_words = len(st.session_state["ocr_details"])
            elapsed = st.session_state["ocr_elapsed"]
            st.markdown(
                f'<div class="panel-header">'
                f'<span class="panel-title">Segmented Word Boxes</span>'
                f'<span class="status-chip">{n_words} words · {elapsed:.2f}s</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.image(st.session_state["ocr_vis"], use_container_width=True)
        else:
            st.markdown(
                '<div class="panel-header"><span class="panel-title">Segmented Word Boxes</span></div>',
                unsafe_allow_html=True,
            )
            st.info("Click **✨ Run Handwriting Recognition** above to see detected lines and word boxes.")

    # --- Output & Actions ---
    if "ocr_vis" in st.session_state:
        st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-header"><span class="panel-title">Recognized Text (Editable)</span></div>',
            unsafe_allow_html=True,
        )
        edited_text = st.text_area(
            "Recognized Text",
            value=st.session_state["ocr_text"],
            height=135,
            label_visibility="collapsed",
        )

        act_left, act_right = st.columns([3, 1])
        with act_left:
            render_action_bar(edited_text)
        with act_right:
            st.download_button(
                label="⬇ Download .txt",
                data=edited_text.encode("utf-8"),
                file_name="handwriting_ocr.txt",
                mime="text/plain",
                use_container_width=True,
            )

        with st.expander("🔬 Inspect Raw CTC vs. Dictionary Corrections"):
            if st.session_state.get("ocr_raw"):
                st.caption("Raw CTC Output (before offline dictionary rescoring):")
                st.code(st.session_state["ocr_raw"], language=None)
            details = st.session_state.get("ocr_details", [])
            if details and isinstance(details[0], dict):
                rows = [
                    {
                        "Line": d.get("line", "-"),
                        "Raw CTC": d.get("raw", ""),
                        "Final Word": d.get("text", ""),
                        "Confidence": f"{d.get('conf', 0.0):.2f}",
                        "Corrected": "Yes" if d.get("rescored") else "No",
                    }
                    for d in details
                ]
                st.dataframe(rows, use_container_width=True, hide_index=True)

    # --- Footer ---
    st.markdown(
        """
        <div class="arch-footer">
          <div><strong>Pipeline:</strong> Illumination Flattening → Multi-Angle Ruled-Line Removal → Connected-Component Baseline Chaining → CRNNv3 (64×384) → CTC Beam + Offline Lexicon</div>
          <div>Built by <strong>Joswin D'Souza</strong> · CodeAlpha ML Internship</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()