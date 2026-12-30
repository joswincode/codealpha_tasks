import os
import tempfile
import gradio as gr
import numpy as np
import soundfile as sf
from predict_wavlm import WavLMEmotionPredictor

predictor = WavLMEmotionPredictor("outputs/wavlm_head.pt")


def analyze_audio(audio):
    if audio is None:
        return {}, "No audio received. Record for 2-3 seconds or upload a .wav file."

    sr, data = audio
    if data is None or len(data) == 0:
        return {}, "Recording is 0 seconds long. Check browser/Windows microphone permissions."

    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float32)

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        sf.write(tmp_path, data, sr)
        scores = predictor.predict(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    return scores, f"Analyzed {len(data) / sr:.2f}s of audio."


demo = gr.Interface(
    fn=analyze_audio,
    inputs=gr.Audio(
        sources=["microphone", "upload"],
        type="numpy",
        label="Record or Upload Speech (.wav)",
    ),
    outputs=[
        gr.Label(num_top_classes=4, label="Predicted Emotions"),
        gr.Textbox(label="Status"),
    ],
    title="Speech Emotion Recognition (WavLM-Base+)",
    description=(
        "7-class emotion classifier trained on acted studio speech (RAVDESS Speech, "
        "6-fold unseen-speaker CV: 77.7% ± 6.0% accuracy). "
        "Note: Trained on 2 fixed English sentences in studio conditions; live laptop "
        "microphones and spontaneous speech are unreliable due to domain shift."
    ),
)

if __name__ == "__main__":
    demo.launch(share=False)