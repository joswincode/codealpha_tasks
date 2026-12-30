import argparse
import json
import numpy as np
import tensorflow as tf

from features import extract_audio_features


def predict_emotion(
    audio_path: str,
    model_path: str = "outputs/ser_model.keras",
    classes_path: str = "outputs/label_classes.json",
):
    with open(classes_path, "r") as f:
        class_names = json.load(f)
    model = tf.keras.models.load_model(model_path)

    batch = np.expand_dims(extract_audio_features(audio_path), axis=0)
    probs = model.predict(batch, verbose=0)[0]
    top_idx = np.argsort(probs)[::-1][:3]

    print(f"\nAudio: {audio_path}")
    for idx in top_idx:
        print(f"  {class_names[idx]:<10}: {probs[idx] * 100:6.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True, help="Path to a .wav file")
    args = parser.parse_args()
    predict_emotion(args.audio)