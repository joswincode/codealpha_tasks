import glob
import os
import librosa
import numpy as np

SAMPLE_RATE = 22050
DURATION = 3.0
SAMPLES_PER_CLIP = int(SAMPLE_RATE * DURATION)
HOP_LENGTH = 512
MAX_FRAMES = 1 + (SAMPLES_PER_CLIP // HOP_LENGTH)  # 130 frames for 3.0s
N_MFCC = 40

# Merge RAVDESS "calm" (02) into "neutral" so RAVDESS and TESS share 7 exact classes
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

TESS_EMOTIONS = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fearful",
    "happy": "happy",
    "neutral": "neutral",
    "ps": "surprised",
    "sad": "sad",
}


def load_trimmed_audio(file_path: str) -> np.ndarray:
    """Load mono audio, trim leading/trailing silence, and cap at 3.0s (no zero-padding yet)."""
    raw, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    trimmed, _ = librosa.effects.trim(raw, top_db=25)
    signal = trimmed if len(trimmed) > 0 else raw

    if len(signal) > SAMPLES_PER_CLIP:
        signal = signal[:SAMPLES_PER_CLIP]
    return signal.astype(np.float32)


def augment_signal(signal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training-only augmentation applied to real speech before feature extraction/padding."""
    aug = signal.copy()
    mode = int(rng.integers(0, 3))

    if mode == 0:
        # Pitch shift (+/- 2 semitones)
        n_steps = float(rng.uniform(-2.0, 2.0))
        aug = librosa.effects.pitch_shift(y=aug, sr=SAMPLE_RATE, n_steps=n_steps)
    elif mode == 1:
        # Speed perturbation (0.9x to 1.1x)
        rate = float(rng.uniform(0.9, 1.1))
        aug = librosa.effects.time_stretch(y=aug, rate=rate)
    else:
        # Slight loudness variation
        gain = float(rng.uniform(0.85, 1.15))
        aug = aug * gain

    # Subtle background noise on real speech only
    noise_amp = float(rng.uniform(0.003, 0.012)) * (np.max(np.abs(aug)) + 1e-8)
    aug = aug + noise_amp * rng.normal(size=aug.shape)

    if len(aug) > SAMPLES_PER_CLIP:
        aug = aug[:SAMPLES_PER_CLIP]
    return aug.astype(np.float32)


def extract_features_from_signal(signal: np.ndarray) -> np.ndarray:
    """
    Extract 40 MFCCs + 40 Delta MFCCs + 1 RMS energy on real audio,
    z-score normalize each channel over real frames only, then zero-pad to (MAX_FRAMES, 81).
    """
    min_samples = 3 * HOP_LENGTH
    if len(signal) < min_samples:
        signal = np.pad(signal, (0, min_samples - len(signal)), mode="constant")

    mfcc = librosa.feature.mfcc(y=signal, sr=SAMPLE_RATE, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    n_frames = mfcc.shape[1]
    delta_width = min(9, n_frames if n_frames % 2 == 1 else n_frames - 1)
    delta = librosa.feature.delta(mfcc, width=max(3, delta_width))
    rms = librosa.feature.rms(y=signal, hop_length=HOP_LENGTH)

    features = np.vstack([mfcc, delta, rms])  # (81, n_frames)

    # Standardize each channel on real speech frames BEFORE zero-padding
    mean = np.mean(features, axis=1, keepdims=True)
    std = np.std(features, axis=1, keepdims=True) + 1e-8
    features = ((features - mean) / std).T  # (n_frames, 81)

    if features.shape[0] >= MAX_FRAMES:
        features = features[:MAX_FRAMES]
    else:
        pad_frames = MAX_FRAMES - features.shape[0]
        features = np.pad(features, ((0, pad_frames), (0, 0)), mode="constant")

    return features.astype(np.float32)


def extract_audio_features(file_path: str) -> np.ndarray:
    """Load, trim, normalize, and pad acoustic features for a single audio clip."""
    signal = load_trimmed_audio(file_path)
    return extract_features_from_signal(signal)


def collect_dataset_paths(
    ravdess_dir: str = "data/RAVDESS",
    tess_dir: str = "data/TESS",
    include_tess: bool = True,
):
    """Collect deduplicated (file_path, emotion_label) pairs from RAVDESS Speech (and optionally TESS)."""
    paths, labels = [], []

    # 1. Scan RAVDESS Speech files only (parts[1] == "01"), deduplicated by filename
    rav_files = sorted(glob.glob(os.path.join(ravdess_dir, "**", "*.wav"), recursive=True))
    seen_rav = set()
    rav_count = 0
    for path in rav_files:
        fname = os.path.basename(path).lower()
        if fname in seen_rav:
            continue
        parts = fname.replace(".wav", "").split("-")
        if len(parts) == 7 and parts[1] == "01" and parts[2] in RAVDESS_EMOTIONS:
            seen_rav.add(fname)
            paths.append(path)
            labels.append(RAVDESS_EMOTIONS[parts[2]])
            rav_count += 1

    # 2. Optionally scan TESS files, deduplicated by filename
    tess_count = 0
    if include_tess:
        tess_files = sorted(glob.glob(os.path.join(tess_dir, "**", "*.wav"), recursive=True))
        seen_tess = set()
        for path in tess_files:
            fname = os.path.basename(path).lower()
            if fname in seen_tess:
                continue
            emotion_token = fname.replace(".wav", "").split("_")[-1]
            if emotion_token in TESS_EMOTIONS:
                seen_tess.add(fname)
                paths.append(path)
                labels.append(TESS_EMOTIONS[emotion_token])
                tess_count += 1

    print(f"Loaded paths -> RAVDESS: {rav_count} clips | TESS: {tess_count} clips | Total: {len(paths)}")
    if rav_count == 0 or (include_tess and tess_count == 0):
        raise FileNotFoundError(
            f"Missing audio files (RAVDESS={rav_count}, TESS={tess_count}). "
            "Check data/RAVDESS and data/TESS folders."
        )
    return np.array(paths), np.array(labels)