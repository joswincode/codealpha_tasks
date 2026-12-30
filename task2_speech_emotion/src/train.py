import argparse
import json
import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from features import (
    augment_signal,
    collect_dataset_paths,
    extract_features_from_signal,
    load_trimmed_audio,
)

tf.keras.utils.set_random_seed(42)
os.makedirs("outputs", exist_ok=True)


def actor_id(path: str) -> int:
    """Return RAVDESS actor ID (1..24), or 0 for TESS clips."""
    parts = Path(path).stem.split("-")
    return int(parts[-1]) if len(parts) == 7 else 0


def build_feature_matrix(file_paths, labels, split_name: str, augment: bool = False):
    """Extract features from file paths; optionally add 1 augmented copy per training clip."""
    X_list, y_list = [], []
    rng = np.random.default_rng(42)

    for idx, (path, label) in enumerate(zip(file_paths, labels), start=1):
        signal = load_trimmed_audio(path)
        X_list.append(extract_features_from_signal(signal))
        y_list.append(label)

        if augment:
            aug_sig = augment_signal(signal, rng)
            X_list.append(extract_features_from_signal(aug_sig))
            y_list.append(label)

        if idx % 500 == 0 or idx == len(file_paths):
            print(f"  Processed {idx}/{len(file_paths)} {split_name} clips...")

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)


def build_ser_model(input_shape: tuple, num_classes: int) -> tf.keras.Model:
    """3-block Conv1D + BiLSTM (return_sequences=True) with Avg+Max pooling."""
    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Conv1D(64, kernel_size=5, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    x = tf.keras.layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    x = tf.keras.layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    seq = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(64, return_sequences=True)
    )(x)
    avg_pool = tf.keras.layers.GlobalAveragePooling1D()(seq)
    max_pool = tf.keras.layers.GlobalMaxPooling1D()(seq)
    x = tf.keras.layers.Concatenate()([avg_pool, max_pool])
    x = tf.keras.layers.Dropout(0.35)(x)

    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="ser_conv_bilstm_pooled")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_confusion_matrix(y_true, y_pred, class_names, save_path="outputs/confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Speech Emotion Recognition — Unseen RAVDESS Speakers (Actors 21–24)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main(include_tess: bool = True):
    paths, y_raw = collect_dataset_paths("data/RAVDESS", "data/TESS", include_tess=include_tess)

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    class_names = list(encoder.classes_)

    with open("outputs/label_classes.json", "w") as f:
        json.dump(class_names, f)

    # Strict actor-disjoint split:
    # Train = RAVDESS Actors 1-16 (+ TESS if enabled) | Val = Actors 17-20 | Test = Actors 21-24
    actors = np.array([actor_id(p) for p in paths])
    test_m = np.isin(actors, [21, 22, 23, 24])
    val_m = np.isin(actors, [17, 18, 19, 20])
    train_m = ~(test_m | val_m)

    train_paths, y_train_raw = paths[train_m], y[train_m]
    val_paths, y_val_raw = paths[val_m], y[val_m]
    test_paths, y_test_raw = paths[test_m], y[test_m]

    print(
        f"Split sizes -> Train: {len(train_paths)} "
        f"(RAVDESS: {np.sum(actors[train_m] > 0)}, TESS: {np.sum(actors[train_m] == 0)}) | "
        f"Val (Actors 17-20): {len(val_paths)} | "
        f"Test (Actors 21-24): {len(test_paths)}"
    )

    print("Extracting training features (with real-audio augmentation)...")
    X_train, y_train = build_feature_matrix(train_paths, y_train_raw, split_name="train", augment=True)

    print("Extracting validation features...")
    X_val, y_val = build_feature_matrix(val_paths, y_val_raw, split_name="val", augment=False)

    print("Extracting unseen-speaker test features...")
    X_test, y_test = build_feature_matrix(test_paths, y_test_raw, split_name="test", augment=False)

    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(enumerate(weights))

    model = build_ser_model(X_train.shape[1:], len(class_names))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    val_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
    print(f"\nVal Macro F1 (Actors 17-20):  {f1_score(y_val, val_pred, average='macro'):.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Test Macro F1 (Actors 21-24): {macro_f1:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=class_names))

    model.save("outputs/ser_model.keras")
    save_confusion_matrix(y_test, y_pred, class_names)
    print("Saved model and confusion matrix to outputs/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SER model on unseen-speaker split")
    parser.add_argument("--no-tess", action="store_true", help="Train on RAVDESS Speech only (Actors 1-16)")
    args = parser.parse_args()
    main(include_tess=not args.no_tess)