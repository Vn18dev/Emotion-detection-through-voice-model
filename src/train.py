import json
import random
from pathlib import Path

import librosa
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

from src.audio_utils import SAMPLE_RATE, DURATION, make_mel_spectrogram
from src.model import build_model

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "female"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}

def load_dataset():
    X, y = [], []
    for emotion_dir in sorted(p for p in DATA_DIR.iterdir() if p.is_dir()):
        emotion = emotion_dir.name.lower().strip()
        for audio_path in emotion_dir.rglob("*"):
            if audio_path.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            try:
                audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True, duration=DURATION)
                if audio.size < int(0.5 * SAMPLE_RATE):
                    print(f"Skipping short file: {audio_path}")
                    continue
                target_len = int(SAMPLE_RATE * DURATION)
                if len(audio) > target_len:
                    audio = audio[:target_len]
                else:
                    audio = np.pad(audio, (0, target_len - len(audio)))
                peak = np.max(np.abs(audio))
                if peak:
                    audio = audio / peak
                X.append(make_mel_spectrogram(audio, SAMPLE_RATE))
                y.append(emotion)
            except Exception as exc:
                print(f"Skipping {audio_path}: {exc}")
    if not X:
        raise RuntimeError(
            f"No usable audio found. Add audio files under {DATA_DIR}/<emotion>/. "
            "Example: dataset/female/happy/clip001.wav"
        )
    return np.asarray(X, dtype=np.float32), np.asarray(y)

def main():
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset folder missing: {DATA_DIR}")

    print("Loading female-speaker-labelled dataset...")
    X, labels = load_dataset()
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    counts = {str(label): int((labels == label).sum()) for label in sorted(set(labels))}
    print("Class counts:", counts)
    if len(encoder.classes_) < 2:
        raise RuntimeError("At least two emotion folders/classes are required.")
    if min(counts.values()) < 2:
        raise RuntimeError("Each emotion class needs at least two audio files for a stratified split.")

    # Split at recording level. For rigorous research, replace this with a
    # speaker-independent split using speaker IDs so speakers never overlap.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=42, stratify=y_train
    )

    model = build_model(X.shape[1:], len(encoder.classes_))
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_DIR / "best_emotion_model.keras"),
            monitor="val_accuracy", save_best_only=True
        ),
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=16,
        callbacks=callbacks,
        verbose=1,
    )

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    best_path = MODEL_DIR / "best_emotion_model.keras"
    if best_path.exists():
        model = tf.keras.models.load_model(best_path)
    model.save(MODEL_DIR / "emotion_model.keras")
    (MODEL_DIR / "labels.json").write_text(json.dumps(encoder.classes_.tolist(), indent=2))

    probabilities = model.predict(X_test, verbose=0)
    predictions = probabilities.argmax(axis=1)
    report = classification_report(
        y_test, predictions, target_names=encoder.classes_, zero_division=0
    )
    matrix = confusion_matrix(y_test, predictions).tolist()
    (REPORT_DIR / "classification_report.txt").write_text(report)
    (REPORT_DIR / "confusion_matrix.json").write_text(json.dumps({
        "labels": encoder.classes_.tolist(), "matrix": matrix
    }, indent=2))
    print("\nTest classification report:\n", report)
    print("Saved model to models/emotion_model.keras")
    print("Saved evaluation reports to reports/")

if __name__ == "__main__":
    main()
