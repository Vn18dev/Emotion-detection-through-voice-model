import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from src.audio_utils import make_mel_spectrogram, SAMPLE_RATE

def load_trained_model(model_path, labels_path):
    model = tf.keras.models.load_model(model_path)
    labels = json.loads(Path(labels_path).read_text())
    return model, labels

def predict_emotion(audio, sr, model_path, labels_path):
    model, labels = load_trained_model(model_path, labels_path)
    features = make_mel_spectrogram(audio, sr)
    probabilities = model.predict(np.expand_dims(features, axis=0), verbose=0)[0]
    order = np.argsort(probabilities)[::-1]
    probability_map = {labels[i]: float(probabilities[i]) for i in order}
    best_index = int(np.argmax(probabilities))
    return {
        "emotion": labels[best_index],
        "confidence": float(probabilities[best_index]),
        "probabilities": probability_map,
    }
