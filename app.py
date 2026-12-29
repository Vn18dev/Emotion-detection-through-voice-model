import io
import json
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.graph_objects as go

from src.audio_utils import load_audio, make_mel_spectrogram, SAMPLE_RATE, DURATION, N_MELS, TARGET_FRAMES
from src.model import build_model
from src.predict import load_trained_model, predict_emotion

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "emotion_model.keras"
LABELS_PATH = BASE_DIR / "models" / "labels.json"
HISTORY_PATH = BASE_DIR / "reports" / "prediction_history.csv"

st.set_page_config(page_title="Female Voice Emotion Detection", page_icon="🎙️", layout="centered")

st.title("🎙️ Female Voice Emotion Detection")
st.caption("A machine-learning application for classifying emotions expressed in speech.")

with st.sidebar:
    st.header("About this project")
    st.write("Upload a voice note or record speech, then run the trained emotion classifier.")
    st.markdown("**Supported emotions**")
    st.write("Neutral · Calm · Happy · Sad · Angry · Fearful · Disgust · Surprised")
    st.divider()
    st.caption("Predictions are estimates of vocal expression, not a diagnosis or a definitive statement about someone's feelings.")

st.subheader("1. Provide an audio recording")
upload_tab, record_tab = st.tabs(["Upload voice note", "Record voice"])

audio_bytes = None
audio_name = None

with upload_tab:
    uploaded = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
        help="WAV is recommended for best compatibility."
    )
    if uploaded is not None:
        audio_bytes = uploaded.getvalue()
        audio_name = uploaded.name
        st.audio(audio_bytes)

with record_tab:
    recorded = st.audio_input("Record your voice")
    if recorded is not None:
        audio_bytes = recorded.getvalue()
        audio_name = "microphone_recording.wav"
        st.audio(audio_bytes)

st.subheader("2. Speaker eligibility")
st.info(
    "This project is configured for female-speaker training data. "
    "Please confirm that the speaker voluntarily identifies as a woman. "
    "The application does not infer gender from pitch or voice."
)
speaker_confirmed = st.checkbox("I confirm that the speaker identifies as a woman and has consented to this analysis.")

st.subheader("3. Analyze emotion")
analyze = st.button("Analyze voice", type="primary", use_container_width=True, disabled=(audio_bytes is None))

if analyze:
    if not speaker_confirmed:
        st.error("Please confirm speaker eligibility and consent before analysis.")
        st.stop()

    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        st.error("The trained model was not found. Train it first using: `python -m src.train`.")
        st.code("python -m src.train")
        st.stop()

    try:
        with st.spinner("Processing audio and predicting emotion..."):
            audio, sr = load_audio(io.BytesIO(audio_bytes), target_sr=SAMPLE_RATE, duration=DURATION)
            if len(audio) < int(0.5 * SAMPLE_RATE):
                st.error("The recording is too short. Please provide at least 0.5 seconds of speech.")
                st.stop()

            result = predict_emotion(audio, sr, MODEL_PATH, LABELS_PATH)

        st.success("Analysis completed.")
        st.subheader("Prediction")
        col1, col2 = st.columns(2)
        col1.metric("Detected emotion", result["emotion"].title())
        col2.metric("Model confidence", f'{result["confidence"] * 100:.1f}%')

        labels = list(result["probabilities"].keys())
        values = [result["probabilities"][k] * 100 for k in labels]
        fig = go.Figure(go.Bar(x=values, y=[x.title() for x in labels], orientation="h"))
        fig.update_layout(
            title="Class probabilities",
            xaxis_title="Probability (%)",
            yaxis_title="Emotion",
            xaxis=dict(range=[0, 100]),
            height=360,
            margin=dict(l=20, r=20, t=55, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Audio details")
        st.write(f"**File:** {audio_name}")
        st.write(f"**Sample rate:** {sr} Hz")
        st.write(f"**Analyzed duration:** {len(audio) / sr:.2f} seconds")
        st.audio(audio_bytes)

        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "filename": audio_name,
            "predicted_emotion": result["emotion"],
            "confidence": result["confidence"],
        }
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        new_df = pd.DataFrame([row])
        if HISTORY_PATH.exists():
            new_df.to_csv(HISTORY_PATH, mode="a", header=False, index=False)
        else:
            new_df.to_csv(HISTORY_PATH, index=False)

        st.caption("Confidence is the model's estimated class probability; it is not a calibrated measure unless calibration is separately evaluated.")
    except Exception as exc:
        st.error(f"Could not analyze this recording: {exc}")
        st.caption("Try a clear WAV recording or convert the file to WAV and try again.")

st.divider()
st.subheader("Prediction history")
if HISTORY_PATH.exists():
    history = pd.read_csv(HISTORY_PATH)
    st.dataframe(history.tail(20), use_container_width=True, hide_index=True)
    st.download_button(
        "Download prediction history (CSV)",
        data=history.to_csv(index=False).encode("utf-8"),
        file_name="emotion_prediction_history.csv",
        mime="text/csv",
    )
else:
    st.caption("No predictions have been saved in this session yet.")

st.divider()
st.caption("Academic demonstration. Model quality depends on dataset coverage, recording conditions, language, accent and speaker diversity.")
