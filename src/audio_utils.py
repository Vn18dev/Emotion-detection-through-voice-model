from pathlib import Path
import numpy as np
import librosa

SAMPLE_RATE = 22050
DURATION = 4.0
N_MELS = 128
TARGET_FRAMES = 256

def load_audio(source, target_sr=SAMPLE_RATE, duration=DURATION):
    """Load audio, convert to mono, resample and fit to a fixed duration."""
    y, sr = librosa.load(source, sr=target_sr, mono=True)
    if y.size == 0:
        raise ValueError("The audio file is empty or could not be decoded.")
    target_length = int(target_sr * duration)
    if len(y) > target_length:
        y = y[:target_length]
    elif len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)))
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak
    return y.astype(np.float32), target_sr

def make_mel_spectrogram(y, sr=SAMPLE_RATE):
    """Return a normalized fixed-size log-Mel spectrogram."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=N_MELS, fmax=sr // 2
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # Fixed frame count keeps the neural-network input shape consistent.
    if log_mel.shape[1] > TARGET_FRAMES:
        log_mel = log_mel[:, :TARGET_FRAMES]
    elif log_mel.shape[1] < TARGET_FRAMES:
        log_mel = np.pad(log_mel, ((0, 0), (0, TARGET_FRAMES - log_mel.shape[1])))
    # Per-recording normalization.
    mean, std = float(log_mel.mean()), float(log_mel.std())
    log_mel = (log_mel - mean) / (std + 1e-6)
    return log_mel.astype(np.float32)[..., np.newaxis]
