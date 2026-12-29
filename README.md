
# Emotion Detection Through Voice 🎙️

A **Machine Learning-based Speech Emotion Recognition (SER) Application** developed using Python, TensorFlow, Librosa, and Streamlit. The application analyzes short voice recordings and predicts the emotion expressed through speech.

Users can upload an existing voice recording or record their speech directly through the browser microphone. The application processes the audio, extracts log-Mel spectrogram features, and uses a trained CNN-LSTM deep learning model to classify the predicted emotion.

The application provides an interactive Graphical User Interface (GUI) displaying the predicted emotion, model confidence, class probabilities, and prediction history.

> **Important:** Emotion predictions are estimates of vocal expression. They are not a diagnosis or a definitive statement about someone's actual emotional state. Model performance depends on training data, recording quality, speaker variation, and environmental conditions.

---

## ✨ Features

- **Audio Upload:** Upload voice recordings in WAV, MP3, M4A, OGG, and FLAC formats.
- **Live Voice Recording:** Record speech directly through the browser microphone.
- **Audio Preprocessing:** Convert audio into mono format and resample it to 22,050 Hz.
- **Feature Extraction:** Generate normalized log-Mel spectrograms from audio recordings.
- **Emotion Recognition:** Classify vocal expressions using a CNN-LSTM deep learning architecture.
- **Model Confidence:** Display the confidence score associated with the predicted emotion.
- **Class Probabilities:** Display probability scores for all supported emotion categories.
- **Prediction History:** Maintain a local CSV file containing previously analyzed predictions.
- **Download Results:** Download prediction history as a CSV file.
- **Interactive GUI:** Provide a user-friendly Streamlit interface for uploading, recording, and analyzing voice samples.
- **Consent-Based Processing:** Ask the speaker to confirm eligibility and consent before analysis.

---

## 🎯 Objectives

- Develop a machine learning model for speech emotion recognition.
- Extract meaningful acoustic features from voice recordings.
- Implement a CNN-LSTM architecture for emotion classification.
- Support both uploaded audio files and live browser recordings.
- Display emotion predictions with confidence scores.
- Provide an interactive GUI for audio analysis.
- Evaluate model performance using classification reports and confusion matrices.

---

## 🧠 Emotion Detection Categories

The application supports emotion categories based on the folder names used in the training dataset.

Example emotion categories include:

| Emotion | Description |
|---|---|
| Angry | Voice expressing anger or frustration |
| Calm | Voice expressing a calm or relaxed state |
| Happy | Voice expressing happiness or excitement |
| Neutral | Voice with relatively neutral vocal expression |
| Sad | Voice expressing sadness |
| Fear | Voice expressing fear or anxiety |
| Disgust | Voice expressing disgust |
| Surprise | Voice expressing surprise |

**Note:** The trained model currently supports `angry`, `calm`, `disgust`, `fear`, `happy`, `neutral`, `sad`, and `surprise`. The actual prediction classes are also determined by the generated `labels.json` file.

---

## 🛠️ Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Deep learning model development and inference |
| CNN | Extraction of spatial patterns from spectrograms |
| LSTM | Learning temporal patterns in audio features |
| Librosa | Audio processing and feature extraction |
| NumPy | Numerical computations |
| Pandas | Dataset handling and prediction history |
| Streamlit | Interactive GUI development |
| Scikit-learn | Dataset splitting and model evaluation |
| SoundFile | Audio file processing |

*The exact dependencies are defined in `requirements.txt`.*

---

## 🧠 Model Architecture

The application uses a **Convolutional Neural Network - Long Short-Term Memory (CNN-LSTM)** architecture for speech emotion recognition.

The model learns relevant patterns from audio spectrograms to classify different vocal expressions.

### Model Workflow

1. Load the uploaded or recorded audio.
2. Convert the audio into mono format.
3. Resample the audio to 22,050 Hz.
4. Trim or pad the recording to a four-second segment.
5. Extract log-Mel spectrogram features.
6. Normalize the extracted features.
7. Pass the features through the trained CNN-LSTM model.
8. Generate emotion class probabilities.
9. Identify the emotion with the highest predicted probability.
10. Display the prediction and confidence score.

### Model Specifications

| Parameter | Specification |
|---|---|
| Model Architecture | CNN-LSTM |
| Input Type | Audio |
| Audio Sampling Rate | 22,050 Hz |
| Audio Channels | Mono |
| Audio Segment Duration | 4 Seconds |
| Feature Extraction | Log-Mel Spectrogram |
| Feature Normalization | Applied |
| Output | Emotion Classification |
| Model Format | Keras (`.keras`) |
| Training Data | TESS and female RAVDESS recordings |
| Training Classes | Angry, Calm, Disgust, Fear, Happy, Neutral, Sad, Surprise |
| Class Imbalance Handling | Balanced class weights |

---

## 📂 Repository Structure

```text
Emotion detection through voice model/
│
├── app.py
├── requirements.txt
├── run_app.sh
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── audio_utils.py
│   ├── model.py
│   ├── predict.py
│   ├── train.py
│   └── dataset/
│       ├── ravdess/
│       │   └── Actor_02/
│       │       └── 03-01-03-...-02.wav
│       └── tess/
│           ├── OAF_angry/
│           ├── YAF_angry/
│           └── ...
│
├── models/
│   ├── emotion_model.keras
│   ├── best_emotion_model.keras
│   └── labels.json
│
└── reports/
    ├── classification_report.txt
    ├── confusion_matrix.json
    └── prediction_history.csv
```

### File Description

| File / Directory | Description |
|---|---|
| `app.py` | Streamlit GUI for audio upload, recording, and prediction results |
| `requirements.txt` | Required Python dependencies |
| `run_app.sh` | Launch helper for macOS/Linux |
| `src/audio_utils.py` | Audio loading, preprocessing, and log-Mel feature extraction |
| `src/model.py` | CNN-LSTM model architecture |
| `src/predict.py` | Model loading and emotion prediction |
| `src/train.py` | Dataset loading, training, validation, and evaluation |
| `src/dataset/` | Contains the TESS and female RAVDESS audio training datasets |
| `models/` | Stores trained models and emotion class labels |
| `reports/` | Stores evaluation results and prediction history |

*The `models/` and `reports/` directories are generated during training or application execution.*

---

## 📊 Dataset Preparation

The model is designed to train using the TESS and female RAVDESS datasets. TESS folders are interpreted by emotion name, while RAVDESS emotion codes and female actor IDs are read from each filename.

### Dataset Directory Structure

The current combined dataset layout is stored under `src/dataset/`:

```text
src/dataset/
│
├── tess/
│   ├── OAF_angry/
│   ├── YAF_angry/
│   ├── OAF_happy/
│   └── YAF_happy/
│
└── ravdess/
    ├── Actor_02/
    ├── Actor_04/
    └── ...
```

### Dataset Requirements

- TESS recordings must be organized into emotion-specific folders such as `OAF_angry` or `YAF_happy`.
- RAVDESS recordings must retain the original filename format so emotion codes and actor IDs can be parsed.
- RAVDESS actor IDs with an even number are used because they represent female speakers in this project.
- TESS and RAVDESS emotion labels are normalized into a shared set: angry, calm, disgust, fear, happy, neutral, sad, and surprise.
- Supported audio formats include WAV, MP3, M4A, OGG, and FLAC.
- Each emotion category should contain at least two usable recordings for the stratified training split.
- Recordings must be labelled correctly.
- Training recordings must be collected and used with appropriate permission and consent.

### Audio Preprocessing

The training pipeline applies the following preprocessing operations:

| Processing Step | Description |
|---|---|
| Audio Loading | Load the input audio recording |
| Channel Conversion | Convert stereo audio into mono |
| Resampling | Resample audio to 22,050 Hz |
| Duration Adjustment | Trim or pad audio to four seconds |
| Feature Extraction | Generate log-Mel spectrograms |
| Normalization | Normalize extracted features |
| Model Input | Prepare features for CNN-LSTM inference |

---

## 🚀 Installation and Setup

Follow the instructions below to configure and run the application locally.

### Prerequisites

- Python 3.10–3.12 recommended.
- Git installed on your system.
- A working microphone for browser-based voice recording.
- Labelled training audio organized in the required directory structure.

### Step 1: Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
```

### Step 2: Navigate to the Project Directory

```bash
cd "Emotion detection through voice model"
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### Step 5: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 6: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🏋️ Model Training

The project includes a dedicated training module that loads labelled audio recordings, extracts acoustic features, trains the CNN-LSTM model, and evaluates its performance.

### Train the Emotion Detection Model

Execute the following command from the project root:

```bash
python -m src.train
```

### Training Outputs

After successful training, the application generates the following files:

| File | Description |
|---|---|
| `models/emotion_model.keras` | Final trained model used by the application |
| `models/best_emotion_model.keras` | Best model checkpoint based on validation performance |
| `models/labels.json` | Stores the emotion class labels and their ordering |
| `reports/classification_report.txt` | Contains per-class precision, recall, and F1-score |
| `reports/confusion_matrix.json` | Stores confusion matrix values and class labels |

The current trained model used 3,520 usable female-speaker recordings across 8 emotion classes. The test set accuracy was 90%.

### Dataset Splitting

The training script performs recording-level dataset splitting into:

- Training Set
- Validation Set
- Testing Set

**Important:** Recording-level splitting does not guarantee speaker independence. If multiple recordings from the same speaker are present, clips from that speaker may appear across different splits.

For more reliable evaluation, use a speaker-independent split based on speaker IDs so that recordings from the same individual do not appear in multiple subsets.

The training pipeline calculates balanced class weights from the training split and applies them during model fitting to reduce the effect of class imbalance.

---

## 🖥️ Running the Application

After installing the dependencies and training the model, start the Streamlit application.

### Step 1: Launch Streamlit

```bash
streamlit run app.py
```

### Step 2: Open the Application

Open the local URL displayed in the terminal.

### Step 3: Select an Input Method

The application provides two input methods:

**Option 1: Upload Voice Note**
- Upload an existing audio recording.
- Supported formats: WAV, MP3, M4A, OGG, FLAC.

**Option 2: Record Voice**
- Allow browser microphone access.
- Record a short speech sample directly through the interface.

### Step 4: Confirm Eligibility and Consent

The interface asks the speaker to confirm that they identify as a woman and have consented to the analysis.

This confirmation is user-provided. The application does not determine a speaker's gender from their voice.

### Step 5: Analyze Voice

Select **Analyze voice** to process the recording and generate the prediction.

### Step 6: View Results

The application displays:

- Predicted emotion.
- Model confidence score.
- Probability distribution across emotion classes.
- Prediction history.

> **Note:** The application requires `models/emotion_model.keras` and `models/labels.json`. Train the model first if these files are missing.

---

## 📈 Prediction Results and Evaluation

The application generates an emotion prediction along with its estimated confidence and class probabilities.

### Example Output

```text
====================================
       EMOTION DETECTION RESULTS
====================================

Predicted Emotion : Happy

Model Confidence : 87.45%

------------------------------------
CLASS PROBABILITIES
------------------------------------

Angry    :  2.10%
Happy    : 87.45%
Neutral  :  5.30%
Sad      :  1.85%
Fear     :  1.20%
Surprise :  1.60%
Disgust  :  0.50%

====================================
```

*Illustrative output only. Actual predictions depend on the trained model and input recording.*

### Evaluation Metrics

The training pipeline generates a classification report containing:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Proportion of positive predictions that are correct for each class.
- **Recall:** Proportion of actual class samples correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Distribution of correct and incorrect class predictions.

These metrics help evaluate the model's performance across different emotion categories.

---

## 🗂️ Prediction History

The application maintains a local prediction history file:

```text
reports/prediction_history.csv
```

### Features

- Stores previously analyzed prediction results.
- Displays the most recent prediction entries.
- Allows users to download the prediction history as a CSV file.
- Maintains a record of analyzed filenames and corresponding predictions.

**Note:** The history file is stored locally on the machine running Streamlit. It should be handled carefully because filenames and prediction records may contain sensitive information.

---

## ⚠️ Important Notes and Limitations

- The training workflow is intended for audio labelled as female speakers.
- Speaker eligibility is confirmed by the user and is not automatically verified.
- The application does not perform gender classification from voice recordings.
- Emotion predictions represent vocal expression patterns, not a person's actual emotional state.
- Model confidence represents an estimated class probability and may not be calibrated.
- Background noise, microphone quality, accent, speaking speed, and recording conditions can affect predictions.
- Very short or unclear recordings may produce unreliable results.
- Training dataset quality and class imbalance can affect model performance.
- Recording-level dataset splitting may cause speaker leakage between training and evaluation sets.

---

## 🔒 Privacy and Responsible Use

- Audio recordings are processed by the application for prediction.
- The application maintains a local CSV prediction history.
- Prediction history includes filenames and should be treated as sensitive data.
- Obtain appropriate consent before collecting or analyzing voice recordings.
- Use appropriately licensed and consent-based training datasets.
- Do not use predictions for psychological diagnosis, employment decisions, profiling, or other consequential decisions.
- Do not interpret the predicted emotion as a verified mental or emotional condition.

---

## 🔮 Future Improvements

- Implement real-time speech emotion recognition.
- Improve classification accuracy through larger and more diverse datasets.
- Introduce speaker-independent dataset splitting.
- Experiment with advanced CNN-LSTM architectures.
- Explore transformer-based speech emotion recognition models.
- Implement noise reduction and audio enhancement.
- Add visualizations for spectrograms and probability distributions.
- Improve model calibration and uncertainty estimation.
- Optimize model inference speed.
- Introduce multilingual speech emotion recognition.

---

## 👨‍💻 Project Information

**Project Name:** Emotion Detection Through Voice

**Domain:** Machine Learning / Deep Learning / Speech Processing

**Programming Language:** Python

**Deep Learning Framework:** TensorFlow / Keras

**Model Architecture:** CNN-LSTM

**Feature Extraction:** Log-Mel Spectrogram

**Audio Processing:** Librosa

**Interface:** Streamlit Web Application

**Input:** Voice Recordings / Browser Microphone

**Output:** Predicted Emotion, Confidence Score, Class Probabilities

---

## 👨‍💻 Author

**Vaibhav Nikam**

Electronics and Telecommunication Engineering Student

GitHub: [VN-18](https://github.com/Vn18dev)

---

## 📜 Disclaimer

This project is developed for educational and experimental purposes only.

The model predicts emotion-related vocal patterns and does not establish a person's actual emotional state, psychological condition, personality, or mental health.

Predictions are estimates and may be inaccurate. Always interpret the results responsibly and respect the privacy and consent of individuals whose recordings are analyzed.
