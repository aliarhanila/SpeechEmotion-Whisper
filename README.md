# Whisper-SpeechEmotion

A lightweight **Speech Emotion Recognition (SER)** pipeline that brings acoustic tone and emotion awareness to **OpenAI Whisper (`faster-whisper`)**.

While Whisper excels at transcribing *what* is said, it does not capture *how* it is said. This project pairs Faster-Whisper's timestamped VAD segmentation with a custom 3-channel MFCC **2D CNN** trained on **CREMA-D** to output timestamped transcripts enriched with emotion predictions and probability distributions.

```text
[00.11s - 06.11s] [Neutral %46] (Angry:%24, Happy:%23, Neutral:%46, Sad:%8) | Merhaba, ben ...
```

---

## Architecture & Pipeline

1. **Transcription & Segmentation:** `faster-whisper` (`medium`, `int8_float16` on CUDA) with Silero VAD splits audio into clean speech segments with timestamps.
2. **3-Channel Acoustic Features:** Each segment is processed at `22,050 Hz` using a `2.5s` sliding window (`1.0s` hop). Silence is trimmed (`top_db=25`) **without amplitude normalization** so vocal energy differences between `Angry` and `Neutral` are preserved. Features are stacked as `(40, 108, 3)`:
   - Channel 1: 40 MFCCs
   - Channel 2: First-order Delta ($\Delta$)
   - Channel 3: Second-order Delta ($\Delta^2$)
3. **2D CNN Classifier (`SpeechEmotion_CREMAD_v3`):**
   - 3 Conv2D blocks (`32 → 64 → 128`) with `BatchNormalization`, `ReLU`, `MaxPooling2D`, `SpatialDropout2D` (`0.10`, `0.15`), and `L2(2e-4)` regularization
   - `GlobalAveragePooling2D` + `Dropout(0.35)` + 4-class `Softmax` (`Angry`, `Happy`, `Neutral`, `Sad`)
   - Trained with `AdamW`, `CategoricalCrossentropy(label_smoothing=0.1)`, `ReduceLROnPlateau`, and `EarlyStopping`

---

## Training & Evaluation (CREMA-D)

- **Dataset:** [CREMA-D](https://huggingface.co/datasets/MahiA/CREMA-D) (4 core emotions: `Angry`, `Happy`, `Neutral`, `Sad`)
- **Split:** 3,920 training files (7,840 samples with Gaussian noise augmentation) / 980 validation files
- **Best Validation Accuracy:** **75.82%** (Macro F1: **0.76**)

![Training Results](assets/cremad_training_results.png)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Angry** | 0.88 | 0.78 | 0.83 | 254 |
| **Happy** | 0.74 | 0.72 | 0.73 | 254 |
| **Neutral** | 0.68 | 0.69 | 0.69 | 218 |
| **Sad** | 0.74 | 0.83 | 0.78 | 254 |
| **Accuracy / Macro Avg** | **0.76** | **0.76** | **0.76** | **980** |

---

## Usage

### Run on Google Colab
1. Open `notebooks/Voice_Analysis.ipynb` in Google Colab (T4 GPU recommended).
2. Run the cells in order to mount Google Drive, download CREMA-D, extract 3-channel MFCC features, and train the CNN (or load the pre-trained weights from `models/`).
3. Upload any `.wav`, `.mp3`, or `.m4a` file in the final cell to run combined Whisper + Emotion inference.

### Potential Use Cases
- Adding vocal tone / emotion context to local LLMs and voice assistants
- Call center sentiment & escalation detection
- Automatic highlight extraction from podcasts and streams
- Comparing acoustic emotion vs. text sentiment for irony/sarcasm detection
