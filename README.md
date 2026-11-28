# Mini Emotion AI 🙂😠😮

Mini project for recognizing **facial emotions** with a CNN (TensorFlow/Keras). It's a scaled-down version of Project 1 "Emotion AI" from the Udemy course *Modern Artificial Intelligence Masterclass: Build 6 Projects*. The repo also includes two supporting tools: a **face pre-labeling** tool (MediaPipe) and a **job-hunting agent** that runs on free AI APIs.

> Dự án nhỏ nhận diện cảm xúc khuôn mặt bằng CNN, kèm công cụ gán nhãn trước bằng MediaPipe và agent săn việc dùng API AI miễn phí.

## Contents

| File | Purpose |
|---|---|
| `mini_emotion_ai.py` | Train a small CNN to classify emotions from 48×48 grayscale images (FER-style CSV). Built to run on Google Colab. |
| `prelabel_faces.py` | Auto-detect 478 face landmarks + the 15 Kaggle-style keypoints with MediaPipe, export CSV/JSON + preview images for **human review**. |
| `job_agent.py` | Agent that searches the web for AI / data-labeling jobs, filters out scams, and summarizes them as a table. Uses **Gemini (free)** and falls back to **Groq** when the quota runs out. |

## 1. Mini Emotion AI (`mini_emotion_ai.py`)

**Pipeline:** CSV pixels → 48×48 images → normalize → augmentation (flip/rotate/contrast) → CNN 3 blocks (Conv-BN-Pool) → softmax → evaluate (classification report, confusion matrix).

**Run on Google Colab**
1. Runtime → Change runtime type → **GPU (T4)**.
2. Upload the emotion CSV (columns `emotion`, `pixels`), e.g. FER2013 or the course file, to Google Drive.
3. Edit `CSV_PATH`, then run each `# %%` block as a separate cell.

Expected accuracy: ~55–65% (FER is a hard dataset; human accuracy is ~65%).

## 2. Face pre-labeling (`prelabel_faces.py`)

```bash
pip install mediapipe opencv-python numpy
python prelabel_faces.py path/to/images --out output_labels
```
Outputs `keypoints_15.csv` (same format as the Kaggle Facial Keypoints dataset), one JSON per image (478 landmarks, blendshapes, *suggested* emotion), preview images, and a list of images with no detected face. The model file (~4 MB) is downloaded automatically on first run.

⚠️ Labels are **machine suggestions** and must be reviewed by a person. Only use this on projects that allow automated tools.

## 3. Job-hunting agent (`job_agent.py`)

```bash
pip install -r requirements.txt
# PowerShell
$env:GEMINI_API_KEY="..."   # https://aistudio.google.com (free)
$env:GROQ_API_KEY="..."     # https://console.groq.com   (free, optional fallback)
python job_agent.py
```
- Web search: DuckDuckGo (no key needed).
- LLM: Gemini → automatically switches to Groq on HTTP 429 (quota exceeded).
- Change models via `GEMINI_MODEL` / `GROQ_MODEL` if a free model is renamed.
- Results are saved to `jobs_YYYY-MM-DD.md`.

## Install everything

```bash
pip install -r requirements.txt
```

## Tech stack
Python · TensorFlow/Keras · scikit-learn · OpenCV · MediaPipe · OpenAI-compatible APIs (Gemini, Groq)

## Notes
- **Never commit API keys.** Keys are read from environment variables. `.env` and data files (`*.csv`) are ignored by `.gitignore`.
- Free API tiers may use your prompts to improve their products. Don't send private or customer data.

## License
MIT
