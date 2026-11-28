# Cyber-Shield AI Service

A FastAPI microservice that analyzes cybercrime reports (text, image and video evidence) and returns a threat label, a confidence score and a **LOW / MEDIUM / HIGH** risk level with guidance for the investigator.

This is the AI part of **Cyber-Shield**, a team project (an anonymous cybercrime-reporting mobile app with a NestJS backend). I built this service; the mobile app and backend were built by my teammates and are **not** included here.

> **Status: initial version, not yet evaluated.**
> No accuracy figures are claimed. See [Known limitations](#known-limitations).

## What it does

| Stage | File | Approach |
|---|---|---|
| Text threat classification | `nlp/text_analyzer.py` | Multilingual keyword scan (Arabic/English) combined with a zero-shot classifier (`transformers` pipeline) over: blackmail, fraud, harassment, impersonation, safe |
| Text from images | `media/image_analyzer.py` | EasyOCR (Arabic + English) with OpenCV preprocessing (denoising, adaptive threshold) and blur detection |
| Video analysis | `media/video_analyzer.py` | Frame sampling with OpenCV, OCR on frames, NSFW classification (`Falconsai/nsfw_image_detection`), experimental deepfake heuristic |
| Risk scoring | `classifier/threat_classifier.py` | Weighted score → LOW (0–30) / MEDIUM (31–60) / HIGH (61+), evidence strength, and forced-HIGH rules (e.g. explicit content) |
| API | `main.py` | `GET /`, `GET /health`, `POST /analyze` |

### `POST /analyze`

Request: `report_id`, and any of `text`, `image_url`, `video_url`.
Response: `threat_level`, `label`, `confidence`, `evidence_strength`, `risk_factors`, `recommendations`, `extracted_text`, `is_deepfake`, `is_explicit`, `score` (plus Arabic labels for the app).

## Run locally

```bash
python -m venv venv
venv\Scripts\activate        # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
uvicorn main:app --port 8000 --reload
```

Models are downloaded on first use (large: `torch`, `transformers`, EasyOCR). Interactive docs at `http://localhost:8000/docs`.

## Known limitations

These are things I know are not right yet, listed so nobody mistakes this for a finished system:

- **Zero-shot model:** the text classifier uses `xlm-roberta-base` through the zero-shot pipeline. That checkpoint is not trained for NLI, which zero-shot classification relies on, so its scores are unreliable. Keywords carry most of the signal. **Planned:** switch to an NLI-trained multilingual model (e.g. an XNLI checkpoint) and measure it.
- **Deepfake score is a heuristic, not a detector:** it uses a generic ImageNet classifier (`microsoft/resnet-50`) and reports `1 − top confidence`. It must not be treated as deepfake detection. **Planned:** replace with a model trained for that task.
- **No evaluation yet:** no labeled test set, no accuracy numbers. **Planned:** a small bilingual (Arabic/English) labeled set, compared against a keyword-only baseline.
- **Service hardening:** `image_url` / `video_url` are fetched as given (needs URL validation and size limits), and CORS is open. Not ready for public exposure.

## Next steps

1. Build a small labeled test set and report results.
2. Replace the zero-shot checkpoint and the deepfake heuristic.
3. Add input validation, size limits and tests.

## Credits

Developed as part of the Cyber-Shield team project. Backend and mobile app: my teammates.
