# Cyber-Shield AI Service

A FastAPI microservice that analyzes cybercrime reports (text, image and video evidence) and returns a threat label, a confidence score and a **LOW / MEDIUM / HIGH** risk level with guidance for the investigator.

This is the AI part of **Cyber-Shield**, a team project (an anonymous cybercrime-reporting mobile app with a NestJS backend). I built this service; the mobile app and backend were built by my teammates and are **not** included here.

> **Status: working prototype, evaluated on a small set.**
> See [Evaluation results](#evaluation-results) and [Known limitations](#known-limitations). The API currently uses the keyword path only.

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

## Evaluate

```bash
python eval/evaluate.py --no-model       # keywords only (fast, no download)
python eval/evaluate.py --compare-base   # keywords vs. XNLI model vs. combined vs. xlm-roberta-base
```

Writes `eval/results.md` (accuracy, macro-F1, per-label precision/recall, confusion matrix, easy vs. hard cases, Arabic vs. English) and `eval/predictions.csv`. The first model run downloads about 0.5 GB.

## Configuration (environment variables)

| Variable | Purpose |
|---|---|
| `ALLOWED_MEDIA_HOSTS` | Comma-separated hosts the service may download media from, e.g. `192.168.1.20` for local development. If unset, only public addresses are allowed. |
| `CORS_ORIGINS` | Comma-separated browser origins allowed by CORS. Empty by default (the backend calls this service server-to-server). |

## Evaluation results

Measured on a small hand-written set (40 examples: 20 Arabic, 20 English, 10 marked hard). The numbers are indicative, not a benchmark: one example is 2.5 points.

| Mode | Accuracy | Macro-F1 | Easy acc. | Hard acc. | Arabic acc. | English acc. |
|---|---|---|---|---|---|---|
| Keywords only (used by the API) | 45% | 0.39 | 53% | 20% | 50% | 40% |
| Zero-shot model only | 30% | 0.25 | 27% | 40% | 35% | 25% |
| Keywords + model | 45% | 0.38 | 47% | 40% | 55% | 35% |

What happened along the way:

1. First run, short label phrases ("a blackmail threat"): the zero-shot model collapsed to one class (20% accuracy, macro-F1 0.07; combined 28%, worse than keywords alone). A sanity check showed the model itself works (entailment 0.95 and contradiction 0.99 on a clear pair), so the problem was the label wording.
2. Labels rewritten as full statements about the writer ("The writer is threatening to expose private information..."): model only 30%, combined matched keywords at 42%.
3. Fixed a bug where keywords were compared with the normalized text without being normalized themselves, plus a missing comma that merged two keywords: keywords 42% to 45%.

Reading the table: the combined mode ties the keywords on overall accuracy. It gains 2 hard cases and loses 2 easy ones, so it is a trade-off, not a win. The label wording was tuned on this same set, so the model numbers are optimistic. The API stays on keywords until a larger set shows a clear gain.

## Known limitations

These are things I know are not right yet, listed so nobody mistakes this for a finished system:

- **Zero-shot model is experimental:** the original `xlm-roberta-base` is not trained for NLI (required for zero-shot classification), so it was replaced with `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli`. It is evaluated above but did not beat the keyword baseline overall. `POST /analyze` calls the text analyzer with `use_model=False`, so the API path is keyword-based. **Planned:** larger test set, then decide whether to enable the model.
- **Deepfake score is a heuristic, not a detector:** it uses a generic ImageNet classifier (`microsoft/resnet-50`) and reports `1 − top confidence`. It must not be treated as deepfake detection. **Planned:** replace with a model trained for that task.
- **Tiny evaluation set:** `eval/test_cases.csv` has 40 hand-written examples (20 Arabic, 20 English). It is enough to compare approaches, not to claim real-world accuracy. **Planned:** more examples, ideally written by several people and in more dialects.
- **Service hardening (partial):** media URLs are restricted to http(s) public hosts (or an explicit `ALLOWED_MEDIA_HOSTS` list) with size limits and no redirects, and CORS is closed by default. DNS rebinding is not fully mitigated (prefer the allowlist), and there is no authentication or rate limiting yet. Not ready for public exposure.
- **Other known issues:** the temporary video file is only deleted on success; image and video analysis are synchronous inside an async endpoint and can block the service; the 500 response returns the raw error message.

## Next steps

1. Grow the test set (100+ examples, several authors) and re-measure before enabling the model in the API.
2. Replace the zero-shot checkpoint and the deepfake heuristic.
3. Add authentication, rate limiting and tests.

## Credits

Developed as part of the Cyber-Shield team project. Backend and mobile app: my teammates.
