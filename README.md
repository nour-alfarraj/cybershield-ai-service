# Cyber-Shield | Cybercrime report triage

I built the Python service for Cyber-Shield, a team prototype for anonymous reporting. My teammates built the mobile app and NestJS backend. This repository contains my part of the project.

I wanted reviewers to see **which signals contributed to a report’s priority**. The service extracts text from screenshots, checks Arabic and English messages against keyword rules, and returns a suggested priority with the factors behind it.

## How the service works

```mermaid
flowchart TD
    A[Report] --> B[Message text]
    A --> C[Image]
    A --> D[Video]
    C --> E[OpenCV and EasyOCR]
    D --> F[Sample frames and read text]
    B --> G[Select primary text]
    E --> G
    F --> G
    G --> H[Normalize Arabic and English text]
    H --> I[Match keyword rules]
    I --> J[Category or uncertain]
    J --> K[Score report]
    E --> K
    F --> K
    K --> L[Priority, review flag and reasons]
```

- **Text selection.** The message takes priority. If it is blank, the service tries image OCR, then video text. An attachment can also contribute separate signals to the score.
- **Classification.** The API checks for blackmail, fraud, harassment and impersonation. If no rule matches, it returns `uncertain` and sets `needs_review` to true.
- **Priority.** The scoring rules assign LOW (0–30), MEDIUM (31–60) or HIGH (61+). Certain combinations override the score and trigger HIGH priority.

A LOW score can still require review. For example, a message with no matching keywords and no attachments receives zero points because the rules found no signal. That does not establish that the message is safe.

## Try it locally

Use Python 3.11 in a virtual environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open [the interactive docs](http://127.0.0.1:8000/docs) and try `POST /analyze` with this fictional report.

```json
{"report_id": "demo-01", "text": "رح أنشر صورك"}
```

The response includes the category, priority, score, risk factors and suggested next steps. Try replacing the text with `Lunch at one` to see the review flag change. Optional fields `image_url` and `video_url` accept media links. Media models may download weights on first use.

## Tests

```bash
python -m unittest discover -s tests -v
```

The [tests](tests/test_service.py) cover bilingual examples, score thresholds, error handling, OCR fallback and temporary file cleanup. The image test simulates EasyOCR output. These checks test software behavior, not classification accuracy.

## Scope and limitations

Keyword rules missed many threats in a small synthetic evaluation, especially when the wording changed. The API uses rules even though the text module includes an optional zero-shot experiment. Confidence is a rule weight, not a calibrated probability. All decisions need human judgment, including reports where a rule matched.

The service does not assess video authenticity. The legacy `is_deepfake` field returns null. Failed media processing can prevent scoring. Keep the prototype local, use synthetic data and restrict media hosts with `ALLOWED_MEDIA_HOSTS`. Authentication and rate limiting are outside this prototype.
