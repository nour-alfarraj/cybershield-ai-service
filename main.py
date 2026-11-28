"""
ai/main.py
----------
FastAPI AI microservice for Cyber-Shield
Port: 8000

تشغيل:
    uvicorn main:app --port 8000 --reload
"""

import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import ipaddress
import socket
from urllib.parse import urlparse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Cyber-Shield AI",
    description="AI microservice for threat analysis",
    version="1.0.0",
)

# السماح للـ backend بالتواصل معنا
# This service is called server-to-server by the backend, so browsers get no CORS
# access unless origins are listed explicitly: CORS_ORIGINS="https://a.com,https://b.com"
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

# ------------------------------------------------------------------------------
# Safe media download (image_url / video_url come from the request)
#  - only http/https
#  - non-public addresses (localhost, private ranges, link-local, ...) are refused
#  - for local development / internal storage, list the exact hosts allowed:
#        ALLOWED_MEDIA_HOSTS="192.168.1.20,storage.internal"
#    when set, ONLY those hosts are accepted
#  - size limits, no redirects
# ------------------------------------------------------------------------------
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 100 * 1024 * 1024
ALLOWED_MEDIA_HOSTS = {h.strip().lower() for h in os.getenv("ALLOWED_MEDIA_HOSTS", "").split(",") if h.strip()}


def _validate_media_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("media URL must be http(s)")
    host = parsed.hostname.lower()
    if ALLOWED_MEDIA_HOSTS:
        if host not in ALLOWED_MEDIA_HOSTS:
            raise ValueError(f"media host not allowed: {host}")
        return
    for info in socket.getaddrinfo(host, None):
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            raise ValueError("media URL points to a non-public address")


async def _fetch_limited(url: str, max_bytes: int, timeout: float) -> bytes:
    import httpx
    _validate_media_url(url)
    chunks, total = [], 0
    async with httpx.AsyncClient(follow_redirects=False, timeout=timeout) as client:
        async with client.stream("GET", url) as r:
            r.raise_for_status()
            async for chunk in r.aiter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("media file too large")
                chunks.append(chunk)
    return b"".join(chunks)


# ==============================================================================
# Models — شكل البيانات اللي بتيجي من الـ backend
# ==============================================================================

class AnalyzeRequest(BaseModel):
    report_id:  str
    text:       Optional[str] = None   # نص الرسالة
    image_url:  Optional[str] = None   # رابط الصورة
    video_url:  Optional[str] = None   # رابط الفيديو


class AnalyzeResponse(BaseModel):
    report_id:        str
    threat_level:     str    # LOW / MEDIUM / HIGH
    threat_level_ar:  str    # خطر منخفض / متوسط / عالي
    label:            str    # blackmail / fraud / harassment / impersonation / safe
    label_ar:         str    # ابتزاز / احتيال / ...
    confidence:       float  # 0.0 - 1.0
    evidence_strength: str   # غير كافٍ / ضعيف / متوسط / قوي
    status_message:   str    # رسالة للمحقق
    risk_factors:     list[str]
    recommendations:  list[str]
    extracted_text:   Optional[str] = None
    is_deepfake:      bool = False
    is_explicit:      bool = False
    score:            int = 0


# ==============================================================================
# Startup — تحميل النماذج عند التشغيل
# ==============================================================================

@app.on_event("startup")
async def startup():
    logger.info("🚀 Cyber-Shield AI microservice starting...")
    try:
        from nlp.text_analyzer import analyze_text
        # اختبار سريع عشان نتأكد إن كل شي شغّال
        analyze_text("test", use_model=False)
        logger.info("✅ text_analyzer loaded")
    except Exception as e:
        logger.warning(f"⚠️ text_analyzer: {e}")

    logger.info("✅ AI microservice ready on port 8000")


# ==============================================================================
# Routes
# ==============================================================================

@app.get("/")
def root():
    return {"status": "ok", "service": "Cyber-Shield AI", "version": "1.0.0"}


@app.get("/health")
def health():
    """الـ backend بيتحقق من هاد الـ endpoint إنك شغّالة"""
    return {"status": "healthy"}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    """
    الـ endpoint الرئيسي — بيستقبل التقرير ويرجع التحليل

    الـ backend بيبعثلك:
    {
      "report_id": "abc123",
      "text": "رح أنشر صورك إذا ما دفعتي",
      "image_url": "http://...",   ← اختياري
      "video_url": "http://..."    ← اختياري
    }
    """
    try:
        from nlp.text_analyzer import analyze_text
        from classifier.threat_classifier import classify_threat

        image_result = None
        video_result = None
        final_text   = req.text or ""

        # ── تحليل الصورة ──────────────────────────────────────────────
        if req.image_url:
            try:
                import httpx
                from media.image_analyzer import analyze_image
                import numpy as np
                import cv2

                # نزّل الصورة
                content = await _fetch_limited(req.image_url, MAX_IMAGE_BYTES, 10)
                arr = np.frombuffer(content, np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    image_result = analyze_image(img)
                    if image_result.ocr.raw_text and not final_text:
                        final_text = image_result.ocr.raw_text
                        logger.info(f"OCR: {final_text[:60]}")
            except Exception as e:
                logger.warning(f"image analysis skipped: {e}")

        # ── تحليل الفيديو ──────────────────────────────────────────────
        if req.video_url:
            try:
                import httpx
                from media.video_analyzer import analyze_video
                import tempfile

                content = await _fetch_limited(req.video_url, MAX_VIDEO_BYTES, 30)

                # احفظ الفيديو مؤقتاً
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                    f.write(content)
                    tmp_path = f.name

                video_result = analyze_video(tmp_path)
                if video_result.extracted_text and not final_text:
                    final_text = video_result.extracted_text

                import os
                os.unlink(tmp_path)
            except Exception as e:
                logger.warning(f"video analysis skipped: {e}")

        # ── تحليل النص ────────────────────────────────────────────────
        if not final_text.strip():
            raise HTTPException(status_code=400, detail="No text to analyze")

        text_result = analyze_text(final_text, use_model=False)
        report      = classify_threat(text_result, image_result, video_result)

        logger.info(
            f"report={req.report_id} | "
            f"{report.threat_level} | {text_result.label_ar} | "
            f"{text_result.confidence:.0%}"
        )

        return AnalyzeResponse(
            report_id        = req.report_id,
            threat_level     = report.threat_level,
            threat_level_ar  = report.threat_level_ar,
            label            = text_result.label,
            label_ar         = text_result.label_ar,
            confidence       = text_result.confidence,
            evidence_strength = report.evidence_strength.value,
            status_message   = report.status_message,
            risk_factors     = report.risk_factors,
            recommendations  = report.recommendations,
            extracted_text   = report.extracted_text or None,
            is_deepfake      = report.has_deepfake,
            is_explicit      = report.has_explicit_video,
            score            = report.total_score,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"analyze error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
