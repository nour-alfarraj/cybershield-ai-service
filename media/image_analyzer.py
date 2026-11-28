"""
ai/media/image_analyzer.py
"""

import cv2
import easyocr
import numpy as np
from PIL import Image
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import logging

logger = logging.getLogger(__name__)

_reader: Optional[easyocr.Reader] = None

def get_reader() -> easyocr.Reader:
    global _reader
    if _reader is None:
        logger.info("Loading EasyOCR...")
        _reader = easyocr.Reader(["ar", "en"], gpu=False)
    return _reader


@dataclass
class OCRResult:
    raw_text: str
    lines: list[str]
    confidence: float
    word_count: int = 0
    def __post_init__(self):
        self.word_count = len(self.raw_text.split())


@dataclass
class ImageAnalysisResult:
    ocr: OCRResult
    is_blurry: bool
    has_faces: bool
    face_count: int
    image_width: int
    image_height: int
    format: str
    preprocessing_applied: list[str] = field(default_factory=list)
    error: Optional[str] = None


def preprocess_for_ocr(img_bgr: np.ndarray) -> tuple[np.ndarray, list[str]]:
    steps = []
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    steps.append("grayscale")
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    steps.append("denoise")
    thresh = cv2.adaptiveThreshold(denoised, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    steps.append("threshold")
    h, w = thresh.shape
    if w < 1000:
        scale = 1000 / w
        thresh = cv2.resize(thresh, None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_CUBIC)
        steps.append(f"upscale_{scale:.1f}x")
    return thresh, steps


def is_blurry(img_bgr: np.ndarray, threshold: float = 100.0) -> bool:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


_face_cascade = None

def detect_faces(img_bgr: np.ndarray) -> int:
    global _face_cascade
    if _face_cascade is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(path)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
    return len(faces)


def run_ocr(img_processed: np.ndarray) -> OCRResult:
    reader = get_reader()
    results = reader.readtext(img_processed, detail=1)
    lines, confidences = [], []
    for (_, text, conf) in results:
        text = text.strip()
        if text:
            lines.append(text)
            confidences.append(conf)
    raw_text = " ".join(lines)
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return OCRResult(raw_text=raw_text, lines=lines, confidence=round(avg_conf, 3))


def analyze_image(image_input) -> ImageAnalysisResult:
    try:
        if isinstance(image_input, (str, Path)):
            img_bgr = cv2.imread(str(image_input))
            if img_bgr is None:
                raise ValueError(f"Cannot read image: {image_input}")
            pil_img = Image.open(str(image_input))
            fmt = pil_img.format or "UNKNOWN"
        else:
            img_bgr = image_input
            fmt = "ARRAY"
        h, w = img_bgr.shape[:2]
        img_processed, steps = preprocess_for_ocr(img_bgr)
        ocr_result = run_ocr(img_processed)
        return ImageAnalysisResult(
            ocr=ocr_result,
            is_blurry=is_blurry(img_bgr),
            has_faces=detect_faces(img_bgr) > 0,
            face_count=detect_faces(img_bgr),
            image_width=w, image_height=h,
            format=fmt, preprocessing_applied=steps,
        )
    except Exception as e:
        logger.error(f"image_analyzer error: {e}")
        empty = OCRResult(raw_text="", lines=[], confidence=0.0)
        return ImageAnalysisResult(ocr=empty, is_blurry=False, has_faces=False,
                                   face_count=0, image_width=0, image_height=0,
                                   format="UNKNOWN", error=str(e))


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    r = analyze_image(path)
    print(f"النص     : {r.ocr.raw_text}")
    print(f"الثقة    : {r.ocr.confidence:.0%}")
    print(f"وجوه     : {r.face_count}")
    print(f"ضبابية   : {r.is_blurry}")
    if r.error:
        print(f"خطأ      : {r.error}")
