"""
ai/media/video_analyzer.py
"""

import cv2
import logging
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class VideoAnalysisResult:
    duration_seconds: float
    total_frames: int
    analyzed_frames: int
    fps: float
    width: int
    height: int
    is_deepfake: Optional[bool]
    deepfake_confidence: Optional[float]
    is_explicit: bool
    explicit_confidence: float
    extracted_text: str
    text_threat_frames: int
    risk_flags: list[str] = field(default_factory=list)
    error: Optional[str] = None


def extract_frames(video_path, max_frames: int = 10):
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"ما قدر يفتح الفيديو: {video_path}")
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        info   = {"total_frames": total, "fps": round(fps, 2),
                  "width": width, "height": height,
                  "duration_seconds": round(total / fps, 2)}
        step   = max(total // max_frames, 1)
        frames = []
        for idx in range(0, total, step)[:max_frames]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
    finally:
        cap.release()
    return frames, info


_nsfw_classifier = None

def get_nsfw_classifier():
    global _nsfw_classifier
    if _nsfw_classifier is None:
        from transformers import pipeline
        _nsfw_classifier = pipeline("image-classification",
                                    model="Falconsai/nsfw_image_detection")
    return _nsfw_classifier


def detect_explicit_frame(frame: np.ndarray) -> float:
    from PIL import Image
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    results = get_nsfw_classifier()(pil)
    for r in results:
        if r["label"].lower() in ["nsfw", "explicit", "porn", "sexy"]:
            return round(r["score"], 3)
    return 0.0


def extract_text_from_frames(frames):
    from media.image_analyzer import get_reader
    reader = get_reader()
    failures = 0
    all_texts, frames_with_text = [], 0
    for frame in frames:
        try:
            results = reader.readtext(frame, detail=0)
            text = " ".join(results).strip()
            if text:
                all_texts.append(text)
                frames_with_text += 1
        except Exception:
            failures += 1
            continue
    if frames and failures == len(frames):
        raise ValueError("No frames could be read by OCR")
    return " | ".join(all_texts), frames_with_text


def analyze_video(video_path, max_frames: int = 10) -> VideoAnalysisResult:
    try:
        frames, info = extract_frames(video_path, max_frames)
        if not frames:
            raise ValueError("ما قدر يستخرج فريمات")
        explicit_scores = []
        for i, frame in enumerate(frames):
            logger.info(f"فريم {i+1}/{len(frames)}")
            explicit_scores.append(detect_explicit_frame(frame))
        extracted_text, text_frames = extract_text_from_frames(frames)
        explicit_conf = max(explicit_scores)
        is_explicit   = explicit_conf >= 0.60
        risk_flags = []
        if is_explicit:
            risk_flags.append(f"محتوى صريح — {explicit_conf:.0%}")
        if extracted_text:
            risk_flags.append(f"نص بـ {text_frames} فريم")
        return VideoAnalysisResult(
            duration_seconds=info["duration_seconds"],
            total_frames=info["total_frames"],
            analyzed_frames=len(frames),
            fps=info["fps"], width=info["width"], height=info["height"],
            is_deepfake=None, deepfake_confidence=None,
            is_explicit=is_explicit, explicit_confidence=round(explicit_conf, 3),
            extracted_text=extracted_text, text_threat_frames=text_frames,
            risk_flags=risk_flags,
        )
    except Exception as e:
        logger.error("Video analysis failed")
        return VideoAnalysisResult(
            duration_seconds=0, total_frames=0, analyzed_frames=0,
            fps=0, width=0, height=0,
            is_deepfake=None, deepfake_confidence=None,
            is_explicit=False, explicit_confidence=0.0,
            extracted_text="", text_threat_frames=0, error=str(e),
        )


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    path = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"
    r = analyze_video(path)
    print(f"صريح     : {'⚠️' if r.is_explicit else '✅'} {r.explicit_confidence:.0%}")
    print(f"نص       : {r.extracted_text[:80] or 'لا يوجد'}")
    if r.error:
        print(f"خطأ      : {r.error}")