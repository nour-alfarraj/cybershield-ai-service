"""
ai/classifier/threat_classifier.py
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class ThreatLevel(str, Enum):
    LOW    = "LOW"
    MEDIUM = "MEDIUM"
    HIGH   = "HIGH"


class EvidenceStrength(str, Enum):
    INSUFFICIENT = "غير كافٍ"
    WEAK         = "ضعيف"
    MODERATE     = "متوسط"
    STRONG       = "قوي"


LEVEL_META = {
    ThreatLevel.LOW:    {"ar": "خطر منخفض", "color": "🟡"},
    ThreatLevel.MEDIUM: {"ar": "خطر متوسط", "color": "🟠"},
    ThreatLevel.HIGH:   {"ar": "خطر عالي",  "color": "🔴"},
}

SCORE_THRESHOLDS = {
    ThreatLevel.LOW:    (0,  30),
    ThreatLevel.MEDIUM: (31, 60),
    ThreatLevel.HIGH:   (61, 999),
}

SCORE_RULES = {
    "text_blackmail":     40,
    "text_harassment":    35,
    "text_fraud":         25,
    "text_impersonation": 20,
    "text_safe":           0,
    "text_conf_high":     15,
    "text_conf_medium":    8,
    "image_has_faces":    10,
    "video_explicit":     30,
    "video_has_text":     10,
    "media_text_threat":  20,
}

FORCE_HIGH_RULES = [
    {
        "condition": lambda t, i, v: (
            t and t.label == "harassment" and t.confidence >= 0.85
        ),
        "reason": "مؤشرات تحرش أو تهديد متعددة",
    },
    {
        "condition": lambda t, i, v: (
            t and t.label == "blackmail" and t.confidence >= 0.90
        ),
        "reason": "مؤشرات ابتزاز متعددة",
    },
    {
        "condition": lambda t, i, v: (
            v and v.is_explicit
            and t and t.label in ["blackmail", "harassment"]
        ),
        "reason": "تهديد نصي مع محتوى صريح",
    },
]


@dataclass
class ThreatReport:
    threat_level:      ThreatLevel
    threat_level_ar:   str
    total_score:       int
    color:             str
    evidence_strength: EvidenceStrength
    status_message:    str
    forced_high:       bool = False
    force_high_reason: str  = ""
    text_label:        str   = "uncertain"
    text_label_ar:     str   = "بحاجة لمراجعة"
    text_confidence:   float = 0.0
    risk_factors:      list[str] = field(default_factory=list)
    recommendations:   list[str] = field(default_factory=list)
    has_explicit_image: bool = False
    has_explicit_video: bool = False
    has_deepfake:       Optional[bool] = None
    has_faces:          bool = False
    extracted_text:     str  = ""
    score_breakdown:    dict = field(default_factory=dict)
    error: Optional[str] = None


def calculate_evidence_strength(text_result, image_result=None, video_result=None):
    if video_result and not video_result.error:
        if video_result.is_explicit:
            return EvidenceStrength.STRONG
    if image_result and not image_result.error:
        if image_result.ocr.raw_text:
            return EvidenceStrength.MODERATE
    if text_result and text_result.matched_keywords:
        return EvidenceStrength.WEAK
    return EvidenceStrength.INSUFFICIENT


def get_status_message(level, strength):
    return f"أولوية المراجعة: {LEVEL_META[level]['ar']} | مؤشرات أولية تحتاج مراجعة بشرية"


def calculate_score(text_result, image_result=None, video_result=None):
    breakdown, risk_factors, total = {}, [], 0

    if text_result:
        key    = f"text_{text_result.label}"
        points = SCORE_RULES.get(key, 0)
        if points > 0:
            breakdown[key] = points
            total += points
            risk_factors.append(f"النص: {text_result.label_ar} ({text_result.confidence:.0%})")
        conf = text_result.confidence if points else 0
        if conf >= 0.80:
            breakdown["text_conf_high"] = SCORE_RULES["text_conf_high"]
            total += SCORE_RULES["text_conf_high"]
        elif conf >= 0.50:
            breakdown["text_conf_medium"] = SCORE_RULES["text_conf_medium"]
            total += SCORE_RULES["text_conf_medium"]
        if text_result.matched_keywords:
            risk_factors.append(f"كلمات: {', '.join(text_result.matched_keywords[:3])}")

    if image_result and not image_result.error:
        if image_result.has_faces:
            breakdown["image_has_faces"] = SCORE_RULES["image_has_faces"]
            total += SCORE_RULES["image_has_faces"]
            risk_factors.append(f"وجوه بالصورة: {image_result.face_count}")
        if image_result.ocr.raw_text:
            from nlp.text_analyzer import analyze_text
            ocr_t = analyze_text(image_result.ocr.raw_text, use_model=False)
            if ocr_t.error:
                raise ValueError("OCR classification failed")
            if (ocr_t.label not in ("safe", "uncertain")
                    and ocr_t.cleaned_text != getattr(text_result, "cleaned_text", "")):
                breakdown["media_text_threat"] = SCORE_RULES["media_text_threat"]
                total += SCORE_RULES["media_text_threat"]
                risk_factors.append(f"نص مشبوه بالصورة: {ocr_t.label_ar}")

    if video_result and not video_result.error:
        if video_result.is_explicit:
            breakdown["video_explicit"] = SCORE_RULES["video_explicit"]
            total += SCORE_RULES["video_explicit"]
            risk_factors.append(f"محتوى صريح {video_result.explicit_confidence:.0%}")
        if video_result.extracted_text:
            breakdown["video_has_text"] = SCORE_RULES["video_has_text"]
            total += SCORE_RULES["video_has_text"]

    return total, breakdown, risk_factors


def score_to_level(score: int) -> ThreatLevel:
    for level, (mn, mx) in SCORE_THRESHOLDS.items():
        if mn <= score <= mx:
            return level
    return ThreatLevel.HIGH


def get_recommendations(level, strength, report_data) -> list[str]:
    recs = []
    if level == ThreatLevel.HIGH:
        recs.append("🔴 تواصل فوري مع الجهات القانونية")
        recs.append("📸 احتفظ بجميع الأدلة ولا تحذف أي رسالة")
        recs.append("🔒 لا تستجب للمطالب ولا تدفع")
        if strength in [EvidenceStrength.WEAK, EvidenceStrength.INSUFFICIENT]:
            recs.append("📂 حاول توثيق أدلة إضافية")
    elif level == ThreatLevel.MEDIUM:
        recs.append("🟠 وثّق جميع الرسائل")
        recs.append("🚫 اقطع التواصل مع المشتبه به")
        recs.append("👮 قدّم بلاغاً رسمياً")
    else:
        recs.append("🟡 راقب الموقف")
        recs.append("📋 احتفظ بسجل للرسائل المشبوهة")
    return recs


def classify_threat(text_result, image_result=None, video_result=None) -> ThreatReport:
    try:
        total_score, breakdown, risk_factors = calculate_score(
            text_result, image_result, video_result)

        forced_high, force_high_reason = False, ""
        for rule in FORCE_HIGH_RULES:
            if rule["condition"](text_result, image_result, video_result):
                forced_high       = True
                force_high_reason = rule["reason"]
                risk_factors.append(f"⚠️ {force_high_reason}")
                break

        level    = ThreatLevel.HIGH if forced_high else score_to_level(total_score)
        meta     = LEVEL_META[level]
        strength = calculate_evidence_strength(text_result, image_result, video_result)
        status   = get_status_message(level, strength)

        has_faces = has_explicit_video = False
        extracted_text = ""
        if image_result and not image_result.error:
            has_faces      = image_result.has_faces
            extracted_text = image_result.ocr.raw_text
        if video_result and not video_result.error:
            has_explicit_video = video_result.is_explicit
            extracted_text     = extracted_text or video_result.extracted_text

        recs = get_recommendations(level, strength, {
            "has_explicit_video": has_explicit_video,
        })

        if text_result and text_result.label == "uncertain":
            status = "تعذّر تحديد نوع البلاغ. يلزم التحقق البشري حتى لو كانت النقاط منخفضة."
            recs = ["راجع البلاغ والمرفقات يدويًا."]
        return ThreatReport(
            threat_level=level, threat_level_ar=meta["ar"],
            total_score=total_score, color=meta["color"],
            evidence_strength=strength, status_message=status,
            forced_high=forced_high, force_high_reason=force_high_reason,
            text_label=text_result.label if text_result else "uncertain",
            text_label_ar=text_result.label_ar if text_result else "بحاجة لمراجعة",
            text_confidence=text_result.confidence if text_result else 0.0,
            risk_factors=risk_factors, recommendations=recs,
            has_explicit_video=has_explicit_video,
            has_faces=has_faces, extracted_text=extracted_text,
            score_breakdown=breakdown,
        )
    except Exception as e:
        logger.error("Risk scoring failed")
        return ThreatReport(
            threat_level=ThreatLevel.LOW, threat_level_ar="خطأ",
            total_score=0, color="⚪",
            evidence_strength=EvidenceStrength.INSUFFICIENT,
            status_message="خطأ بالتحليل", error=str(e),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)

    class FakeText:
        def __init__(self, label, label_ar, conf, kw):
            self.label = label; self.label_ar = label_ar
            self.confidence = conf; self.matched_keywords = kw

    tests = [
        (FakeText("blackmail", "ابتزاز",       0.92, ["رح أنشر", "ادفعي"]), "ابتزاز 92%"),
        (FakeText("harassment","تحرش أو تهديد",0.88, ["رح أقتلك"]),         "تهديد 88%"),
        (FakeText("fraud",     "احتيال",        0.75, ["ربحتي"]),            "احتيال 75%"),
        (FakeText("safe",      "آمن",           0.98, []),                   "رسالة عادية"),
    ]
    print("=" * 60)
    for t, desc in tests:
        r = classify_threat(t)
        print(f"{r.color} [{desc}] {r.threat_level_ar} | نقاط: {r.total_score}")
        print(f"   دليل  : {r.evidence_strength.value}")
        print(f"   رسالة : {r.status_message}")
        if r.forced_high:
            print(f"   ⚡ إجباري: {r.force_high_reason}")
        print("-" * 60)
