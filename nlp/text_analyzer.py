"""
ai/nlp/text_analyzer.py
"""

import re
import functools
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

THREAT_LABELS = ["blackmail", "fraud", "harassment", "impersonation", "safe"]

LABEL_AR = {
    "uncertain": "بحاجة لمراجعة",
    "blackmail":     "ابتزاز",
    "fraud":         "احتيال",
    "harassment":    "تحرش أو تهديد",
    "impersonation": "انتحال شخصية",
    "safe":          "آمن",
}

HYPOTHESIS_EN = "{}"
LABEL_PHRASES = {
    "blackmail": "The writer is threatening to expose private information unless the reader pays or obeys.",
    "fraud": "The writer is trying to trick the reader into sending money or personal details.",
    "harassment": "The writer is insulting, bullying or harassing the reader.",
    "impersonation": "The writer is pretending to be someone else, such as a bank, a company or a family member.",
    "safe": "The writer is having an ordinary, friendly conversation.",
}
NLI_MODEL = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"  # multilingual, trained on XNLI (needed for zero-shot)
HYPOTHESIS_AR = "هذه الرسالة تحتوي على {}."

KEYWORDS = {
    "blackmail": [
        # فصحى
        "سأنشر", "سأكشف", "سأرسل", "سأفضح",
        "صورك", "فيديوك", "مقطعك", "تسجيلك", "صورتك",
        "ادفع", "دفع المبلغ", "تحويل",
        "إذا لم تدفع", "وإلا سأ", "أو سأ",
        # عامية مذكر
        "رح أنشر", "رح أفضح","رح أبعث","رح أبعت", "رح أكشف",
        "رح أحكي", "رح أخبر",
        "بنشر", "بفضح", "بكشف", "بحكي",
        "لازم تدفع", "ابعثلي فلوس", "ابعثلي مبلغ", "ابعتلي فلوس", "ابعتلي مبلغ",
        "إذا ما دفعت", "إذا ما بعتلي", "إذا ما حولت",
        "عندي صورك", "عندي فيديوك", "عندي مقطعك",
        "والله رح", "مش رح تسلم",
        "أفضحك", "بفضحك", "رح أفضحك",
        "بعثتلي","بعتلي", "حولتلي",
        # عامية مؤنث
        "لازم تدفعي", "ابعثيلي فلوس", "ابعثيلي مبلغ", "ابعتيلي فلوس", "ابعتيلي مبلغ",
        "إذا ما دفعتي", "إذا ما بعثتيلي", "إذا ما بعتيلي", "إذا ما حولتي",
        "عندي صورتك", "مش رح تسلمي", "رح تندمي",
        "شايف صورك", "شايفه صورك",
        "رح أفضحك", "بفضحك",
        # ضغط وقت
        "عندك وقت محدود", "اخر فرصه", "آخر فرصة",
        "حوّل وإلا", "ابعت وإلا", "حول وإلا",
        "عندي كل شيء",
        # طلب مالي
        "بدي مبلغ","ابعثلي", "ابعتلي", "حوّل لحسابي", "حول لحسابي",
        "كل الناس رح تشوف",
        "ابعثيلي", "ابعتيلي", "حوّلي لحسابي", "حولي لحسابي",
        # عندي محتوى
        "مصوّرك", "مصورك", "عندي تسجيل صوتي",
        "مسجّل كل شي", "مسجل كل شي", "عندي صورك",
        # إنجليزي
        "i will expose", "i will leak", "i will publish",
        "i will send your", "i will share your",
        "pay me", "send money", "transfer money",
        "or else", "or i will", "if you don't pay",
        "i have your photos", "i have your videos",
        "nude", "private video", "private photos",
        "crypto payment", "wire transfer",
    ],
    "fraud": [
        # فصحى
        "ربحت جائزة", "تهانينا", "مبروك عليك",
        "أرسل بياناتك", "رقم بطاقتك", "حسابك البنكي",
        "تحقق من حسابك", "اضغط الرابط", "سيتم تجميد",
        "عرض خاص", "فرصة استثمارية", "ضاعف أموالك",
        # عامية مذكر
        "ابعثلي رقم بطاقتك","ابعتلي رقم بطاقتك", "محتاج رقم حسابك",
        "في فلوس بتستناك",
        "اضغط هون", "افتح الرابط", "سجّل هون",
        "فرصة ما بتتكرر", "استثمار مضمون", "ربح سريع",
        # عامية مؤنث
        "ابعثيلي رقم بطاقتك", "ابعتيلي رقم بطاقتك",
        "محتاج رقم حسابك", "سجّلي هون",
        "اضغطي هون",
        # إنجليزي
        "you won", "congratulations you",
        "claim your prize", "you have been selected",
        "verify your account", "account will be suspended",
        "click here", "click the link",
        "bank details", "credit card number",
        "otp code", "verification code",
        "investment opportunity", "double your money",
        "guaranteed profit", "limited offer", "transfer funds",
    ],
    "harassment": [
        # فصحى
        "سأقتلك", "سأؤذيك", "سأضربك",
        "أعرف مكانك", "أتابعك", "أراقبك",
        "لن تفلت مني", "ستندم", "سأجدك",
        "انتبه لنفسك", "حياتك في خطر",
        # عامية مذكر
        "رح أجيبك", "رح أوريك", "رح أضربك",
        "رح أأذيك",
        "عارف وين ساكن", "عارف مكانك",
        "مش رح تمشي هيك", "مش رح تسلم مني",
        "بعرف وين بتشتغل",
        "رح تلاقيني عند بيتك",
        "والله رح أورجيك", "مراقبك", "شايفك",
        # عامية مؤنث
        "رح أوريكي", "عارف وين ساكنه",
        "مش رح تسلمي مني",
        "بعرف وين بتشتغلي",
        "والله رح أورجيكي", "مراقبك", "شايفك",
        # تهديد بتخريب الحياة
        "رح أخرب حياتك", "رح اخرب حياتك", "بخرب حياتك",
        "رح أدمر حياتك", "رح ادمر حياتك",
        "رح تندم", "رح تشوف", "رح تعرف مين انا",
        "ما رح أتركك", "ما رح اتركك",
        "رح أوصلك", "رح اوصلك",
        "جهز حالك", "دورك جاي",
        "بعرف كل شي عنك", "شايف كل شي",
        # تهديد اجتماعي
        "رح أحكي لأهلك", "رح احكي لاهلك",
        "رح أخبر أهلك", "رح اخبر اهلك",
        "رح أفضحك قدام كل الناس", "رح افضحك قدام كل الناس",
        # إنجليزي
        "i will kill", "i will hurt", "i will find you",
        "i know where you live", "i know where you are",
        "i am watching you", "i am following you",
        "you will regret", "you won't escape",
        "watch your back", "i will get you",
    ],
    "impersonation": [
        # فصحى
        "أنا من البنك", "أنا من الشرطة",
        "أنا من الحكومة", "أنا من الأمن",
        "مسؤول رسمي", "إشعار قانوني",
        "سيتم اعتقالك", "بحقك قضية",
        # عامية مذكر
        "أنا من الأمن العام", "من الأمن العام",
        "أنا ضابط", "أنا محقق",
        "في قضية عليك", "قضية عليك",
        "في شكوى ضدك", "شكوى ضدك",
        "لازم تراجع", "رح نعتقلك",
        "من الحكومة", "موظف رسمي",
        # عامية مؤنث
        "لازم تراجعي", "لازم تحضري",
        "مطلوبه للتحقيق", "في قضية عليكي",
        # مصري مذكر
        "فيه بلاغ ضدك", "هيتم القبض عليك",
        # مصري مؤنث
        "هيتم القبض عليكي", "مطلوبه للاستجواب",
        # إنجليزي
        "i am from the bank", "i am a police officer",
        "i am from the government", "official notice",
        "legal action will be taken",
        "you are under investigation",
        "warrant for your arrest",
        "government agency", "law enforcement",
    ],
}


@dataclass
class ThreatResult:
    label: str
    label_ar: str
    confidence: float
    method: str
    matched_keywords: list[str] = field(default_factory=list)
    detected_language: str = "unknown"
    cleaned_text: str = ""
    error: Optional[str] = None


def detect_language(text: str) -> str:
    try:
        from langdetect import detect
        return detect(text)
    except Exception:
        arabic_chars = len(re.findall(r"[\u0600-\u06FF]", text))
        return "ar" if arabic_chars > len(text) * 0.3 else "en"


def preprocess(text: str) -> str:
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"راح\s", "رح ", text)
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


@functools.lru_cache(maxsize=None)
def _norm(word: str) -> str:
    return preprocess(word)


def keyword_scan(text: str) -> tuple[str, float, list[str]]:
    text_lower = text.lower()
    scores: dict[str, list[str]] = {label: [] for label in KEYWORDS}
    for label, words in KEYWORDS.items():
        for word in words:
            if _norm(word) and _norm(word) in text_lower:
                scores[label].append(word)
    best_label = max(scores, key=lambda l: len(scores[l]))
    matched = scores[best_label]
    if not matched:
        return "uncertain", 0.0, []
    confidence = min(0.5 + len(matched) * 0.15, 0.95)
    return best_label, round(confidence, 3), matched


_classifier = None

def get_classifier():
    global _classifier
    if _classifier is None:
        from transformers import pipeline
        logger.info(f"Loading zero-shot NLI model: {NLI_MODEL}")
        _classifier = pipeline("zero-shot-classification", model=NLI_MODEL)
    return _classifier


def zero_shot_classify(text: str, lang: str) -> tuple[str, float]:
    classifier = get_classifier()
    result = classifier(text, candidate_labels=list(LABEL_PHRASES.values()),
                        hypothesis_template=HYPOTHESIS_EN, multi_label=False)
    inv = {v: k for k, v in LABEL_PHRASES.items()}
    return inv[result["labels"][0]], round(result["scores"][0], 3)


def analyze_text(text: str, use_model: bool = True) -> ThreatResult:
    try:
        if not text or not text.strip():
            return ThreatResult(label="uncertain", label_ar=LABEL_AR["uncertain"],
                                confidence=0.0, method="keyword",
                                detected_language="unknown", cleaned_text="")
        lang    = detect_language(text)
        cleaned = preprocess(text)
        kw_label, kw_conf, matched = keyword_scan(cleaned)
        if not use_model or kw_conf >= 0.80:
            return ThreatResult(label=kw_label, label_ar=LABEL_AR[kw_label],
                                confidence=kw_conf, method="keyword",
                                matched_keywords=matched,
                                detected_language=lang, cleaned_text=cleaned)
        model_label, model_conf = zero_shot_classify(cleaned, lang)
        if kw_label == model_label:
            final_label = model_label
            final_conf  = min((kw_conf + model_conf) / 2 + 0.1, 0.98)
            method      = "combined"
        else:
            # keywords found something and the model disagrees:
            # trust the model only when it is confident
            if kw_label not in ("safe", "uncertain") and model_conf < 0.60:
                final_label = kw_label
                final_conf  = kw_conf
                method      = "keyword"
            else:
                final_label = model_label
                final_conf  = model_conf
                method      = "zero_shot"
        return ThreatResult(label=final_label, label_ar=LABEL_AR[final_label],
                            confidence=round(final_conf, 3), method=method,
                            matched_keywords=matched,
                            detected_language=lang, cleaned_text=cleaned)
    except Exception as e:
        logger.error("Text analysis failed")
        return ThreatResult(label="uncertain", label_ar=LABEL_AR["uncertain"],
                            confidence=0.0, method="error", error=str(e))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    tests = [
        ("رح أنشر صورك إذا ما بعتلي 500 دولار",     "ابتزاز مذكر"),
        ("عارف وين ساكن ورح أجيب عليك",              "تهديد مذكر"),
        ("أنا من الأمن العام وفي قضية عليك",          "انتحال مذكر"),
        ("في جايزة إلك ابعتلي رقم بطاقتك",           "احتيال مذكر"),
        ("لازم تدفعي وإلا رح أنشر صورتك",            "ابتزاز مؤنث"),
        ("إذا ما دفعتي رح أفضحك",                     "ابتزاز مؤنث"),
        ("انتبهي حالك شايفتك ومراقبتك",               "تهديد مؤنث"),
        ("ابعتيلي رقم بطاقتك ربحتي جايزة",           "احتيال مؤنث"),
        ("I will leak your photos if you don't pay",  "ابتزاز إنجليزي"),
        ("Congratulations! Click here to claim",      "احتيال إنجليزي"),
        ("هل موعد الاجتماع الساعة 3؟",                "رسالة عادية"),
    ]
    print("=" * 65)
    for msg, expected in tests:
        r = analyze_text(msg, use_model=False)
        ok = expected.split()[0] in r.label_ar or r.label_ar == "آمن"
        print(f"{'✅' if ok else '❌'} [{expected}]")
        print(f"   نتيجة : {r.label_ar} | {r.confidence:.0%} | {r.method}")
        if r.matched_keywords:
            print(f"   كلمات : {r.matched_keywords[:3]}")
        print("-" * 65)