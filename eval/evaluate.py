"""
Evaluate the text threat classifier on a small labeled set.

Run from the project root:
    python eval/evaluate.py --no-model       # keywords only (fast, no model download)
    python eval/evaluate.py                  # keywords vs. NLI model vs. combined
    python eval/evaluate.py --compare-base   # also test the old xlm-roberta-base checkpoint

Outputs: eval/results.md (summary) and eval/predictions.csv (every prediction).
The first model run downloads the checkpoint (~2 GB for the XNLI model).
"""
import argparse
import csv
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from nlp import text_analyzer as ta  # noqa: E402

LABELS = ta.THREAT_LABELS
HERE = os.path.dirname(os.path.abspath(__file__))


def load_cases(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [dict(r, hard=int(r["hard"])) for r in csv.DictReader(f)]


def set_model(name):
    """Switch the zero-shot checkpoint and force a reload."""
    ta.NLI_MODEL = name
    ta._classifier = None


def pred_keywords(text):
    return ta.analyze_text(text, use_model=False).label


def pred_model(text):
    lang = ta.detect_language(text)
    label, _ = ta.zero_shot_classify(ta.preprocess(text), lang)
    return label


def pred_combined(text):
    res = ta.analyze_text(text, use_model=True)
    if res.method == "error":  # analyze_text swallows errors and returns "safe"
        raise RuntimeError(f"model failed: {res.error}")
    return res.label


def metrics(y_true, y_pred):
    n = len(y_true)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / n
    per = {}
    for c in LABELS:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = (prec, rec, f1)
    macro_f1 = sum(v[2] for v in per.values()) / len(LABELS)
    return acc, macro_f1, per


def acc_subset(cases, preds, pick):
    idx = [i for i, c in enumerate(cases) if pick(c)]
    return sum(cases[i]["label"] == preds[i] for i in idx) / len(idx) if idx else float("nan")


def confusion_md(y_true, y_pred):
    cnt = Counter(zip(y_true, y_pred))
    head = "| true \\ pred | " + " | ".join(LABELS) + " |"
    sep = "|---|" + "---|" * len(LABELS)
    rows = ["| " + t + " | " + " | ".join(str(cnt[(t, p)]) for p in LABELS) + " |" for t in LABELS]
    return "\n".join([head, sep] + rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "test_cases.csv"))
    ap.add_argument("--out", default=HERE, help="folder for results.md and predictions.csv")
    ap.add_argument("--no-model", action="store_true", help="keywords only")
    ap.add_argument("--compare-base", action="store_true", help="also test xlm-roberta-base")
    args = ap.parse_args()

    cases = load_cases(args.data)
    y = [c["label"] for c in cases]
    texts = [c["text"] for c in cases]
    results = {}  # mode name -> predictions

    print(f"{len(cases)} test cases, labels: {LABELS}")
    results["keywords only"] = [pred_keywords(t) for t in texts]

    if not args.no_model:
        xnli = ta.NLI_MODEL
        print(f"Loading {xnli} (first run downloads it) ...")
        set_model(xnli)
        results[f"model only ({xnli})"] = [pred_model(t) for t in texts]
        results["keywords + model (as in analyze_text)"] = [pred_combined(t) for t in texts]
        if args.compare_base:
            print("Loading xlm-roberta-base ...")
            set_model("xlm-roberta-base")
            results["model only (xlm-roberta-base)"] = [pred_model(t) for t in texts]
            set_model(xnli)

    lines = ["# Text classifier evaluation", "",
             f"{len(cases)} hand-written examples ({sum(c['lang']=='ar' for c in cases)} Arabic, "
             f"{sum(c['lang']=='en' for c in cases)} English; {sum(c['hard'] for c in cases)} marked hard). "
             "Small set: treat numbers as indicative, not as a benchmark.", "",
             "| Mode | Accuracy | Macro-F1 | Easy acc. | Hard acc. | Arabic acc. | English acc. |",
             "|---|---|---|---|---|---|---|"]
    for name, preds in results.items():
        acc, mf1, _ = metrics(y, preds)
        lines.append(
            f"| {name} | {acc:.0%} | {mf1:.2f} | "
            f"{acc_subset(cases, preds, lambda c: c['hard'] == 0):.0%} | "
            f"{acc_subset(cases, preds, lambda c: c['hard'] == 1):.0%} | "
            f"{acc_subset(cases, preds, lambda c: c['lang'] == 'ar'):.0%} | "
            f"{acc_subset(cases, preds, lambda c: c['lang'] == 'en'):.0%} |")
    for name, preds in results.items():
        _, _, per = metrics(y, preds)
        lines += ["", f"## {name}", "", "| Label | Precision | Recall | F1 |", "|---|---|---|---|"]
        lines += [f"| {c} | {p:.2f} | {r:.2f} | {f:.2f} |" for c, (p, r, f) in per.items()]
        lines += ["", confusion_md(y, preds)]

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "predictions.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "lang", "hard"] + list(results))
        for i, c in enumerate(cases):
            w.writerow([c["text"], c["label"], c["lang"], c["hard"]] + [results[m][i] for m in results])

    print("\n".join(lines[:4 + len(results) + 2]))
    print(f"\nSaved: {os.path.join(args.out, 'results.md')} and predictions.csv")


if __name__ == "__main__":
    main()
