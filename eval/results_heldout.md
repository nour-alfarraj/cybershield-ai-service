# Text classifier evaluation

80 hand-written examples (40 Arabic, 40 English; 38 marked hard). Small set: treat numbers as indicative, not as a benchmark.

| Mode | Accuracy | Macro-F1 | Easy acc. | Hard acc. | Arabic acc. | English acc. |
|---|---|---|---|---|---|---|
| keywords only | 25% | 0.22 | 36% | 13% | 25% | 25% |
| model only (MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli) | 25% | 0.18 | 26% | 24% | 20% | 30% |
| keywords + model (as in analyze_text) | 31% | 0.24 | 38% | 24% | 28% | 35% |

## keywords only

| Label | Precision | Recall | F1 |
|---|---|---|---|
| blackmail | 0.30 | 0.19 | 0.23 |
| fraud | 0.67 | 0.25 | 0.36 |
| harassment | 1.00 | 0.12 | 0.22 |
| impersonation | 0.00 | 0.00 | 0.00 |
| safe | 0.18 | 0.69 | 0.29 |

| true \ pred | blackmail | fraud | harassment | impersonation | safe |
|---|---|---|---|---|---|
| blackmail | 3 | 0 | 0 | 0 | 13 |
| fraud | 2 | 4 | 0 | 0 | 10 |
| harassment | 1 | 0 | 2 | 0 | 13 |
| impersonation | 2 | 0 | 0 | 0 | 14 |
| safe | 2 | 2 | 0 | 1 | 11 |

## model only (MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli)

| Label | Precision | Recall | F1 |
|---|---|---|---|
| blackmail | 0.33 | 0.19 | 0.24 |
| fraud | 0.22 | 0.88 | 0.35 |
| harassment | 0.60 | 0.19 | 0.29 |
| impersonation | 0.00 | 0.00 | 0.00 |
| safe | 0.00 | 0.00 | 0.00 |

| true \ pred | blackmail | fraud | harassment | impersonation | safe |
|---|---|---|---|---|---|
| blackmail | 3 | 13 | 0 | 0 | 0 |
| fraud | 2 | 14 | 0 | 0 | 0 |
| harassment | 2 | 9 | 3 | 0 | 2 |
| impersonation | 2 | 14 | 0 | 0 | 0 |
| safe | 0 | 14 | 2 | 0 | 0 |

## keywords + model (as in analyze_text)

| Label | Precision | Recall | F1 |
|---|---|---|---|
| blackmail | 0.38 | 0.38 | 0.38 |
| fraud | 0.25 | 0.88 | 0.39 |
| harassment | 0.83 | 0.31 | 0.45 |
| impersonation | 0.00 | 0.00 | 0.00 |
| safe | 0.00 | 0.00 | 0.00 |

| true \ pred | blackmail | fraud | harassment | impersonation | safe |
|---|---|---|---|---|---|
| blackmail | 6 | 10 | 0 | 0 | 0 |
| fraud | 2 | 14 | 0 | 0 | 0 |
| harassment | 2 | 7 | 5 | 0 | 2 |
| impersonation | 4 | 12 | 0 | 0 | 0 |
| safe | 2 | 12 | 1 | 1 | 0 |
