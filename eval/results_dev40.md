# Text classifier evaluation

40 hand-written examples (20 Arabic, 20 English; 10 marked hard). Small set: treat numbers as indicative, not as a benchmark.

| Mode | Accuracy | Macro-F1 | Easy acc. | Hard acc. | Arabic acc. | English acc. |
|---|---|---|---|---|---|---|
| keywords only | 45% | 0.39 | 53% | 20% | 50% | 40% |
| model only (MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli) | 30% | 0.25 | 27% | 40% | 35% | 25% |
| keywords + model (as in analyze_text) | 45% | 0.38 | 47% | 40% | 55% | 35% |

## keywords only

| Label | Precision | Recall | F1 |
|---|---|---|---|
| blackmail | 1.00 | 0.62 | 0.77 |
| fraud | 1.00 | 0.62 | 0.77 |
| harassment | 0.00 | 0.00 | 0.00 |
| impersonation | 0.00 | 0.00 | 0.00 |
| safe | 0.27 | 1.00 | 0.42 |

| true \ pred | blackmail | fraud | harassment | impersonation | safe |
|---|---|---|---|---|---|
| blackmail | 5 | 0 | 0 | 0 | 3 |
| fraud | 0 | 5 | 0 | 0 | 3 |
| harassment | 0 | 0 | 0 | 0 | 8 |
| impersonation | 0 | 0 | 0 | 0 | 8 |
| safe | 0 | 0 | 0 | 0 | 8 |

## model only (MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli)

| Label | Precision | Recall | F1 |
|---|---|---|---|
| blackmail | 0.40 | 0.25 | 0.31 |
| fraud | 0.24 | 0.88 | 0.38 |
| harassment | 0.67 | 0.25 | 0.36 |
| impersonation | 1.00 | 0.12 | 0.22 |
| safe | 0.00 | 0.00 | 0.00 |

| true \ pred | blackmail | fraud | harassment | impersonation | safe |
|---|---|---|---|---|---|
| blackmail | 2 | 6 | 0 | 0 | 0 |
| fraud | 1 | 7 | 0 | 0 | 0 |
| harassment | 1 | 5 | 2 | 0 | 0 |
| impersonation | 1 | 3 | 1 | 1 | 2 |
| safe | 0 | 8 | 0 | 0 | 0 |

## keywords + model (as in analyze_text)

| Label | Precision | Recall | F1 |
|---|---|---|---|
| blackmail | 0.78 | 0.88 | 0.82 |
| fraud | 0.32 | 1.00 | 0.48 |
| harassment | 0.67 | 0.25 | 0.36 |
| impersonation | 1.00 | 0.12 | 0.22 |
| safe | 0.00 | 0.00 | 0.00 |

| true \ pred | blackmail | fraud | harassment | impersonation | safe |
|---|---|---|---|---|---|
| blackmail | 7 | 1 | 0 | 0 | 0 |
| fraud | 0 | 8 | 0 | 0 | 0 |
| harassment | 1 | 5 | 2 | 0 | 0 |
| impersonation | 1 | 3 | 1 | 1 | 2 |
| safe | 0 | 8 | 0 | 0 | 0 |
