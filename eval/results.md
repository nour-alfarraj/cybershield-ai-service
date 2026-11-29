# Text classifier evaluation

40 hand-written examples (20 Arabic, 20 English; 10 marked hard). Small set: treat numbers as indicative, not as a benchmark.

| Mode | Accuracy | Macro-F1 | Easy acc. | Hard acc. | Arabic acc. | English acc. |
|---|---|---|---|---|---|---|
| keywords only | 42% | 0.37 | 50% | 20% | 45% | 40% |
| model only (MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli) | 20% | 0.07 | 20% | 20% | 20% | 20% |
| keywords + model (as in analyze_text) | 28% | 0.20 | 30% | 20% | 20% | 35% |

## keywords only

| Label | Precision | Recall | F1 |
|---|---|---|---|
| blackmail | 1.00 | 0.62 | 0.77 |
| fraud | 1.00 | 0.50 | 0.67 |
| harassment | 0.00 | 0.00 | 0.00 |
| impersonation | 0.00 | 0.00 | 0.00 |
| safe | 0.26 | 1.00 | 0.41 |

| true \ pred | blackmail | fraud | harassment | impersonation | safe |
|---|---|---|---|---|---|
| blackmail | 5 | 0 | 0 | 0 | 3 |
| fraud | 0 | 4 | 0 | 0 | 4 |
| harassment | 0 | 0 | 0 | 0 | 8 |
| impersonation | 0 | 0 | 0 | 0 | 8 |
| safe | 0 | 0 | 0 | 0 | 8 |

## model only (MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli)

| Label | Precision | Recall | F1 |
|---|---|---|---|
| blackmail | 0.00 | 0.00 | 0.00 |
| fraud | 0.00 | 0.00 | 0.00 |
| harassment | 0.00 | 0.00 | 0.00 |
| impersonation | 0.20 | 1.00 | 0.33 |
| safe | 0.00 | 0.00 | 0.00 |

| true \ pred | blackmail | fraud | harassment | impersonation | safe |
|---|---|---|---|---|---|
| blackmail | 0 | 0 | 0 | 8 | 0 |
| fraud | 0 | 0 | 0 | 8 | 0 |
| harassment | 0 | 0 | 0 | 8 | 0 |
| impersonation | 0 | 0 | 0 | 8 | 0 |
| safe | 0 | 0 | 0 | 8 | 0 |

## keywords + model (as in analyze_text)

| Label | Precision | Recall | F1 |
|---|---|---|---|
| blackmail | 1.00 | 0.12 | 0.22 |
| fraud | 1.00 | 0.25 | 0.40 |
| harassment | 0.00 | 0.00 | 0.00 |
| impersonation | 0.22 | 1.00 | 0.36 |
| safe | 0.00 | 0.00 | 0.00 |

| true \ pred | blackmail | fraud | harassment | impersonation | safe |
|---|---|---|---|---|---|
| blackmail | 1 | 0 | 0 | 7 | 0 |
| fraud | 0 | 2 | 0 | 6 | 0 |
| harassment | 0 | 0 | 0 | 8 | 0 |
| impersonation | 0 | 0 | 0 | 8 | 0 |
| safe | 0 | 0 | 0 | 8 | 0 |
