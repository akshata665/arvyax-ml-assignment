# ArvyaX ML Internship Assignment
### Team ArvyaX · RevoltronX — *From Understanding Humans → To Guiding Them*

---

## Setup

### Requirements
```
Python >= 3.9
scikit-learn
xgboost
pandas
numpy
openpyxl
```

### Install
```bash
pip install scikit-learn xgboost pandas numpy openpyxl
```

---

## How to Run

```bash
python pipeline.py
```

**Make sure these two files are in the same folder:**
- `Sample_arvyax_reflective_dataset.xlsx`  ← training data
- `arvyax_test_inputs_120.xlsx`            ← test data

**Output:** `predictions.csv` (120 rows)

---

## Approach

### The Problem
This is NOT a standard classification problem. Real-world wellness journal data is:
- Short and vague ("kinda calm ...", "ok session")
- Contradictory (calm text + high stress metadata)
- Missing values (face hints, previous mood)
- Noisy labels (human annotations are inconsistent)

### Feature Engineering

| Feature Group | Method | Why |
|---|---|---|
| Journal text | TF-IDF (400 features, bigrams) | Captures word patterns locally |
| Emotion keywords | 12 hand-crafted flags | Domain-specific signals (e.g. "carrying too much" → overwhelmed) |
| Numerics | Median imputation | sleep, stress, energy, duration |
| Categoricals | Label encoding | ambience, time_of_day, face_emotion, reflection_quality |

### Model Choice

**Emotional State → XGBoost + Isotonic Calibration**
- Handles mixed feature types (text + tabular) natively
- CalibratedClassifierCV gives meaningful probability outputs for confidence scoring
- 6-class classification: calm, restless, neutral, focused, mixed, overwhelmed
- CV Accuracy: ~65%

**Intensity → XGBoost Regressor (ordinal)**
- Regression preserves ordinal structure (3 > 2 > 1), unlike pure classification
- Output rounded and clipped to [1, 5]

### Decision Engine (What + When)

Rule-based fusion of: predicted state + intensity + stress + energy + time of day.

| State | Condition | Action |
|---|---|---|
| overwhelmed/restless | intensity ≥ 3 | box_breathing |
| overwhelmed/restless/mixed | intensity < 3 | journaling |
| focused | energy ≥ 3 | deep_work |
| calm/neutral | energy ≥ 4 | light_planning |
| neutral | energy < 4 | rest |
| any | stress ≥ 4 | yoga |

Timing uses time_of_day + state arousal level.

### Uncertainty Modeling

```
confidence = max(class probability from calibrated model)
uncertain_flag = 1 if:
    - confidence < 0.50, OR
    - entropy > 65% of max, OR
    - word_count ≤ 4 (text too short), OR
    - any key field is missing
```

The system knows when it doesn't know. This is a feature, not a bug.

---

## File Structure

```
arvyax_submission/
├── pipeline.py                           ← Main pipeline (run this)
├── Sample_arvyax_reflective_dataset.xlsx ← Training data (1200 rows)
├── arvyax_test_inputs_120.xlsx           ← Test data (120 rows)
├── predictions.csv                       ← Generated output
├── README.md
├── ERROR_ANALYSIS.md
└── EDGE_PLAN.md
```

---

## Output Format

```
id | predicted_state | predicted_intensity | confidence | uncertain_flag | what_to_do | when_to_do | supportive_message
```

---

## Key Results

| Metric | Value |
|---|---|
| CV Accuracy (state) | ~65% (6-class) |
| CV MAE (intensity) | ~1.38 |
| Uncertain predictions | 82 / 120 (68%) |
| Mean confidence | 0.52 |

The high uncertain rate reflects honest epistemic humility — short/vague journal
entries genuinely don't have enough signal. A system that admits uncertainty is
more trustworthy than one that fakes confidence.

---

## Philosophy
> AI should not just understand humans. It should help them move toward a better state.
>
> — Team ArvyaX
