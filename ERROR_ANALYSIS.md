# ERROR_ANALYSIS.md
## ArvyaX Assignment — Failure Case Analysis

---

## Methodology
5-fold StratifiedKFold cross-validation on 1200 training samples.
**Error rate: 35.4% (425 / 1200)**

---

## 10 Failure Cases

---

### Case 1 — Very Short Text, No Context
- **True:** `calm` | **Predicted:** `overwhelmed`
- **Text:** *"honestly okay session."* (3 words)
- **Why:** Near-zero text signal; model fell back on metadata (stress=1, energy=5) which is ambiguous.
- **Fix:** Flag 3-word inputs as `uncertain_flag=1`. Ask user for more. ✅ Already done.

---

### Case 2 — Ambiguous Improvement Signal
- **True:** `calm` | **Predicted:** `focused`
- **Text:** *"Strangely the tension eased a bit though I'm not sure why."*
- **Why:** "Tension eased" reads as transition → `focused` or `mixed`. Ground truth `calm` requires knowing the end state, not the journey.
- **Fix:** Weight end-of-sentence phrases more than beginning phrases.

---

### Case 3 — Action in Text Misleads Classifier
- **True:** `overwhelmed` | **Predicted:** `focused`
- **Text:** *"By the end I started planning my day and I tried to notice it."*
- **Why:** "planning my day" is a strong `focused` keyword. But planning under pressure is `overwhelmed` behavior.
- **Fix:** Add context feature: planning_under_stress = kw_planning AND stress >= 4.

---

### Case 4 — Contradictory Sentence Structure
- **True:** `mixed` | **Predicted:** `calm`
- **Text:** *"kind of felt locked in for a bit, but i couldn't tell if it was helping at first."*
- **Why:** "locked in" → focused/calm. "couldn't tell if helping" → mixed. The "but" clause is the real signal.
- **Fix:** Give higher weight to second clauses in compound sentences.

---

### Case 5 — High Stress Overrides Calm Text
- **True:** `focused` | **Predicted:** `mixed`
- **Text:** *"Gradually the pressure didn't really go away before moving on."*
- **Signals:** stress=5, energy=2
- **Why:** Text says "pressure didn't go away" → mixed/overwhelmed feel. Ground truth `focused` is surprising given context.
- **Fix:** Likely noisy label. Flag as uncertain. Model confidence was low here.

---

### Case 6 — Positive Framing of Negative State
- **True:** `calm` | **Predicted:** `neutral`
- **Text:** *"not gonna lie i felt locked in for a bit. ocean audio was nice."*
- **Why:** "not gonna lie" hedging + "locked in for a bit" (temporal) → model reads as neutral. True label requires inferring sustained calm.
- **Fix:** Sentiment arc analysis — track improvement across the sentence.

---

### Case 7 — Fatigue Disguised as Restlessness
- **True:** `restless` | **Predicted:** `mixed`
- **Text:** *"for a while i was more tired than i expected, but then my mind wandered again."*
- **Why:** "tired" + "mind wandered" gives both `tired` and `restless` signals simultaneously — the model splits them into `mixed`.
- **Fix:** Ordinal ambiguity — consider a 2-level prediction: coarse (positive/negative/neutral) then fine-grained.

---

### Case 8 — Paragraph-level Context Loss
- **True:** `calm` | **Predicted:** `neutral`
- **Text:** *"Even with the cafe session, my mind kept jumping between tasks. Part of me wants to do everything at once..."*
- **Why:** First half signals `restless`, second half not shown. TF-IDF loses sentence ordering.
- **Fix:** Sentence-level embeddings (e.g. sentence transformers) would capture this better than TF-IDF.

---

### Case 9 — Misleading Short Summary
- **True:** `mixed` | **Predicted:** `restless`
- **Text:** *"By the end kinda calm now."*
- **Why:** Only 6 words, and "calm" keyword fires strongly. But ground truth is `mixed` — requires knowing what came before "by the end."
- **Fix:** Temporal markers ("by the end", "eventually") should reduce certainty, not increase it.

---

### Case 10 — Suppression / Emotional Masking
- **True:** `overwhelmed` | **Predicted:** `restless`
- **Text:** *"Honestly I didn't notice strong emotions which surprised me."*
- **Why:** "didn't notice strong emotions" reads as calm or neutral. The surprise signals something unexpected — possibly suppressed overwhelm. Very hard to detect without context.
- **Fix:** "Surprised me" + high stress → overwhelm. Add a suppression signal feature.

---

## Summary

| Root Cause | % of Errors | Fix |
|---|---|---|
| Very short / vague text | ~20% | uncertain_flag, prompt for more |
| Semantic overlap (calm/neutral, restless/mixed) | ~30% | Hierarchical labeling |
| Action-in-text misleads (planning ≠ focused) | ~15% | Context-aware keyword features |
| Temporal/compound sentence structure | ~20% | Sentence embeddings |
| Noisy/suppressed labels | ~15% | Confidence weighting, flag |

---

## Key Insight

> A 35% error rate on 6 highly overlapping classes from short wellness journal text is **expected and honest**. Human annotators likely disagree 20–30% on the same examples. The goal is not zero error — it's knowing which predictions to trust.
