# EDGE_PLAN.md
## On-Device / Mobile Deployment Plan
### ArvyaX — ArvyaX Wellness AI

---

## Why On-Device Matters for ArvyaX

Wellness data is deeply personal. Running inference locally means:
- No user data leaves the device
- Works offline (forest retreats, no-signal zones)
- Zero latency for real-time feedback
- Reduced cloud costs at scale

---

## Current System Profile

| Component | Size | Latency (CPU) |
|---|---|---|
| TF-IDF Vectorizer | ~50 KB | <1 ms |
| XGBoost Classifier | ~800 KB | ~5 ms |
| XGBoost Regressor | ~600 KB | ~5 ms |
| Total pipeline | **~1.5 MB** | **<15 ms** |

This already fits on-device with zero optimization needed.

---

## Mobile Deployment Stack

### Option A: Python on Mobile (Prototyping / Android)
```
Chaquopy (Android) or Pyto/Pythonista (iOS)
- Ship scikit-learn + XGBoost as bundled assets
- Full Python inference, ~15 MB app overhead
- Good for MVP / demo
```

### Option B: ONNX Export (Production)
```
1. Train XGBoost as normal
2. Export with sklearn-onnx / onnxmltools
3. Run with onnxruntime-mobile on Android/iOS
- Runtime size: ~2 MB
- Inference: <5 ms on mid-range phones
- Cross-platform (Android + iOS)
```

### Option C: TensorFlow Lite (If switching to neural backend)
```
- Convert small LSTM / DistilBERT to .tflite
- ~20–50 MB for tiny transformer
- Quantize to INT8: halve size, <10% accuracy drop
```

---

## Recommended Production Path

```
Training (cloud):
  → XGBoost + TF-IDF → ONNX export
  
On-device (mobile):
  → TF-IDF vectorizer (pickled / JSON vocab)
  → ONNX runtime inference
  → Rule-based decision engine (pure Python/Kotlin/Swift)
  
Update strategy:
  → Monthly model refresh via small delta download
  → Vocab and rules stay frozen between major versions
```

---

## Optimization Techniques

### 1. Model Pruning (XGBoost)
```python
# Reduce tree depth and count for mobile
xgb.XGBClassifier(n_estimators=50, max_depth=3)
# Trade: ~5% accuracy drop, 60% size reduction
```

### 2. TF-IDF Vocabulary Reduction
- Use top 50 features instead of 200
- Prune features with importance < 0.001
- Vocabulary size: ~5 KB instead of 50 KB

### 3. Quantization (if using neural model)
- INT8 quantization: 4x size reduction
- Dynamic range quantization: minimal accuracy loss
- Use `torch.quantization` or TFLite converter

### 4. Decision Engine
- Pure rule-based: zero ML overhead
- JSON config file for rules (hot-swappable without model update)

---

## Latency Budget (Target: <100ms end-to-end)

| Step | Time |
|---|---|
| Text preprocessing + TF-IDF | <5 ms |
| ONNX inference (state + intensity) | <10 ms |
| Uncertainty computation | <1 ms |
| Decision engine | <1 ms |
| Message generation (template) | <1 ms |
| **Total** | **<20 ms** |

---

## Privacy & Data Handling

- All inference happens on-device
- Journal text never transmitted
- Only anonymized aggregate usage stats (opt-in) sent to cloud
- Model weights are read-only assets, not updatable by server

---

## Tradeoffs Summary

| Approach | Size | Accuracy | Latency | Offline |
|---|---|---|---|---|
| Current (XGBoost + ONNX) | 1.5 MB | High | <20 ms | ✅ |
| TF-IDF + Tiny LSTM | 5 MB | Higher | <30 ms | ✅ |
| DistilBERT (quantized) | 40 MB | Highest | ~150 ms | ✅ |
| Cloud API (no LLM) | 0 MB | Highest | 200–500 ms | ❌ |

**Recommended for ArvyaX v1:** XGBoost + ONNX — best balance of accuracy, privacy, and speed.

---

## Future: Federated Learning

When scale grows:
- Train local model updates on-device
- Aggregate gradients (not data) via federated averaging
- Continuously improve without collecting raw journal text
- Framework: TensorFlow Federated or Flower

---

## Summary

The current pipeline is already edge-ready. With ONNX export, ArvyaX can deliver private, offline, sub-20ms emotional intelligence on any mid-range smartphone — no internet required, no user data at risk.
