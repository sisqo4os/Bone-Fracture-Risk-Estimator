#!/usr/bin/env python3
# =========================================================
# Model   16: Bone Fracture Risk Estimator
# Domain : Health & Medicine
# File   : bone_fracture_risk_estimator.onnx
# Output : fracture_risk_score
# =========================================================
# Estimates osteoporotic fracture risk using bone density proxies and fall risk factors.
#
# Input features (shape [1, 5]):
#   [0] age_norm                       — Age / 90
#   [1] female_postmeno                — Post-menopausal female 1=yes
#   [2] low_calcium_diet               — Low calcium intake 0–1
#   [3] smoking                        — Smoker 1=yes
#   [4] fall_risk                      — Fall risk score 0–1
#
# Score < 0.5 → LOW FRACTURE RISK ✅
# Score ≥ 0.5 → HIGH FRACTURE RISK 🦴
#
# Run : py run_bone_fracture_risk_estimator.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bone_fracture_risk_estimator.onnx")

print(f"\nLoading bone_fracture_risk_estimator.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGH FRACTURE RISK 🦴" if score >= 0.5 else "LOW FRACTURE RISK ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Bone Fracture Risk Estimator — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Young active male", "values": [0.2, 0.0, 0.1, 0.0, 0.1], "expected": "LOW RISK"},
    {"label": "Elderly post-meno smoker", "values": [0.9, 1.0, 0.8, 1.0, 0.8], "expected": "HIGH RISK"},
    {"label": "Middle-aged low calcium", "values": [0.4, 0.5, 0.8, 0.0, 0.3], "expected": "HIGH RISK"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: age_norm, female_postmeno, low_calcium_diet, smoking, fall_risk\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
