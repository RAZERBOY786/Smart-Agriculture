"""
Web tester for the rice leaf disease detector.

Run:
    python app.py
Then open: http://127.0.0.1:5000
"""

import os
import base64
import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template

from leaf_disease_detection import (
    summarize, classify_severity, annotate, load_model, predict_disease,
)

app = Flask(__name__)
MODEL_PATH = "disease_model.joblib"

model = None
feature_names = None
if os.path.exists(MODEL_PATH):
    model, feature_names = load_model(MODEL_PATH)


def encode_image(bgr):
    ok, buf = cv2.imencode(".jpg", bgr)
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return "data:image/jpeg;base64," + b64


@app.route("/")
def index():
    return render_template("index.html", has_model=model is not None)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400

    data = np.frombuffer(request.files["image"].read(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify({"error": "Could not read that file as an image."}), 400

    try:
        feats = summarize(bgr)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    severity, advice = classify_severity(feats["disease_ratio"])
    result = {
        "severity": severity,
        "advice": advice,
        "disease_ratio": round(feats["disease_ratio"] * 100, 1),
        "spots": feats["num_spots"],
        "annotated": encode_image(annotate(bgr)),
        "prediction": None,
        "confidence": [],
    }

    if model is not None:
        label, probs = predict_disease(bgr, model, feature_names)
        result["prediction"] = label
        result["confidence"] = sorted(
            [{"label": k, "prob": round(v * 100, 1)} for k, v in probs.items()],
            key=lambda x: -x["prob"],
        )

    return jsonify(result)


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(host="127.0.0.1", port=5000, debug=False)
