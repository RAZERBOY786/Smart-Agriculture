"""
Predict the rice leaf disease for a single image using the trained model.

Usage:
    python predict.py --image leaf.jpg
    python predict.py --image leaf.jpg --model disease_model.joblib
"""

import argparse
import cv2
from leaf_disease_detection import imread_fast, feature_vector, load_model


def main():
    parser = argparse.ArgumentParser(description="Predict leaf disease with trained model")
    parser.add_argument("--image", required=True, help="Path to a leaf image")
    parser.add_argument("--model", default="disease_model.joblib", help="Trained model file")
    args = parser.parse_args()

    model, features_order = load_model(args.model)

    img = imread_fast(args.image)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")

    x = feature_vector(img).reshape(1, -1)
    label = model.predict(x)[0]
    probs = model.predict_proba(x)[0]

    print(f"\nImage      : {args.image}")
    print(f"Prediction : {label}")
    print("Confidence :")
    for cls, p in sorted(zip(model.classes_, probs), key=lambda t: -t[1]):
        print(f"  {cls:<22}: {p * 100:5.1f}%")


if __name__ == "__main__":
    main()
