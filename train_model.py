"""
Train a RandomForest classifier on the rice leaf dataset.

Dataset layout:
    rice_leaf_diseases/
        Bacterial leaf blight/*.jpg
        Brown spot/*.jpg
        Leaf smut/*.jpg

Usage:
    python train_model.py
    python train_model.py --data rice_leaf_diseases --model disease_model.joblib
"""

import os
import argparse
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report
import joblib

from leaf_disease_detection import imread_fast, feature_vector, FEATURE_NAMES, DATA_DIR

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_dataset(data_dir):
    if not os.path.isdir(data_dir):
        raise SystemExit(f"Dataset folder not found: {data_dir}")

    classes = sorted(d for d in os.listdir(data_dir)
                     if os.path.isdir(os.path.join(data_dir, d)))
    if not classes:
        raise SystemExit("No class sub-folders found inside the dataset folder.")

    X, y = [], []
    for cls in classes:
        cls_dir = os.path.join(data_dir, cls)
        count = 0
        for f in os.listdir(cls_dir):
            if not f.lower().endswith(EXTS):
                continue
            img = imread_fast(os.path.join(cls_dir, f))
            if img is None:
                continue
            X.append(feature_vector(img))
            y.append(cls)
            count += 1
        print(f"  {cls:<22}: {count} images")
    return np.array(X), np.array(y), classes


def main():
    parser = argparse.ArgumentParser(description="Train rice leaf disease classifier")
    parser.add_argument("--data", default=DATA_DIR, help="Dataset folder with class sub-folders")
    parser.add_argument("--model", default="disease_model.joblib", help="Output model file")
    args = parser.parse_args()

    print(f"Loading dataset from '{args.data}' ...")
    X, y, classes = load_dataset(args.data)
    if len(X) < 10:
        raise SystemExit("Not enough images to train.")
    print(f"Total samples: {len(X)} | Features: {X.shape[1]} | Classes: {classes}")

    clf = RandomForestClassifier(n_estimators=300, random_state=42)

    # Cross-validation estimate (shuffled -> fair, order-independent)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(clf, X, y, cv=cv)
    print(f"\nCross-validation accuracy: {scores.mean() * 100:.2f}% "
          f"(folds: {np.round(scores, 2)})")

    # Final model trained on the full dataset
    clf.fit(X, y)
    print("\nClassification report (on training data, sanity check):")
    print(classification_report(y, clf.predict(X), zero_division=0))

    joblib.dump({"model": clf, "features": FEATURE_NAMES, "classes": classes}, args.model)
    print(f"Model saved to: {args.model}")


if __name__ == "__main__":
    main()
