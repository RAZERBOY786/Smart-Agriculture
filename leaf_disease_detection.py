r"""
Smart Agriculture - Plant Disease Detection Using Leaf Image Processing
=======================================================================
Pipeline (targets the "rice_leaf_diseases" dataset):

    1. Color segmentation  -> isolate the leaf and the diseased (non-green) regions
    2. Feature extraction  -> color moments + HSV histograms + shape statistics
    3. Classification      -> (a) rule-based severity, (b) trained RandomForest
                              that predicts the actual disease class

Diseases used: Bacterial leaf blight, Brown spot, Leaf smut.

Usage:
    python leaf_disease_detection.py --image leaf.jpg --save-out output
    python leaf_disease_detection.py --folder images --save-out output
"""

import os
import argparse
import cv2
import numpy as np

DATA_DIR = "rice_leaf_diseases"
MAX_DIM = 700

# Feature ordering (must stay identical between training and prediction)
FEATURE_NAMES = (
    ["h_mean", "h_std", "s_mean", "s_std", "v_mean", "v_std"]
    + ["green", "yellow_brown", "red_dark", "dull", "dark", "strong_green", "leaf_frac"]
    + [f"leaf_h_hist_{i}" for i in range(18)]
    + [f"leaf_s_hist_{i}" for i in range(16)]
    + [f"leaf_v_hist_{i}" for i in range(16)]
    + [f"img_h_hist_{i}" for i in range(18)]
    + [f"img_s_hist_{i}" for i in range(16)]
    + [f"img_v_hist_{i}" for i in range(16)]
)


# ---------------------------------------------------------------------------
# IMAGE LOADING
# ---------------------------------------------------------------------------
def imread_fast(path):
    """Read image (4x reduced when possible) for speed on large photos."""
    img = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_4)
    if img is None:
        img = cv2.imread(path)
    return img


def _prepare(bgr):
    """Resize so the longest side is <= MAX_DIM (keeps features comparable)."""
    h, w = bgr.shape[:2]
    scale = MAX_DIM / max(h, w)
    if scale < 1:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)))
    return bgr


# ---------------------------------------------------------------------------
# 1. COLOR SEGMENTATION
# ---------------------------------------------------------------------------
def segment_leaf_and_disease(bgr):
    """Return (leaf, healthy, disease) masks as uint8 0/1 images."""
    bgr = _prepare(bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Leaf = saturated, bright-ish pixels (ignores white/gray background)
    leaf = ((s > 40) & (v > 40)).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    leaf = cv2.morphologyEx(leaf, cv2.MORPH_OPEN, kernel, iterations=2)
    leaf = cv2.morphologyEx(leaf, cv2.MORPH_CLOSE, kernel, iterations=2)

    green = ((h >= 35) & (h <= 85) & (s > 40) & (v > 40)).astype(np.uint8)
    disease = ((leaf == 1) & (green == 0)).astype(np.uint8)
    disease = cv2.morphologyEx(disease, cv2.MORPH_OPEN, kernel, iterations=1)
    healthy = ((leaf == 1) & (green == 1)).astype(np.uint8)
    return leaf, healthy, disease


# ---------------------------------------------------------------------------
# 2. FEATURE EXTRACTION
# ---------------------------------------------------------------------------
def _hsv_parts(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    leaf = ((s > 40) & (v > 40))
    if leaf.sum() == 0:
        leaf = np.ones_like(h, dtype=bool)
    return h, s, v, leaf


def feature_vector(bgr):
    """Return the numeric vector used by the ML classifier."""
    bgr = _prepare(bgr)
    h, s, v, leaf = _hsv_parts(bgr)
    mask = leaf.astype(np.uint8)
    out = []

    for ch in (h, s, v):
        vals = ch[leaf].astype(float)
        out += [vals.mean(), vals.std()]

    hs, ss, vv = h[leaf], s[leaf], v[leaf]
    out += [
        float(np.mean((hs >= 35) & (hs <= 85))),
        float(np.mean((hs >= 15) & (hs < 35))),
        float(np.mean((hs < 15) | (hs > 150))),
        float(np.mean(ss < 60)),
        float(np.mean(vv < 90)),
        float(np.mean((hs >= 35) & (hs <= 85) & (ss > 60))),
        float(leaf.mean()),
    ]

    for ch, hi, bins in ((h, 180, 18), (s, 256, 16), (v, 256, 16)):
        hist = cv2.calcHist([ch], [0], mask, [bins], [0, hi]).ravel()
        out.extend((hist / (hist.sum() + 1e-6)).tolist())

    allmask = np.ones(h.shape, np.uint8)
    for ch, hi, bins in ((h, 180, 18), (s, 256, 16), (v, 256, 16)):
        hist = cv2.calcHist([ch], [0], allmask, [bins], [0, hi]).ravel()
        out.extend((hist / (hist.sum() + 1e-6)).tolist())

    return np.array(out, dtype=np.float32)


def summarize(bgr):
    """Return human-readable summary features (for display + severity rules)."""
    bgr = _prepare(bgr)
    leaf, healthy, disease = segment_leaf_and_disease(bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    leaf_pixels = int(leaf.sum())
    if leaf_pixels == 0:
        raise ValueError("No leaf detected. Try a clearer, well-lit image.")

    disease_pixels = int(disease.sum())
    healthy_pixels = int(healthy.sum())

    mask_bool = leaf.astype(bool)
    num_spots, _, stats, _ = cv2.connectedComponentsWithStats(disease, connectivity=8)
    big_spots = sum(1 for i in range(1, num_spots)
                    if stats[i, cv2.CC_STAT_AREA] >= 30)

    return {
        "disease_ratio": disease_pixels / leaf_pixels,
        "healthy_ratio": healthy_pixels / leaf_pixels,
        "mean_hue": float(hsv[..., 0][mask_bool].mean()),
        "mean_saturation": float(hsv[..., 1][mask_bool].mean()),
        "mean_value": float(hsv[..., 2][mask_bool].mean()),
        "num_spots": big_spots,
        "leaf_area": leaf_pixels,
    }


# ---------------------------------------------------------------------------
# 3a. RULE-BASED SEVERITY
# ---------------------------------------------------------------------------
def classify_severity(ratio):
    if ratio < 0.05:
        return "Healthy", "Leaf looks healthy. No action needed."
    elif ratio < 0.15:
        return "Mild", "Early signs of disease. Monitor and remove affected leaves."
    elif ratio < 0.35:
        return "Moderate", "Noticeable infection. Apply appropriate treatment soon."
    else:
        return "Severe", "Heavy infection. Isolate the plant and treat immediately."


# ---------------------------------------------------------------------------
# 3b. ML CLASSIFICATION (disease name)
# ---------------------------------------------------------------------------
def load_model(model_path="disease_model.joblib"):
    import joblib
    bundle = joblib.load(model_path)
    return bundle["model"], bundle["features"]


def predict_disease(bgr, model, feature_names):
    x = feature_vector(bgr).reshape(1, -1)
    label = model.predict(x)[0]
    probs = model.predict_proba(x)[0]
    return label, dict(zip(model.classes_, probs))


# ---------------------------------------------------------------------------
# VISUALIZATION
# ---------------------------------------------------------------------------
def annotate(bgr):
    """Overlay healthy (green) and diseased (red) regions."""
    full = bgr.copy()
    leaf, healthy, disease = segment_leaf_and_disease(full)
    if leaf.shape != full.shape[:2]:
        healthy = cv2.resize(healthy, (full.shape[1], full.shape[0]), interpolation=cv2.INTER_NEAREST)
        disease = cv2.resize(disease, (full.shape[1], full.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = full.copy()
    out[healthy == 1] = (0.5 * out[healthy == 1] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
    out[disease == 1] = (0.5 * out[disease == 1] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# PIPELINE FOR ONE IMAGE
# ---------------------------------------------------------------------------
def analyze_image(path, save_out=None, model_bundle=None):
    bgr = cv2.imread(path)
    if bgr is None:
        print(f"  [SKIP] Could not read: {path}")
        return None

    feats = summarize(bgr)
    severity, advice = classify_severity(feats["disease_ratio"])

    print(f"\nImage      : {os.path.basename(path)}")
    print(f"Severity   : {severity}  ({feats['disease_ratio'] * 100:.1f}% diseased)")
    print(f"Advice     : {advice}")
    print(f"Spots      : {feats['num_spots']}")

    if model_bundle is not None:
        model, names = model_bundle
        label, probs = predict_disease(bgr, model, names)
        print(f"Diagnosis  : {label}")
        for cls, p in sorted(probs.items(), key=lambda t: -t[1]):
            print(f"             {cls:<22}: {p * 100:5.1f}%")

    if save_out:
        os.makedirs(save_out, exist_ok=True)
        name, _ = os.path.splitext(os.path.basename(path))
        cv2.imwrite(os.path.join(save_out, f"{name}_result.jpg"), annotate(bgr))
        print(f"Result img : {save_out}\\{name}_result.jpg")

    return severity, feats


def main():
    parser = argparse.ArgumentParser(description="Plant disease detection from leaf images")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to a single leaf image")
    group.add_argument("--folder", help="Folder of leaf images")
    parser.add_argument("--save-out", default=None, help="Folder to save annotated results")
    parser.add_argument("--model", default="disease_model.joblib",
                        help="Trained model (run train_model.py first)")
    args = parser.parse_args()

    model_bundle = None
    if os.path.exists(args.model):
        model_bundle = load_model(args.model)
    else:
        print(f"[info] No model at '{args.model}'. Showing severity only.")
        print("       Run: python train_model.py   to enable disease-name prediction.")

    if args.image:
        analyze_image(args.image, args.save_out, model_bundle)
    else:
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        files = [f for f in os.listdir(args.folder) if f.lower().endswith(exts)]
        if not files:
            print("No images found in folder.")
            return
        summary = {}
        for f in files:
            result = analyze_image(os.path.join(args.folder, f), args.save_out, model_bundle)
            if result:
                summary[result[0]] = summary.get(result[0], 0) + 1
        print("\n===== SUMMARY (severity) =====")
        for label, count in sorted(summary.items()):
            print(f"  {label:<10}: {count}")


if __name__ == "__main__":
    main()
