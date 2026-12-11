# Smart Agriculture - Plant Disease Detection Using Leaf Image Processing

A simple Python pipeline that detects rice leaf diseases from leaf images using
**color segmentation**, **feature extraction**, and **classification**.

**Dataset:** `rice_leaf_diseases/` (3 classes, 40 images each)
- Bacterial leaf blight
- Brown spot
- Leaf smut

## How it works

1. **Color segmentation** - convert to HSV, isolate the leaf (saturated pixels)
   and separate healthy green from diseased (brown/yellow/dark) areas.
2. **Feature extraction** - color moments, HSV histograms (leaf + whole image),
   disease ratios, spot count -> 113 features.
3. **Classification**
   - Rule-based severity: Healthy / Mild / Moderate / Severe.
   - RandomForest model that predicts the actual disease name.

## Setup

```powershell
pip install -r requirements.txt
```

## 1. Train the model (uses rice_leaf_diseases by default)

```powershell
python train_model.py
```

Expected output ~ **89% cross-validation accuracy** and saves `disease_model.joblib`.

## 2. Predict

```powershell
# Single image (shows severity + disease name + confidence)
python leaf_disease_detection.py --image "rice_leaf_diseases\Brown spot\DSC_0100.jpg" --save-out output

# Or just the disease name
python predict.py --image "rice_leaf_diseases\Leaf smut\DSC_0293.JPG"

# Whole folder
python leaf_disease_detection.py --folder "rice_leaf_diseases\Brown spot" --save-out output
```

Annotated results (green = healthy, red = diseased) are saved in `output/`.

## Files

| File | Purpose |
|------|---------|
| `leaf_disease_detection.py` | Main pipeline: segmentation + features + severity + prediction |
| `train_model.py` | Train RandomForest on `rice_leaf_diseases/` |
| `predict.py` | Quick prediction for one image |
| `rice_leaf_diseases/` | The dataset (3 disease folders) |
| `disease_model.joblib` | Saved model (created by `train_model.py`) |
| `requirements.txt` | Dependencies |

## Reusable prompt

> Build a simple Python project "Smart Agriculture - Plant Disease Detection
> Using Leaf Image Processing" using the `rice_leaf_diseases` dataset with
> classes Bacterial leaf blight, Brown spot, and Leaf smut. Use OpenCV to do HSV
> color segmentation (isolate leaf + diseased regions), extract color-moment and
> HSV-histogram features, and train a RandomForest classifier to predict the
> disease name. Also show a rule-based severity (Healthy/Mild/Moderate/Severe).
> Save an annotated image highlighting healthy pixels green and diseased red.
> Keep the code simple and modular.

# Smart-Agriculture
