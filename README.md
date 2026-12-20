
# LungLab

A deep learning chest X-ray classification project using DenseNet121 transfer learning to sort images into four classes:

- COVID
- Lung Opacity
- Normal
- Pneumonia

It also includes Grad-CAM heatmaps to highlight the areas that influenced a prediction.

> Note: Research and educational prototype only. Not for clinical diagnosis or medical decisions.

## App Preview

![LungLab Streamlit UI](assets/lunglab-preview.png)

## Overview

LungLab (formerly COVID X-ray AI) started during the final year of my MCA while building out my final-year ML work. After moving on to a wider setup with more classes and data, I kept this repo as a focused 4-class build covering the full pipeline: dataset prep, preprocessing, augmentation, fine-tuning, evaluation, Grad-CAM, a FastAPI service, a Streamlit UI, and PDF reporting.

## Model

Fine-tuned DenseNet121 initialized from ImageNet weights.

```text
Input X-ray
    │
    ▼
Preprocessing (224 x 224 x 3)
    │
    ▼
DenseNet121 (ImageNet weights, last 200 layers fine-tuned)
    │
    ▼
GlobalAveragePooling -> Dense(256) -> BN -> Dropout(0.5)
                     -> Dense(128) -> BN -> Dropout(0.3)
    │
    ▼
Softmax (4 classes)

```

### Training Setup

| Parameter | Value |
| --- | --- |
| Backbone | DenseNet121 |
| Input size | 224 x 224 x 3 |
| Batch size | 16 |
| Learning rate | 1e-4 |
| Epochs (max) | 25 |
| Optimizer | Adam |
| Loss | Categorical cross-entropy |
| Label smoothing | 0.02 |
| Augmentation | Rotation, zoom, shear, shift, flip, brightness |
| Seed | 42 |

Callbacks and training aids: early stopping, ReduceLROnPlateau, checkpoints, TensorBoard logs, class weights.

## Explainability (Grad-CAM)

Generates class activation heatmaps over input X-rays so predictions can be inspected alongside confidence scores rather than treated as raw labels.

## Evaluation

Evaluated on 5,912 chest X-ray images.

| Metric | Score |
| --- | --- |
| Accuracy | 96% |
| Weighted F1 | 0.96 |
| Macro F1 | 0.97 |

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| COVID | 1.00 | 0.97 | 0.99 |
| Lung Opacity | 0.97 | 0.92 | 0.94 |
| Normal | 0.95 | 0.99 | 0.97 |
| Pneumonia | 0.99 | 0.98 | 0.98 |

## 📈 Training Performance

| Accuracy | Loss |
| :---: | :---: |
| ![Training Accuracy](outputs/graphs/accuracy.png) | ![Training Loss](outputs/graphs/loss.png) |

## 📉 Evaluation Visualizations

| Confusion Matrix | ROC Curve |
| :---: | :---: |
| ![Confusion Matrix](outputs/results/matrices/confusion_matrix_20260328_085650.png) | ![ROC Curve](outputs/results/matrices/roc_curve_20260328_085650.png) |

## Architecture

```text
Chest X-ray -> Streamlit UI -> FastAPI -> DenseNet121 -> Prediction + Grad-CAM -> PDF Report

```

* `app/streamlit_app.py`: Upload form, patient fields, prediction view, Grad-CAM display, report download.
* `api/app.py`: Inference endpoint wiring prediction, Grad-CAM, and PDF generation.
* `models/`: Training, evaluation, Grad-CAM, and CLI/local prediction scripts.
* `scripts/`: Dataset cleaning, resizing, splitting, and checks.
* `utils/`: Model conversion and PDF report helpers.

## Project Layout

```text
LungLab/
├── api/app.py
├── app/streamlit_app.py
├── assets/lunglab-preview.png
├── models/
│   ├── gradcam.py
│   ├── model_evaluation.py
│   ├── model_training.py
│   ├── predict.py
│   └── test_model.py
├── notebooks/data_analysis.ipynb
├── outputs/
│   ├── graphs/
│   └── results/
├── scripts/
├── utils/
├── config.py
├── requirements_ml.txt
├── requirements_ui.txt
└── README.md

```

## Setup and Run

```bash
git clone [https://github.com/technopath-08/lunglab.git](https://github.com/technopath-08/lunglab.git)
cd lunglab
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements_ml.txt
pip install -r requirements_ui.txt

```

Start the API and UI in two terminals:

```bash
uvicorn api.app:app --reload

```

```bash
streamlit run app/streamlit_app.py

```

Note: The X-ray dataset and trained weights are not bundled in Git due to size and licensing constraints. For Streamlit Community Cloud deployment, point inference at local/cached artifacts or an external model URL rather than `127.0.0.1:8000`.

## Notes and Limitations

* Results depend on image quality, preprocessing, class balance, and domain shift outside the evaluation split.
* Kept separate from RespiraVision, which expands on this work with a larger dataset and broader scope.

## Author

Pritesh Kumar Dash

```

```
