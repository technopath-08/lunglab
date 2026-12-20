# ------------------------------------------------------------
# LungLab (COVID X-ray AI) Prediction Script
# ------------------------------------------------------------

import json
import os
import sys
from datetime import datetime
from functools import lru_cache

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

try:
    from config import IMG_SIZE
except ImportError:
    IMG_SIZE = (224, 224)

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

CHECKPOINT_DIR = os.path.join(ROOT_DIR, "outputs", "training", "checkpoints")
LABELS_DIR = os.path.join(ROOT_DIR, "outputs", "results", "metrics")

# ------------------------------------------------------------
# LOAD LATEST MODEL
# ------------------------------------------------------------


def load_latest_model():
    if not os.path.exists(CHECKPOINT_DIR):
        raise FileNotFoundError(f"Checkpoints folder not found: {CHECKPOINT_DIR}")

    model_files = [
        os.path.join(CHECKPOINT_DIR, f)
        for f in os.listdir(CHECKPOINT_DIR)
        if f.endswith(".h5") or f.endswith(".keras")
    ]

    if not model_files:
        raise FileNotFoundError(f"No model checkpoint found in: {CHECKPOINT_DIR}")

    latest_model_path = max(model_files, key=os.path.getmtime)
    model = tf.keras.models.load_model(latest_model_path, compile=False)

    print(f"Model loaded: {os.path.basename(latest_model_path)}")
    return model


# ------------------------------------------------------------
# LOAD CLASS LABELS
# ------------------------------------------------------------


def load_class_labels():
    if not os.path.exists(LABELS_DIR):
        raise FileNotFoundError(f"Labels directory not found: {LABELS_DIR}")

    files = sorted(os.listdir(LABELS_DIR))

    # Priority 1: class_names.npy
    npy_files = [f for f in files if "class_names" in f and f.endswith(".npy")]
    if npy_files:
        latest = npy_files[-1]
        path = os.path.join(LABELS_DIR, latest)
        class_names = np.load(path, allow_pickle=True).tolist()
        print(f"Class names loaded from: {latest}")
        return class_names

    # Priority 2: JSON fallback
    json_files = [f for f in files if "class_labels" in f and f.endswith(".json")]
    if json_files:
        latest = json_files[-1]
        path = os.path.join(LABELS_DIR, latest)

        with open(path, "r", encoding="utf-8") as f:
            class_dict = json.load(f)

        class_names = [None] * len(class_dict)
        for k, v in class_dict.items():
            class_names[int(v)] = k

        print(f"Class names loaded from JSON fallback: {latest}")
        return class_names

    raise FileNotFoundError(f"No class labels found in: {LABELS_DIR}")


@lru_cache(maxsize=1)
def get_predictor_artifacts():
    model = load_latest_model()
    class_names = load_class_labels()
    return model, class_names


# ------------------------------------------------------------
# PREPROCESS IMAGE
# ------------------------------------------------------------


def preprocess_image(img_path, target_size=IMG_SIZE):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0)


# ------------------------------------------------------------
# PREDICTION FUNCTION
# ------------------------------------------------------------


def predict_image(img_path, model, class_names):
    img_array = preprocess_image(img_path, target_size=IMG_SIZE)

    preds = model.predict(img_array, verbose=0)
    probs = preds[0]

    class_index = int(np.argmax(probs))
    confidence = float(probs[class_index])

    top_indices = np.argsort(probs)[-2:][::-1]
    top_2 = [
        {
            "class": class_names[int(i)],
            "probability": float(probs[int(i)]),
        }
        for i in top_indices
    ]

    return {
        "class_name": class_names[class_index],
        "class_index": class_index,
        "confidence": confidence,
        "all_probabilities": [float(p) for p in probs],
        "top_2": top_2,
    }


def predict_single_image(img_path):
    model, class_names = get_predictor_artifacts()
    return predict_image(img_path, model, class_names)


# ------------------------------------------------------------
# MAIN (CLI USAGE)
# ------------------------------------------------------------

if __name__ == "__main__":
    input_path = os.path.join(ROOT_DIR, "dataset", "split", "test", "covid")

    image_paths = []
    if os.path.isfile(input_path):
        image_paths.append(input_path)
    else:
        for root, _, files in os.walk(input_path):
            for file in files:
                if file.lower().endswith((".png", ".jpg", ".jpeg")):
                    image_paths.append(os.path.join(root, file))

    image_paths = sorted(image_paths)

    try:
        print("\nStarting Prediction...\n")
        model, class_names = get_predictor_artifacts()

        for img_path in image_paths:
            print(f"\nProcessing: {img_path}")
            print("=" * 50)

            result = predict_image(img_path, model, class_names)

            print("\nPrediction Result:")
            print(f"Class       : {result['class_name']}")
            print(f"Confidence  : {result['confidence']:.4f} ({result['confidence'] * 100:.2f}%)")
            print(f"Class Index : {result['class_index']}")

            print("\nAll Probabilities:")
            for i, prob in enumerate(result["all_probabilities"]):
                print(f"{class_names[i]} : {prob:.4f}")

            print("\nTop-2 Predictions:")
            for item in result["top_2"]:
                print(f"{item['class']} -> {item['probability']:.4f}")

            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.join(ROOT_DIR, "outputs", "predictions")
            os.makedirs(output_dir, exist_ok=True)

            filename = os.path.splitext(os.path.basename(img_path))[0]
            file_path = os.path.join(output_dir, f"prediction_{filename}_{run_id}.json")

            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "image_path": img_path,
                        "timestamp": run_id,
                        "model_used": "latest_from_checkpoints",
                        "result": result,
                    },
                    f,
                    indent=4,
                )

            print(f"\nPrediction saved at: {file_path}")

    except Exception as e:
        print(f"\nError: {e}")