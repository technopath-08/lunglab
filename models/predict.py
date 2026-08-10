# ------------------------------------------------------------
# COVID X-ray Prediction Script 
# ------------------------------------------------------------

import os
import json
import numpy as np
import tensorflow as tf
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *
from datetime import datetime
from tensorflow.keras.preprocessing import image

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

# Paths
CHECKPOINT_DIR = os.path.join("outputs", "training", "checkpoints")
LABELS_DIR = os.path.join("outputs", "results", "metrics")

# ------------------------------------------------------------
# LOAD LATEST MODEL
# ------------------------------------------------------------

def load_latest_model():
    if not os.path.exists(CHECKPOINT_DIR):
        raise FileNotFoundError("❌ Checkpoints folder not found!")

    model_files = [
        os.path.join(CHECKPOINT_DIR, f)
        for f in os.listdir(CHECKPOINT_DIR)
        if f.endswith(".h5")
    ]

    if not model_files:
        raise Exception("❌ No model found in checkpoints!")

    latest_model_path = max(model_files, key=os.path.getctime)

    model = tf.keras.models.load_model(latest_model_path)

    print(f"✅ Model loaded: {os.path.basename(latest_model_path)}")
    return model


# ------------------------------------------------------------
# LOAD CLASS LABELS
# ------------------------------------------------------------

def load_class_labels():
    if not os.path.exists(LABELS_DIR):
        raise FileNotFoundError("❌ Labels directory not found!")

    files = sorted(os.listdir(LABELS_DIR))

    # 🔥 Priority 1: class_names.npy (best)
    npy_files = [f for f in files if "class_names" in f and f.endswith(".npy")]
    if npy_files:
        latest = npy_files[-1]
        path = os.path.join(LABELS_DIR, latest)
        class_names = np.load(path, allow_pickle=True).tolist()

        print(f"✅ Class names loaded from: {latest}")
        return class_names

    # 🔥 Fallback: JSON
    json_files = [f for f in files if "class_labels" in f and f.endswith(".json")]
    if json_files:
        latest = json_files[-1]
        path = os.path.join(LABELS_DIR, latest)

        with open(path, "r") as f:
            class_dict = json.load(f)

        class_names = [None] * len(class_dict)
        for k, v in class_dict.items():
            class_names[v] = k

        print(f"⚠️ Loaded from JSON fallback: {latest}")
        return class_names

    raise Exception("❌ No class labels found!")

# ------------------------------------------------------------
# PREPROCESS IMAGE
# ------------------------------------------------------------

def preprocess_image(img_path):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"❌ Image not found: {img_path}")

    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)

    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# ------------------------------------------------------------
# PREDICTION FUNCTION
# ------------------------------------------------------------

def predict_image(img_path, model, class_names):

    IMG_SIZE = (224, 224)

    # Load image
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # Prediction
    preds = model.predict(img_array)

    pred_class = np.argmax(preds[0])
    confidence = float(np.max(preds))

    top_indices = np.argsort(preds[0])[-2:][::-1]

    top_2 = []
    for i in top_indices:
        top_2.append({
            "class": class_names[i],
            "probability": float(preds[0][i])
        })
    return {
        "class_name": class_names[pred_class],
        "confidence": confidence,
        "top_2": top_2
    }


# ------------------------------------------------------------
# MAIN (CLI USAGE)
# ------------------------------------------------------------

if __name__ == "__main__":

    input_path = "dataset/split/test/covid"  # file OR folder

    image_paths = []

    if os.path.isfile(input_path):
        image_paths.append(input_path)
    else:
        for root, _, files in os.walk(input_path):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(root, file))

    image_paths = sorted(image_paths)

    try:
        print("\n🚀 Starting Prediction...\n")

        # 🔥 Load model & labels
        model = load_latest_model()
        class_names = load_class_labels()

        # 🔥 Run prediction
        for img_path in image_paths:
            print(f"\n📸 Processing: {img_path}")
            print("="*50)

            result = predict_image(model, class_names, img_path)

            # 🔥 Print results
            print("\n🧠 Prediction Result:")
            print(f"Class       : {result['class_name']}")
            print(f"Confidence  : {result['confidence']} ({result['confidence']*100:.2f}%)")
            print(f"Class Index : {result['class_index']}")

            print("\n📊 All Probabilities:")
            for i, prob in enumerate(result["all_probabilities"]):
                print(f"{class_names[i]} : {prob:.4f}")
            
            print("\n🔝 Top-2 Predictions:")
            for item in result["top_2"]:
                print(f"{item['class']} → {item['probability']:.4f}")

            # ------------------------------------------------------------
            # 🔥 SAVE PREDICTION (PRO FEATURE)
            # ------------------------------------------------------------

            run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

            output_dir = os.path.join("outputs", "predictions")
            os.makedirs(output_dir, exist_ok=True)

            filename = os.path.basename(img_path).split('.')[0]

            file_path = os.path.join(
                output_dir,
                f"prediction_{filename}_{run_id}.json"
            )

            with open(file_path, "w") as f:
                json.dump({
                    "image_path": img_path,
                    "timestamp": run_id,
                    "model_used": "latest_from_checkpoints",
                    "result": result
                }, f, indent=4)

            print(f"\n📁 Prediction saved at: {file_path}")

    except Exception as e:
        print(f"\n❌ Error: {str(e)}")

def predict_single_image(img_path):
    model = load_latest_model()
    class_names = load_class_labels()

    result = predict_image(model, class_names, img_path)

    return result