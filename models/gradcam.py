import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


# -------------------------------
# Load Model
# -------------------------------


def generate_gradcam(img_path, model, class_names):

    IMG_SIZE = (224, 224)

    # Load image
    img_pil = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img_pil)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    # Prediction
    preds = model.predict(img_array)
    pred_class = np.argmax(preds[0])

    # Find last conv layer
    last_conv_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer.name
            break

    # Grad model
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer).output, model.output]
    )

    # Gradient calculation
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, pred_class]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0)
    heatmap = heatmap / (np.max(heatmap) + 1e-8)

    # Overlay
    img = cv2.imread(img_path)
    img = cv2.resize(img, IMG_SIZE)

    if hasattr(heatmap, "numpy"):
        heatmap = heatmap.numpy()

    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed_img = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    return superimposed_img


if __name__ == "__main__":
    MODEL_DIR = "outputs/training/checkpoints"

    model_files = [os.path.join(MODEL_DIR, f) for f in os.listdir(MODEL_DIR) if f.endswith(".h5")]

    if not model_files:
        raise Exception("❌ No .h5 model found in checkpoints!")

    latest_model = max(model_files, key=os.path.getctime)

    model = load_model(latest_model, compile=False)

    print("✅ Loaded model:", latest_model)
    print("Total models found:", len(model_files))

    # -------------------------------
    # Find Last Conv Layer
    # -------------------------------
    last_conv_layer = None

    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer.name
            break

    if last_conv_layer is None:
        raise Exception("❌ No Conv layer found!")

    print("Using layer:", last_conv_layer)


    # -------------------------------
    # Grad-CAM Model Setup
    # -------------------------------
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer).output, model.output]
    )

    class_names = ['covid', 'lung_opacity', 'normal', 'pneumonia']

    # -------------------------------
    # Image Path
    # -------------------------------
    input_path = "dataset/split/test/covid"

    image_paths = []

    if os.path.isfile(input_path):
        image_paths.append(input_path)
    else:
        for root, _, files in os.walk(input_path):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    image_paths.append(os.path.join(root, file))

    image_paths = sorted(image_paths)
    IMG_SIZE = (224, 224)

    # -------------------------------
    # Load & Preprocess Image
    # -------------------------------
    # -------------------------------
    # Process Images (Batch)
    # -------------------------------
    for img_path in image_paths:
        print(f"\n📸 Processing: {img_path}")
        print("="*50)

        # -------------------------------
        # Load & Preprocess Image
        # -------------------------------
        img_pil = image.load_img(img_path, target_size=IMG_SIZE)
        img_array = image.img_to_array(img_pil)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        # -------------------------------
        # Get Prediction
        # -------------------------------
        preds = model.predict(img_array)
        top_indices = np.argsort(preds[0])[-2:][::-1]

        print("\n🔝 Top Predictions:")
        for i in top_indices:
            print(f"{class_names[i]} → {preds[0][i]:.4f}")

        pred_class = np.argmax(preds[0])

        print("Prediction:", class_names[pred_class])
        print("Confidence:", np.max(preds))

        # -------------------------------
        # Generate Grad-CAM
        # -------------------------------
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, pred_class]

        grads = tape.gradient(loss, conv_outputs)

        if grads is None:
            print("⚠️ Gradients are None, skipping this image")
            continue
        
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]

        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        heatmap = tf.squeeze(heatmap)

        heatmap = np.maximum(heatmap, 0)
        heatmap = heatmap / (np.max(heatmap) + 1e-8)

        # -------------------------------
        # Superimpose Heatmap
        # -------------------------------
        img = cv2.imread(img_path)
        img = cv2.resize(img, IMG_SIZE)

        if hasattr(heatmap, "numpy"):
            heatmap = heatmap.numpy()

        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        superimposed_img = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

        # -------------------------------
        # Add Prediction Label
        # -------------------------------
        label_text = f"{class_names[pred_class]} ({np.max(preds):.2f})"

        cv2.putText(
            superimposed_img,
            label_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        # -------------------------------
        # Save Results
        # -------------------------------
        filename = os.path.basename(img_path)

        output_dir = f"outputs/heatmaps/{class_names[pred_class]}"
        os.makedirs(output_dir, exist_ok=True)

        save_path = os.path.join(output_dir, f"gradcam_{filename}")
        original_save = os.path.join(output_dir, f"original_{filename}")

        cv2.imwrite(save_path, superimposed_img.astype("uint8"))
        cv2.imwrite(original_save, img)

        print(f"✅ Saved: {save_path}")
