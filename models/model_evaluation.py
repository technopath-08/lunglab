# ------------------------------------------------------------
# COVID X-ray Model Evaluation
# ------------------------------------------------------------

# ------------------------------------------------------------
# Import Required Libraries
# ------------------------------------------------------------

import os
import json
import numpy as np
import seaborn as sns
import tensorflow as tf
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *
from datetime import datetime
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve, auc as sklearn_auc
from sklearn.preprocessing import label_binarize
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score


RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
REPORT_DIR = os.path.join(RESULTS_DIR, "reports")
MATRIX_DIR = os.path.join(RESULTS_DIR, "matrices")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MATRIX_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)


# ------------------------------------------------------------
# Dataset Paths
# ------------------------------------------------------------

test_dir = TEST_DIR

# ------------------------------------------------------------
# Load BEST Model
# ------------------------------------------------------------

CHECKPOINT_DIR = os.path.join("outputs", "training", "checkpoints")

model_files = [
    os.path.join(CHECKPOINT_DIR, f)
    for f in os.listdir(CHECKPOINT_DIR)
    if f.endswith(".h5")
]

if not model_files:
    raise Exception("❌ No model found in checkpoints!")

latest_model = max(model_files, key=os.path.getctime)

model = load_model(latest_model)

print("✅ Best model loaded successfully!")
print(f"📦 Loaded Model: {latest_model}\n")


# ------------------------------------------------------------
# Create Test Data Generator
# ------------------------------------------------------------

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print("\nClass Indices:")
print(test_generator.class_indices)

# ------------------------------------------------------------
# Save Class Labels
# ------------------------------------------------------------
json_path = os.path.join(METRICS_DIR, f"class_labels_{RUN_ID}.json")

with open(json_path, "w") as f:
    json.dump(test_generator.class_indices, f)

print(f"📁 JSON labels saved at: {json_path}")
# ------------------------------------------------------------
# Evaluate Model
# ------------------------------------------------------------
steps = int(np.ceil(test_generator.samples / BATCH_SIZE))

results = model.evaluate(test_generator, steps=steps)

loss = results[0]
accuracy = results[1]
top2_eval = results[2]
predictions = model.predict(test_generator, steps=steps)

print(f"\nTest Accuracy: {accuracy:.4f}")
print(f"Test Loss: {loss:.4f}\n")
print(f"Top-2 Accuracy (from evaluate): {top2_eval:.4f}")



# ------------------------------------------------------------
# Predictions
# ------------------------------------------------------------

print("\n🔍 Generating predictions...\n")

y_pred = np.argmax(predictions, axis=1)
y_true = test_generator.classes
num_classes = len(np.unique(y_true))
y_prob = predictions

auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='weighted')
y_true_onehot = tf.keras.utils.to_categorical(y_true, num_classes=num_classes)
top2_acc = tf.keras.metrics.TopKCategoricalAccuracy(k=2)
top2_acc.update_state(y_true_onehot, predictions)
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')
f1_macro = f1_score(y_true, y_pred, average='macro')
f1_micro = f1_score(y_true, y_pred, average='micro')

metrics_path = os.path.join(METRICS_DIR, f"metrics_{RUN_ID}.txt")

with open(metrics_path, "w") as f:
    f.write(f"Test Accuracy: {accuracy:.4f}\n")
    f.write(f"Test Loss: {loss:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n")
    f.write(f"F1 Score (Macro): {f1_macro:.4f}\n")
    f.write(f"F1 Score (Micro): {f1_micro:.4f}\n")
    f.write(f"AUC Score: {auc:.4f}\n")
    f.write(f"Top-2 Accuracy: {top2_acc.result().numpy():.4f}\n")

print(f"📁 Metrics saved at: {metrics_path}")

print(f"Precision       : {precision:.4f}")
print(f"Recall          : {recall:.4f}")
print(f"F1 Score        : {f1:.4f}")
print(f"F1 Score (Macro): {f1_macro:.4f}")
print(f"F1 Score (Micro): {f1_micro:.4f}")
print(f"AUC Score       : {auc:.4f}")
print(f"Top-2 Accuracy  : {top2_acc.result().numpy():.4f}")

np.save(os.path.join(METRICS_DIR, f"y_pred_{RUN_ID}.npy"), y_pred)
np.save(os.path.join(METRICS_DIR, f"y_true_{RUN_ID}.npy"), y_true)

print("📁 Predictions saved (.npy files)")


# ------------------------------------------------------------
# Classification Report
# ------------------------------------------------------------

# 🔥 Fix class name ordering
class_indices = test_generator.class_indices
class_names = [None] * len(class_indices)

for k, v in class_indices.items():
    class_names[v] = k

np.save(os.path.join(METRICS_DIR, f"class_names_{RUN_ID}.npy"), class_names)
print("📁 Class names saved (.npy file)")

# Generate classification report
report = classification_report(
    y_true,
    y_pred,
    target_names=class_names
)

print("\n📊 Classification Report:\n")
print(report)

# Save report
report_path = os.path.join(REPORT_DIR, f"classification_report_{RUN_ID}.txt")

with open(report_path, "w") as f:
    f.write(report)

print(f"📁 Report saved at: {report_path}")


# ------------------------------------------------------------
# ROC Curve (Multi-class)
# ------------------------------------------------------------

# Binarize labels for multi-class ROC

y_true_bin = label_binarize(y_true, classes=range(num_classes))

fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(num_classes):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], predictions[:, i])
    roc_auc[i] = sklearn_auc(fpr[i], tpr[i])

# Plot ROC curves
plt.figure()

for i in range(num_classes):
    plt.plot(fpr[i], tpr[i], label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--')  # diagonal line
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()

roc_path = os.path.join(MATRIX_DIR, f"roc_curve_{RUN_ID}.png")
plt.savefig(roc_path)
plt.close()

print(f"📁 ROC curve saved at: {roc_path}")


# ------------------------------------------------------------
# Confusion Matrix
# ------------------------------------------------------------


cm_raw = confusion_matrix(y_true, y_pred)
np.save(os.path.join(METRICS_DIR, f"cm_raw_{RUN_ID}.npy"), cm_raw)
cm = cm_raw.astype('float') / (cm_raw.sum(axis=1)[:, np.newaxis] + 1e-8)
np.save(os.path.join(METRICS_DIR, f"cm_{RUN_ID}.npy"), cm)
print("📁 Confusion matrix raw values saved")

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='.2f',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

cm_path = os.path.join(MATRIX_DIR, f"confusion_matrix_{RUN_ID}.png")
plt.savefig(cm_path)
plt.close()

print(f"📁 Confusion matrix saved at: {cm_path}")

# ------------------------------------------------------------
# Class-wise Accuracy
# ------------------------------------------------------------

print("\n📊 Class-wise Accuracy:\n")

for i, class_name in enumerate(class_names):
    correct = cm_raw[i][i]
    total = cm_raw[i].sum()
    acc = correct / (total + 1e-8)
    print(f"{class_name}: {acc:.4f}")


# ------------------------------------------------------------
# Misclassification Analysis
# ------------------------------------------------------------

misclassified = np.where(y_pred != y_true)[0]

print(f"\n❌ Total Misclassified Samples: {len(misclassified)}")

print("\n🔍 Sample Misclassifications:")
for i in misclassified[:10]:
    print(f"Actual: {class_names[y_true[i]]} → Predicted: {class_names[y_pred[i]]}")


# ------------------------------------------------------------
# Prediction Confidence
# ------------------------------------------------------------

confidence = np.max(predictions, axis=1)

print(f"\n📊 Average Confidence: {np.mean(confidence):.4f}")
print(f"📊 Min Confidence: {np.min(confidence):.4f}")
print(f"📊 Max Confidence: {np.max(confidence):.4f}")

# ------------------------------------------------------------
# DONE
# ------------------------------------------------------------

print("\n✅ Evaluation Completed Successfully!")