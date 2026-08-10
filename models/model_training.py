# ------------------------------------------------------------
# COVID X-ray Classification Model Training
# ------------------------------------------------------------

# ------------------------------------------------------------
# Import Required Libraries
# ------------------------------------------------------------
import os
import json
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import tensorflow as tf
print("GPUs:", tf.config.list_physical_devices('GPU'))
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *
from datetime import datetime
from collections import Counter
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
# from tensorflow.keras import mixed_precision
# mixed_precision.set_global_policy('mixed_float16')
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
from tensorflow.keras.callbacks import TensorBoard
tensorboard = TensorBoard(log_dir=f"logs/{RUN_ID}")
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import BatchNormalization
from sklearn.utils.class_weight import compute_class_weight
# from tensorflow.keras.callbacks import LearningRateScheduler
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint



tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

train_dir = TRAIN_DIR
val_dir = VAL_DIR


# ------------------------------------------------------------
# Dataset Paths And Directories
# ------------------------------------------------------------

OUTPUT_DIR = OUTPUT_DIR
TRAINING_DIR = os.path.join(OUTPUT_DIR, "training")
GRAPH_DIR = os.path.join(OUTPUT_DIR, "graphs")

MODEL_DIR = os.path.join(TRAINING_DIR, "models")
CHECKPOINT_DIR = os.path.join(TRAINING_DIR, "checkpoints")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)


# ------------------------------------------------------------
# Data Generators
# ------------------------------------------------------------

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    zoom_range=0.15,
    shear_range=0.1,
    horizontal_flip=True,
    width_shift_range=0.05,
    height_shift_range=0.05,
    brightness_range=[0.9,1.1]
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

print("Class Indices:", train_generator.class_indices)
print("Class Distribution:", Counter(train_generator.classes))

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)



# ------------------------------------------------------------
# Load Pretrained DenseNet121 Model
# ------------------------------------------------------------

base_model = DenseNet121(
    weights='imagenet',
    include_top=False,
    input_shape=(*IMG_SIZE, 3)
)

# Freeze layers
for layer in base_model.layers:
    layer.trainable = False

# Unfreeze last 200 layers
for layer in base_model.layers[-200:]:
    layer.trainable = True


# ------------------------------------------------------------
# Custom Classification Layers
# ------------------------------------------------------------

x = base_model.output
x = GlobalAveragePooling2D()(x)

x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)

x = Dense(128, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)

num_classes = train_generator.num_classes
predictions = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)


# ------------------------------------------------------------
# Compile Model
# ------------------------------------------------------------

model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.02),
    metrics=[
        'accuracy',
        tf.keras.metrics.TopKCategoricalAccuracy(k=2)
    ]
)

model.summary()


# ------------------------------------------------------------
# Callbacks 
# ------------------------------------------------------------



# Save best model automatically
checkpoint = ModelCheckpoint(
    os.path.join(CHECKPOINT_DIR, f"best_model_{RUN_ID}.h5"),
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1,
    save_weights_only=False
)

# Reduce learning rate if stuck
lr_scheduler = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.3,
    patience=2,
    min_lr=1e-6
)

# Stop early if no improvement
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)


# ------------------------------------------------------------
# Class Weights 
# ------------------------------------------------------------


# Get class indices from generator
classes = train_generator.classes

# Compute class weights automatically
weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(classes),
    y=classes
)

# Convert to dictionary format
class_weight = dict(enumerate(weights * 1.3))

# Boost lung_opacity specifically
class_weight[1] *= 1.2

print("✅ Computed Class Weights:", class_weight)


# ------------------------------------------------------------
# Train Model
# ------------------------------------------------------------

print("\n🚀 Starting Model Training...\n")

steps_per_epoch = train_generator.samples // BATCH_SIZE
validation_steps = val_generator.samples // BATCH_SIZE

os.makedirs("logs", exist_ok=True)
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps,
    class_weight=class_weight,
    callbacks=[lr_scheduler, early_stop, checkpoint, tensorboard]
)

history_path = os.path.join(GRAPH_DIR, f"history_{RUN_ID}.json")

with open(history_path, "w") as f:
    history_dict = {}

    for key, values in history.history.items():
        history_dict[key] = [float(v) for v in values]

    with open("graphs/history.json", "w") as f:
        json.dump(history_dict, f, indent=4)

print(f"📁 Training history saved at: {history_path}")

config_path = os.path.join(GRAPH_DIR, f"config_{RUN_ID}.txt")

with open(config_path, "w") as f:
    f.write(str({
        "IMG_SIZE": IMG_SIZE,
        "BATCH_SIZE": BATCH_SIZE,
        "EPOCHS": EPOCHS,
        "LR": LEARNING_RATE
    }))

print(f"📁 Config saved at: {config_path}")

# ------------------------------------------------------------
# Save Final Model
# ------------------------------------------------------------


final_model_path = os.path.join(MODEL_DIR, f"final_model_{RUN_ID}.h5")

try:
    model.save(final_model_path, save_format='h5')
    print(f"✅ Final model saved at: {final_model_path}")
except Exception as e:
    print("❌ Full model save failed:", e)

    weights_path = final_model_path.replace(".h5", "_weights.h5")
    model.save_weights(weights_path)

    print(f"⚠️ Saved weights instead at: {weights_path}")

print("\n✅ Training Completed!")
print(f"📁 Best Model saved in: {CHECKPOINT_DIR}")


# ------------------------------------------------------------
# Training Graphs
# ------------------------------------------------------------

# Print current working directory
print("Current Working Directory:", os.getcwd())

# Create graph folder if not exists
os.makedirs('graph', exist_ok=True)

# Accuracy Graph
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')
plt.legend()
plt.grid(True)

print("Saving accuracy graph...")
plt.savefig('graph/accuracy_graph.png')
print("Accuracy graph saved successfully")

plt.show()

# Loss Graph
plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.grid(True)

print("Saving loss graph...")
plt.savefig('graph/loss_graph.png')
print("Loss graph saved successfully")

plt.show()