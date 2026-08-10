# ------------------------------------------------------------
# Global Configuration File
# ------------------------------------------------------------

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 25

LEARNING_RATE = 1e-4

MODEL_NAME = "DenseNet121"

# Paths
TRAIN_DIR = "dataset/split/train"
VAL_DIR = "dataset/split/val"
TEST_DIR = "dataset/split/test"

OUTPUT_DIR = "outputs"

# Reproducibility
SEED = 42