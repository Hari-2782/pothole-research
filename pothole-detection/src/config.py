import os
from pathlib import Path

# --- CONFIGURATION ---
# File paths (Updated for local machine)
DATASET_ZIP_PATH = r"D:\download\research\pothole_dataset_v8.zip"
DATASET_EXTRACT_PATH = r"D:\download\research\pothole_dataset_v8"
DATASET_YAML_PATH = os.path.join(
    DATASET_EXTRACT_PATH, "pothole.yaml")  # Correct path!

# Model configuration
MODEL_CHOICES = ["yolov8s.pt", "yolo11n.pt"]

# Ensure a default MODEL_TYPE exists (won't override if already set earlier)
try:
    MODEL_TYPE
except NameError:
    MODEL_TYPE = "yolov8s.pt"

EPOCHS = 50
PATIENCE = 40
IMG_SIZE = 640
BATCH_SIZE = 16

# Video testing (Update this path to your test video)
TEST_VIDEO_PATH = r"D:\download\research\Untitled video - Made with Clipchamp (1).mp4"
CONFIDENCE_THRESHOLD = 0.45

# Recurrent validation parameters
N_FRAMES_BUFFER = 10
K_PERSISTENCE_THRESHOLD = 6

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Create directories if they don't exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


class Config:
    DATASET_ZIP_PATH = DATASET_ZIP_PATH
    DATASET_EXTRACT_PATH = DATASET_EXTRACT_PATH
    YAML_FILE_NAME = DATASET_YAML_PATH

    MODEL_TYPE = MODEL_TYPE
    EPOCHS = EPOCHS
    PATIENCE = PATIENCE
    IMG_SIZE = IMG_SIZE
    BATCH_SIZE = BATCH_SIZE

    TEST_VIDEO_PATH = TEST_VIDEO_PATH
    CONFIDENCE_THRESHOLD = CONFIDENCE_THRESHOLD

    N_FRAMES_BUFFER = N_FRAMES_BUFFER
    K_PERSISTENCE_THRESHOLD = K_PERSISTENCE_THRESHOLD

    @staticmethod
    def get_full_yaml_path():
        return os.path.join(Config.DATASET_EXTRACT_PATH, Config.YAML_FILE_NAME)
