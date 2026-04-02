"""
Central configuration for YOLOv8 + DeepSORT Object Detection & Tracking System.
Modify values here to tune detection quality, tracking behaviour, and display style.
"""

# ---------------------------------------------------------------------------
# Model Settings
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "yolov8n.pt"          # yolov8n / s / m / l / x
DEFAULT_CONFIDENCE = 0.50             # Minimum detection confidence [0, 1]
DEFAULT_IOU_THRESHOLD = 0.45         # Non-Max Suppression IoU threshold
INPUT_WIDTH = 1280                    # Inference resolution width (px)
INPUT_HEIGHT = 720                    # Inference resolution height (px)

# ---------------------------------------------------------------------------
# DeepSORT Tracker Settings
# ---------------------------------------------------------------------------
TRACKER_MAX_AGE = 30          # Frames to keep a lost track alive
TRACKER_N_INIT = 3            # Frames needed to confirm a new track
TRACKER_MAX_COSINE_DISTANCE = 0.4   # Appearance descriptor similarity budget
TRACKER_NN_BUDGET = 100       # Max stored appearance descriptors per track

# ---------------------------------------------------------------------------
# Video Input Settings
# ---------------------------------------------------------------------------
DEFAULT_SOURCE = 0            # 0 = webcam; or path to video file
OUTPUT_FILE = "output.mp4"
OUTPUT_FPS = 30
FPS_WINDOW_SIZE = 30          # Rolling FPS window (frames)

# ---------------------------------------------------------------------------
# Visualizer / Display Settings
# ---------------------------------------------------------------------------
BOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_THICKNESS = 1
LABEL_PADDING = 4             # Pixels of padding around label text
FPS_POSITION = (10, 30)       # Top-left corner position for FPS overlay

# 20 visually distinct BGR colours for up to 20 classes
CLASS_COLORS = [
    (0, 114, 189),   (217, 83, 25),   (237, 177, 32),  (126, 47, 142),
    (119, 172, 48),  (77, 190, 238),  (162, 20, 47),   (76, 76, 76),
    (153, 153, 153), (255, 128, 0),   (0, 128, 128),   (128, 0, 128),
    (0, 200, 100),   (200, 0, 100),   (100, 0, 200),   (0, 100, 200),
    (200, 100, 0),   (50, 205, 50),   (255, 20, 147),  (30, 144, 255),
]

# Display window title
WINDOW_TITLE = "YOLOv8 + DeepSORT | Object Detection & Tracking"
