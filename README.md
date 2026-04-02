# 🎯 Real-Time Object Detection & Tracking
### YOLOv8 + DeepSORT | Production-Grade Computer Vision Pipeline

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange?style=flat-square)](https://ultralytics.com)
[![DeepSORT](https://img.shields.io/badge/Tracker-DeepSORT-green?style=flat-square)](https://github.com/levan92/deep_sort_realtime)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-red?style=flat-square)](https://opencv.org)

A **production-grade**, real-time computer vision pipeline that combines **YOLOv8** detection with **DeepSORT** multi-object tracking. Features persistent tracking IDs, per-class colour coding, FPS overlay, confidence filtering, and a clean CLI.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🔍 **Detection** | YOLOv8n/s/m/l/x — swap via `--model` flag |
| 🔁 **Tracking** | DeepSORT with persistent IDs across frames |
| 🎨 **Visualisation** | Per-class coloured boxes, ID labels, confidence % |
| 📊 **FPS Counter** | Real-time rolling-window FPS overlay |
| 🎥 **Input Sources** | Webcam (index) or any video file |
| 💾 **Output** | Save annotated video to MP4 |
| 🔧 **CLI** | Full argparse interface — no code changes needed |
| 📸 **Screenshot** | Press `S` during live feed to capture a frame |

---

## 📁 Project Structure

```
object-detection/
├── main.py                  # CLI entry point
├── config.py                # Central configuration (tune here)
├── requirements.txt
├── README.md
├── .gitignore
│
├── core/
│   ├── detector.py          # YOLOv8 wrapper + Detection dataclass
│   ├── tracker.py           # DeepSORT wrapper + Track dataclass
│   └── visualizer.py        # Drawing engine
│
├── utils/
│   ├── fps_counter.py       # Rolling FPS calculation
│   ├── video_stream.py      # OpenCV stream abstraction
│   └── logger.py            # Structured logging
│
├── weights/                 # Place custom .pt files here
└── assets/                  # Demo videos
```

---

## 🚀 Quick Start

### 1. Clone & Navigate
```bash
git clone <repo-url> object-detection
cd object-detection
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate          # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
> **GPU Acceleration (optional):** For NVIDIA GPUs, install PyTorch with CUDA first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```

### 4. Run
```bash
# Webcam (default)
python main.py

# Video file
python main.py --source assets/street_video.mp4

# Save annotated output
python main.py --source assets/sample.mp4 --save --output results.mp4
```

---

## 🔧 CLI Reference

```
python main.py [OPTIONS]
```

| Argument | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index or path to video file |
| `--model` | `yolov8n.pt` | YOLOv8 variant: `yolov8n/s/m/l/x.pt` |
| `--conf` | `0.5` | Confidence threshold `[0.0 – 1.0]` |
| `--classes` | all | Filter by COCO class IDs (e.g. `--classes 0 2 5`) |
| `--width` | `1280` | Input frame width (px) |
| `--height` | `720` | Input frame height (px) |
| `--save` | off | Save annotated video |
| `--output` | `output.mp4` | Output file path |
| `--no-show` | off | Suppress display window (headless mode) |
| `--debug` | off | Enable verbose debug logging |

### Keyboard Shortcuts (live window)

| Key | Action |
|---|---|
| `q` | Quit the pipeline |
| `s` | Save a screenshot (`screenshot_<N>.jpg`) |

---

## 💡 Usage Examples

```bash
# High-accuracy model, strict confidence
python main.py --model yolov8m.pt --conf 0.7

# Track only persons (class 0) and cars (class 2)
python main.py --classes 0 2

# Process a video file and save result
python main.py --source assets/traffic.mp4 --save --output traffic_tracked.mp4

# Headless server processing
python main.py --source input.mp4 --no-show --save --output out.mp4

# Debug mode with verbose logs
python main.py --debug
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         main.py  (CLI)                          │
└───────────────────────┬─────────────────────────────────────────┘
                        │
         ┌──────────────▼────────────────┐
         │      VideoStream (frame)      │  utils/video_stream.py
         └──────────────┬────────────────┘
                        │ BGR frame
         ┌──────────────▼────────────────┐
         │         Detector              │  core/detector.py
         │    (YOLOv8 + filtering)       │
         └──────────────┬────────────────┘
                        │ List[Detection]
         ┌──────────────▼────────────────┐
         │          Tracker              │  core/tracker.py
         │      (DeepSORT + IDs)         │
         └──────────────┬────────────────┘
                        │ List[Track]
         ┌──────────────▼────────────────┐
         │         Visualizer            │  core/visualizer.py
         │   (boxes + labels + FPS)      │
         └──────────────┬────────────────┘
                        │ annotated frame
              ┌─────────┴──────────┐
              │ Display   │  Save  │
              └──────────-┴────────┘
```

---

## 📦 Common COCO Class IDs

| ID | Class | ID | Class |
|---|---|---|---|
| 0 | person | 7 | truck |
| 1 | bicycle | 8 | boat |
| 2 | car | 14 | bird |
| 3 | motorcycle | 15 | cat |
| 5 | bus | 16 | dog |

Full list: [COCO dataset](https://cocodataset.org/#explore)

---

## ⚙️ Configuration

All system parameters live in `config.py` — no code changes required for common tuning:

```python
# Detection
DEFAULT_CONFIDENCE = 0.50     # Lower = more detections (more noise)
DEFAULT_IOU_THRESHOLD = 0.45  # NMS aggressiveness

# Tracking
TRACKER_MAX_AGE = 30          # Frames to hold a lost track
TRACKER_N_INIT = 3            # Frames before confirming a new track

# Display
BOX_THICKNESS = 2
FONT_SCALE = 0.6
```

---

## 🛠️ Tech Stack

- **[YOLOv8 (Ultralytics)](https://github.com/ultralytics/ultralytics)** — State-of-art object detection
- **[DeepSORT](https://github.com/levan92/deep_sort_realtime)** — Multi-object tracking with appearance descriptors
- **[OpenCV](https://opencv.org)** — Video I/O and rendering
- **[NumPy](https://numpy.org)** — Numerical operations

---

## 📄 License

MIT License — free to use for academic and commercial projects.
