# Open Hand Intelligence Software

> Converts egocentric (first-person) videos into robot-understandable datasets.
> Designed to run entirely on a **CPU-only laptop**.

---

## Prerequisites

- Python 3.10 or 3.11
- A working `pip` installation

---

## Installation

### 1. Create a virtual environment

```bash
python -m venv venv
```

### 2. Activate the virtual environment

**Windows:**
```bash
.\venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 3. Install CPU-only PyTorch first

```bash
pip install torch==2.3.1+cpu torchvision==0.18.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

The easiest and most powerful way to use the software is through the beautiful interactive Web Dashboard.

```bash
python app.py
```
Then open your browser to **http://127.0.0.1:5000**. From the dashboard, you can upload videos, watch the AI process them in real-time, and scrub through the final synchronized playback of Original, Depth, and AI videos with dynamic graphs.

### Command Line (CLI) Usage

If you prefer to run the pipeline strictly in the terminal without the UI:

```bash
python main.py --video path/to/video.mp4 --output output/my_video/
```

---

## Project Structure

```
open-egocentric-hand-analytics/
├── app.py                           # Web Server & Dashboard UI
├── main.py                          # Pipeline CLI orchestrator
├── config.py                        # Central configuration
├── requirements.txt                 # Pinned dependencies
├── static/ & templates/             # Dashboard HTML, CSS, JS
├── modules/
│   ├── rgb_extractor.py             # Video frame extraction
│   ├── hand_tracker.py              # MediaPipe hand landmarks
│   ├── object_detector.py           # YOLOv11 object detection
│   ├── interaction_analyzer.py      # Hand-object interaction logic
│   ├── depth_estimator.py           # Depth-Anything-V2 depth mapping
│   ├── trajectory_generator.py      # Motion trajectories & Pseudo-IMU
│   ├── task_recognizer.py           # Semantic action recognition
│   └── visualizer.py                # Final annotation video rendering
└── output/                          # Generated outputs & JSON metrics
```

---

## Output Folder Structure

After a video finishes processing, a new subfolder is created in `output/` containing all the raw metrics and generated videos.

| File | Contents |
|------|----------|
| `visualization.mp4` | The final rendered video with bounding boxes, trajectories, and labels |
| `depth.mp4` | The rendered monocular depth map video |
| `rgb.mp4` | The cleanly extracted raw original video used for syncing |
| `hand_keypoints_2d.json` | 2D pixel coordinates of all hand landmarks per frame |
| `hand_keypoints_3d.json` | 3D world coordinates of all hand landmarks per frame |
| `object_detections.json` | Bounding boxes and confidence scores for all detected objects |
| `interactions.json` | Hand-object contact states and interaction labels |
| `motion_statistics.json` | Pseudo-IMU acceleration, velocity, and motion energy charts |
| `task_recognition.json` | High-level semantic task labels over time |

---

## License

Open-source — see LICENSE for details.
