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

To run the pipeline generating only the skeleton (without bounding boxes):
```bash
python main.py --video path/to/video.mp4 --skeleton-only
```

---

## Cloud Deployment (Render)

This repository is pre-configured for one-click deployment on **Render.com**. 
Note: Due to massive dependencies (PyTorch/YOLO) and background processing tasks, this project **cannot** be deployed to Serverless platforms like Vercel or Heroku Free Tier.

1. Create an account on [Render.com](https://render.com/).
2. Click **New +** and select **Blueprint**.
3. Connect your GitHub repository. Render will automatically read the `render.yaml` and `Dockerfile` to configure the environment.
4. Ensure you select a **Starter** or **Standard** tier (512MB RAM minimum, 2GB recommended for PyTorch).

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
│   ├── visualizer.py                # Final annotation video rendering
│   └── visualizer_skeleton.py       # Skeleton-only alternative renderer
└── output/                          # Generated outputs & JSON metrics
```

---

## Output Folder Structure

After a video finishes processing, a new subfolder is created in `output/` containing all the raw metrics and generated videos.

| File | Contents |
|------|----------|
| `visualization.mp4` | The final rendered video with bounding boxes, trajectories, and labels |
| `visualization_skeleton.mp4` | Alternative output video containing ONLY the 21-point hand skeletons |
| `depth.mp4` | The rendered monocular depth map video (if enabled) |
| `rgb.mp4` | The cleanly extracted raw original video used for syncing |
| `rgb_frames/` | Directory containing all individual extracted raw frames |
| `hand_keypoints_2d.json` | 2D pixel coordinates of all hand landmarks per frame |
| `hand_keypoints_3d.json` | 3D world coordinates of all hand landmarks per frame |
| `object_annotations.json` | Bounding boxes and confidence scores for all detected objects |
| `hand_object_interactions.json` | Hand-object contact states and interaction labels |
| `trajectories.json` | Frame-by-frame 2D spatial trajectories for hands and objects |
| `motion_statistics.json` | Velocity, displacement, and directional statistics |
| `pseudo_imu.json` | Pseudo-IMU acceleration, jerk, and motion energy measurements |
| `actions.json` | Semantic action predictions per frame |
| `task_summary.json` | JSON format of high-level semantic task labels over time |
| `task_summary.txt` | Plain text format of high-level semantic task labels over time |
| `combined_dataset.csv` | Massive flattened CSV containing all frame data combined |
| `dataset.h5` | HDF5 binary tensor archive for deep learning dataset loading |
| `manifest.json` | Core system processing metadata and file mapping |
| `metadata.json` | Execution metrics and pipeline configuration summary |
| `summary_report.txt` | Human-readable text report of the processing pipeline |

---

## License

Open-source — see LICENSE for details.
