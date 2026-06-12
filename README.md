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

```bash
python main.py --video path/to/video.mp4
```

### Optional arguments

| Flag | Description | Default |
|------|-------------|---------|
| `--video` | Path to input video file | *(required)* |
| `--output` | Output directory | `output/session_001/` |
| `--frame-skip` | Process every N-th frame | `1` (every frame) |
| `--mode` | `fast` live analysis or `export` dataset mode | `fast` |
| `--skip_depth` | Skip the depth-estimation stage | off |
| `--frame-skip` | Keep for compatibility; module stages still use live preview throttling | `1` |

### Example

```bash
python main.py --video data/sample.mp4 --output output/test_run/ --frame-skip 3
```

---

## Project Structure

```
open_hand_intelligence/
├── main.py                          # Pipeline orchestrator
├── config.py                        # Central configuration
├── requirements.txt                 # Pinned dependencies
├── README.md                        # This file
├── modules/
│   ├── __init__.py
│   ├── rgb_extractor.py             # Video frame extraction
│   ├── hand_tracker.py              # MediaPipe hand landmarks
│   ├── object_detector.py           # YOLOv11-nano detection
│   ├── interaction_analyzer.py      # Hand-object IoU analysis
│   ├── depth_estimator.py           # Depth-Anything-V2 monocular depth
│   ├── trajectory_generator.py      # Hand trajectory interpolation
│   ├── motion_analyzer.py           # Velocity & grasp analysis
│   ├── task_recognizer.py           # Action labelling
│   ├── visualizer.py                # Annotation rendering & Rerun
│   └── dataset_exporter.py          # HDF5 + CSV export
└── output/                          # Generated datasets
```

---

## Output

After a successful run, the output directory will contain:

| File | Contents |
|------|----------|
| `combined_dataset.csv` | Per-frame summary (hands, objects, actions) |
| `dataset.h5` | Dense tensors (RGB frames, depth maps, landmarks) |
| `task_summary.json` / `task_summary.txt` | Human-readable task summary |

Web UI notes:
- The `Live Webcam` button opens a local camera preview.
- `Start Analysis` on webcam mode captures a short clip, uploads it, and then runs the full pipeline.

---

## License

Open-source — see LICENSE for details.
