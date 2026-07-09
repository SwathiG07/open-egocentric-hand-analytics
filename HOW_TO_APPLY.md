# Fix Guide: Object Detection Misclassification (v2)

## Full misclassification map

| What YOLO says | What it actually is | Why |
|---|---|---|
| `carrot` | tomato or bangle | Round/orange, COCO has no tomato |
| `orange` | tomato | Small round red shape |
| `donut`  | bangle | Circular shape near wrist |
| `knife`  | bangle | Thin compact shape |
| `hot dog`| chopping board | Flat rectangle, COCO has no cutting board |
| `sandwich`| chopping board | Same — flat rectangle near hands |

**Root cause:** COCO's 80 classes don't include tomato, chopping board, or bangle.
YOLO is not broken — it's just guessing the nearest known shape from its training data.

---

## Fix 1 — Patch object_detector.py (apply immediately)

```bash
cp object_detector_fix.py modules/object_detector.py
```

**What it does:**
- Removes all food classes (carrot, hot dog, donut, orange, sandwich, banana…) from
  the allowlist — they almost never appear as real food in egocentric hand video
- Raises confidence floor for knife/fork/scissors to 0.60 (highest FP rate near hands)
- Adds aspect-ratio filter: rejects "knife" if shape is too compact (bangles aren't elongated)
- Adds position filter: skips "donut" in upper 60 % of frame (wrist area, not table)
- **Auto-loads `models/kitchen_detector.pt`** when it exists (fine-tuned model, see Fix 3)

After applying Fix 1, wrong labels stop appearing — but tomatoes and chopping boards
go undetected too. Fix 3 (fine-tuning) brings them back with correct labels.

---

## Fix 2 — Annotation Review Web UI

Drop-in browser-based bounding-box editor for your existing Flask app.

### Installation

```bash
# Copy files into your project
cp annotation_reviewer_blueprint.py   your-project/
cp annotation_review.html             your-project/templates/

# Add 2 lines in app.py (near the top, with your other imports):
from annotation_reviewer_blueprint import annotation_bp
app.register_blueprint(annotation_bp)
```

Restart Flask → open **http://127.0.0.1:5000/annotate**

### What you can do in the UI

| Action | How |
|---|---|
| Correct a wrong label | Select box → press `R` or double-click → type correct class |
| Quick relabel with key | Select box → press `1`-`9` to switch to that class |
| Delete a wrong box | Select box → press `Del` |
| Draw a missing box | Press `D`, drag on canvas, then press `1`-`9` for class |
| Move a box | Drag it |
| Resize a box | Drag any corner handle |
| Save corrections | Press `S` |
| Export for training | Click "Export YOLO labels" button |

**Class colours in the UI** (top 3 are your new custom classes):

| Colour | Class | Was being misdetected as |
|---|---|---|
| 🔴 Red | `tomato` | carrot / orange |
| 🟢 Green | `chopping_board` | hot dog / sandwich |
| 🩷 Pink | `bangle` | donut / knife / carrot |

---

## Fix 3 — Fine-tune YOLO on your videos (permanent fix)

This trains a custom model that actually knows what tomatoes, chopping boards,
and bangles look like in *your* videos.

```bash
# Step 1: Extract frames + auto-generate seed labels
python finetune_custom_detector.py --step extract --video cooking.mp4

# Add more videos if you have them:
python finetune_custom_detector.py --step extract --video video2.mp4

# Step 2: Review seed labels in browser (recommended) or OpenCV:
#   Browser: http://127.0.0.1:5000/annotate
#   OpenCV:  python finetune_custom_detector.py --step review

# Step 3: Train (~30-60 min on CPU, ~5-10 min on GPU)
python finetune_custom_detector.py --step train

# Step 4: Test on a video
python finetune_custom_detector.py --step test --video cooking.mp4
```

The trained model is saved to `models/kitchen_detector.pt`.
The patched `object_detector.py` detects it automatically — no config change needed.

### Custom classes the fine-tuned model learns

| Class | Index | Pseudo-label seed (what YOLO guesses wrong) |
|---|---|---|
| `tomato` | 0 | carrot, orange, apple detections that are small + round + in lower frame |
| `chopping_board` | 1 | hot dog, sandwich, dining table detections that are large + flat |
| `bangle` | 2 | donut, knife detections that are compact + in upper frame (wrist area) |
| `bottle` | 3 | ← from COCO directly |
| `cup` | 4 | ← from COCO directly |
| `bowl` | 5 | ← from COCO directly |
| `knife` | 6 | ← from COCO directly |
| `fork` | 7 | ← from COCO directly |
| `spoon` | 8 | ← from COCO directly |
| `scissors` | 9 | ← from COCO directly |
| `cell phone` | 10 | ← from COCO directly |
| `laptop` | 11 | ← from COCO directly |
| `book` | 12 | ← from COCO directly |

### How many images do you need?

| Class | Minimum | Recommended | Notes |
|---|---|---|---|
| tomato | 50 | 150+ | Multiple colours/sizes help |
| chopping_board | 30 | 100+ | With and without objects on it |
| bangle | 40 | 120+ | Different angles / skin tones |

One 5-minute cooking video at 1-frame-every-8-frames gives ~1,100 images — enough to start.

---

## Fix 4 — Interaction analyzer (1-line fix)

Prevents bangles from being labelled "hand holding bangle" (they're worn, not held).

In `modules/interaction_analyzer.py`, line ~16:
```python
# Change:
EGOCENTRIC_IGNORE_CLASSES = {"person"}

# To:
EGOCENTRIC_IGNORE_CLASSES = {"person", "bangle", "watch", "bracelet"}
```

---

## Recommended workflow

```
1. cp object_detector_fix.py modules/object_detector.py   ← immediate improvement
2. Fix interaction_analyzer.py (1-line change above)
3. Process a video → open /annotate in browser
4. Correct labels: relabel tomatoes, chopping boards, bangles
5. Click "Export YOLO labels"
6. python finetune_custom_detector.py --step train
7. kitchen_detector.pt auto-loaded on next pipeline run ✓
```
