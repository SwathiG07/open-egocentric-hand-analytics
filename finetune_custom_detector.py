"""
Fine-tune YOLOv8 for egocentric kitchen manipulation video.
============================================================
Trains a custom model to correctly detect objects that COCO misclassifies:

  COCO wrong label     |  Actual object       |  Fixed by
  ---------------------|----------------------|---------------------
  carrot / orange      |  tomato              |  Custom class 1
  hot dog / sandwich   |  chopping_board      |  Custom class 2
  donut / knife        |  bangle              |  Custom class 3

The trained model is saved as  models/kitchen_detector.pt
The patched object_detector.py auto-loads it when present.

USAGE
-----
  # 1. Extract frames + generate pseudo-labels from your video(s)
  python finetune_custom_detector.py --step extract --video cooking.mp4

  # 2. (Optional) Add more videos
  python finetune_custom_detector.py --step extract --video video2.mp4

  # 3. Review labels in the browser (use the Annotation Reviewer at /annotate)
  #    OR use the built-in OpenCV reviewer:
  python finetune_custom_detector.py --step review

  # 4. Train
  python finetune_custom_detector.py --step train

  # 5. Test on a video
  python finetune_custom_detector.py --step test --video cooking.mp4

REQUIREMENTS
    pip install ultralytics opencv-python pyyaml tqdm
"""

import argparse
import glob
import os
import random
import shutil
import sys
import yaml

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: ultralytics not installed.  Run: pip install ultralytics")
    sys.exit(1)

# ── Paths ──────────────────────────────────────────────────────────────────────
FINETUNE_DIR       = "finetune_data"
IMAGES_DIR         = os.path.join(FINETUNE_DIR, "images")
LABELS_DIR         = os.path.join(FINETUNE_DIR, "labels")
DATASET_YAML       = os.path.join(FINETUNE_DIR, "dataset.yaml")
TRAINED_MODEL_PATH = os.path.join("models", "kitchen_detector.pt")
REVIEW_SAMPLE      = 60
EXTRACT_EVERY_N    = 8    # extract 1 frame every N (lower = more training data)
VAL_RATIO          = 0.15

# ── Custom class definitions ───────────────────────────────────────────────────
#
# Index 0-2  = NEW domain classes (not in COCO)
# Index 3+   = standard COCO classes we keep
#
CUSTOM_CLASSES = [
    "tomato",          # 0 — was misdetected as carrot/orange
    "chopping_board",  # 1 — was misdetected as hot dog/sandwich
    "bangle",          # 2 — was misdetected as donut/knife/carrot
    "bottle",          # 3
    "cup",             # 4
    "bowl",            # 5
    "knife",           # 6
    "fork",            # 7
    "spoon",           # 8
    "scissors",        # 9
    "cell phone",      # 10
    "laptop",          # 11
    "book",            # 12
]
NC = len(CUSTOM_CLASSES)

# COCO IDs → our custom index (for objects COCO already detects reasonably well)
COCO_ID_TO_CUSTOM = {
    39: 3,   # bottle
    41: 4,   # cup
    45: 5,   # bowl
    43: 6,   # knife
    42: 7,   # fork
    44: 8,   # spoon
    76: 9,   # scissors
    67: 10,  # cell phone
    63: 11,  # laptop
    73: 12,  # book
}

# COCO IDs that are candidate pseudo-labels for our NEW classes
# (These are what YOLO guesses wrong — we use them as starting seeds, then
#  the reviewer corrects the label to the true class.)
CANDIDATE_COCO_IDS = {
    # tomato candidates: carrot, orange, apple (round/red shapes)
    "tomato": {51, 49, 47},
    # chopping_board candidates: hot dog, sandwich, dining table (flat rectangles)
    "chopping_board": {52, 48, 60},
    # bangle candidates: donut, knife (compact circular or thin shapes)
    "bangle": {54, 43},
}

# ── Colour palette for the review tool ────────────────────────────────────────
REVIEW_COLORS = [
    (0, 220, 80),    # 0 tomato          green
    (0, 180, 255),   # 1 chopping_board  cyan
    (255, 60, 200),  # 2 bangle          pink
    (255, 140, 0),   # 3 bottle          orange
    (255, 220, 0),   # 4 cup             yellow
    (100, 100, 255), # 5 bowl            blue
    (0, 0, 220),     # 6 knife           dark blue
    (0, 200, 200),   # 7 fork            teal
    (180, 255, 0),   # 8 spoon           lime
    (200, 0, 200),   # 9 scissors        purple
    (255, 100, 0),   # 10 cell phone     deep orange
    (128, 0, 255),   # 11 laptop         violet
    (160, 82, 45),   # 12 book           sienna
]


# ── Helper ─────────────────────────────────────────────────────────────────────

def _yolo_line(cls_idx: int, x1, y1, x2, y2, img_w: int, img_h: int) -> str:
    cx_n = ((x1 + x2) / 2) / img_w
    cy_n = ((y1 + y2) / 2) / img_h
    bw_n = (x2 - x1) / img_w
    bh_n = (y2 - y1) / img_h
    return f"{cls_idx} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}"


def _save_label_file(path: str, lines: list[str]):
    with open(path, "w") as f:
        f.write("\n".join(lines))


def _load_label_file(path: str, img_w: int, img_h: int) -> list[dict]:
    boxes = []
    if not os.path.isfile(path):
        return boxes
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls = int(parts[0])
            cx_n, cy_n, bw_n, bh_n = map(float, parts[1:])
            x1 = int((cx_n - bw_n / 2) * img_w)
            y1 = int((cy_n - bh_n / 2) * img_h)
            x2 = int((cx_n + bw_n / 2) * img_w)
            y2 = int((cy_n + bh_n / 2) * img_h)
            boxes.append({"cls": cls, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                          "cx_n": cx_n, "cy_n": cy_n, "bw_n": bw_n, "bh_n": bh_n})
    return boxes


def _boxes_to_label_file(path: str, boxes: list[dict]):
    lines = [f"{b['cls']} {b['cx_n']:.6f} {b['cy_n']:.6f} {b['bw_n']:.6f} {b['bh_n']:.6f}"
             for b in boxes]
    _save_label_file(path, lines)


# ── Step 1: Extract frames + pseudo-label ─────────────────────────────────────

def extract_and_label(video_path: str):
    """
    Extract frames from video, run YOLO, then apply heuristics to seed labels for:
      - tomato      (round shape near table level, flagged from carrot/orange/apple)
      - chopping_board (large flat rectangle, flagged from hot-dog/sandwich)
      - bangle      (compact circle near wrist, flagged from donut/knife)

    All seed labels are GUESSES — run --step review to correct them.
    """
    print(f"\n[Step 1] Extracting frames from: {video_path}")
    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs(LABELS_DIR, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  {total_frames} frames @ {fps:.1f} fps  |  {vid_w}×{vid_h}")
    print(f"  Extracting 1 frame every {EXTRACT_EVERY_N} → ~{total_frames // EXTRACT_EVERY_N} images")

    frame_count  = 0
    frame_paths  = []
    stem         = Path(video_path).stem

    pbar = tqdm(total=total_frames // EXTRACT_EVERY_N, desc="  Extracting")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % EXTRACT_EVERY_N == 0:
            name  = f"{stem}_{frame_count:06d}.jpg"
            fpath = os.path.join(IMAGES_DIR, name)
            cv2.imwrite(fpath, frame)
            frame_paths.append(fpath)
            pbar.update(1)
        frame_count += 1
    pbar.close()
    cap.release()
    print(f"  Saved {len(frame_paths)} frames → {IMAGES_DIR}")

    print(f"\n  Running YOLO pseudo-labeling …")
    model = YOLO("yolov8n.pt")   # lightweight, fast on CPU

    counts = {"standard": 0, "tomato_seed": 0, "chopping_board_seed": 0, "bangle_seed": 0}

    for fpath in tqdm(frame_paths, desc="  Pseudo-labeling"):
        img       = cv2.imread(fpath)
        h, w      = img.shape[:2]
        frame_area = w * h

        results = model.predict(img, conf=0.20, verbose=False)
        result  = results[0]

        lines = []
        if result.boxes is not None:
            for box in result.boxes:
                coco_cls = int(box.cls.item())
                conf     = float(box.conf.item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].cpu().numpy()]
                bw, bh    = x2 - x1, y2 - y1
                area      = bw * bh
                cx_img    = (x1 + x2) / 2
                cy_img    = (y1 + y2) / 2
                aspect    = max(bw, bh) / max(min(bw, bh), 1)
                rel_y     = cy_img / h   # 0 = top, 1 = bottom

                # ── Standard classes (COCO → our index) ──────────────────────
                if coco_cls in COCO_ID_TO_CUSTOM and conf >= 0.40:
                    lines.append(_yolo_line(COCO_ID_TO_CUSTOM[coco_cls], x1, y1, x2, y2, w, h))
                    counts["standard"] += 1

                # ── TOMATO seed ───────────────────────────────────────────────
                # Carrot (51), orange (49), apple (47) detections that are:
                #   • small-to-medium (< 8% of frame)
                #   • roughly circular (aspect < 1.6)
                #   • located in lower 70% of frame (on table/counter)
                elif coco_cls in CANDIDATE_COCO_IDS["tomato"] and conf >= 0.20:
                    if area / frame_area < 0.08 and aspect < 1.6 and rel_y > 0.30:
                        lines.append(_yolo_line(0, x1, y1, x2, y2, w, h))
                        counts["tomato_seed"] += 1

                # ── CHOPPING BOARD seed ───────────────────────────────────────
                # Hot dog (52), sandwich (48), dining table (60) detections that are:
                #   • large (> 5% of frame)
                #   • wide/flat (aspect > 1.5  OR  width > 25% of frame)
                elif coco_cls in CANDIDATE_COCO_IDS["chopping_board"] and conf >= 0.20:
                    is_large  = area / frame_area > 0.05
                    is_flat   = aspect > 1.4 or bw / w > 0.25
                    if is_large and is_flat:
                        lines.append(_yolo_line(1, x1, y1, x2, y2, w, h))
                        counts["chopping_board_seed"] += 1

                # ── BANGLE seed ───────────────────────────────────────────────
                # Donut (54), knife (43) detections that are:
                #   • small (< 5% of frame)
                #   • compact / nearly circular (aspect < 1.8)
                #   • in upper 60% of frame (wrist area in egocentric view)
                elif coco_cls in CANDIDATE_COCO_IDS["bangle"] and conf >= 0.20:
                    if area / frame_area < 0.05 and aspect < 1.8 and rel_y < 0.65:
                        lines.append(_yolo_line(2, x1, y1, x2, y2, w, h))
                        counts["bangle_seed"] += 1

        lpath = os.path.join(LABELS_DIR, Path(fpath).stem + ".txt")
        _save_label_file(lpath, lines)

    print(f"\n  Pseudo-labeling complete:")
    print(f"    Standard objects      : {counts['standard']}")
    print(f"    Tomato seeds          : {counts['tomato_seed']}  (← needs review)")
    print(f"    Chopping board seeds  : {counts['chopping_board_seed']}  (← needs review)")
    print(f"    Bangle seeds          : {counts['bangle_seed']}  (← needs review)")
    print(f"\n  ⚠  Seeds are GUESSES.  Correct them before training.")
    print(f"  → Use the web UI at http://127.0.0.1:5000/annotate")
    print(f"  → OR run:  python finetune_custom_detector.py --step review")


# ── Step 2: OpenCV label reviewer ─────────────────────────────────────────────

def review_labels():
    """
    OpenCV-based quick reviewer.  Use the Flask web UI at /annotate for a better experience.

    Controls:
      N / Space  — next frame
      P          — previous frame
      [ / ]      — select prev/next box
      0-9        — relabel selected box to that class index
      D          — delete selected box
      Q / Esc    — save and quit
    """
    print("\n[Step 2] OpenCV Label Reviewer")
    print("  TIP: The web UI at http://127.0.0.1:5000/annotate is easier to use.")
    print("  Controls: N=next  P=prev  [/]=select box  0-9=relabel  D=delete  Q=quit\n")

    all_images = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")))
    if not all_images:
        print(f"ERROR: No images found in {IMAGES_DIR}.  Run --step extract first.")
        sys.exit(1)

    # Prioritise frames that have custom-class seed labels (classes 0, 1, 2)
    priority, rest = [], []
    for p in all_images:
        lpath = os.path.join(LABELS_DIR, Path(p).stem + ".txt")
        if os.path.isfile(lpath):
            with open(lpath) as f:
                content = f.read()
            if any(content.startswith(str(c) + " ") or f"\n{c} " in content for c in (0, 1, 2)):
                priority.append(p)
                continue
        rest.append(p)

    pool = priority[:REVIEW_SAMPLE] + rest[:max(0, REVIEW_SAMPLE - len(priority))]
    print(f"  Reviewing {len(pool)} frames ({len(priority)} with custom-class seeds first)")

    idx    = 0
    sel    = 0   # selected box index

    while True:
        img_path  = pool[idx]
        img       = cv2.imread(img_path)
        h, w      = img.shape[:2]
        lpath     = os.path.join(LABELS_DIR, Path(img_path).stem + ".txt")
        boxes     = _load_label_file(lpath, w, h)

        display = img.copy()
        for i, b in enumerate(boxes):
            color = REVIEW_COLORS[b["cls"]] if b["cls"] < len(REVIEW_COLORS) else (128, 128, 128)
            thick = 3 if i == sel else 1
            cv2.rectangle(display, (b["x1"], b["y1"]), (b["x2"], b["y2"]), color, thick)
            label = CUSTOM_CLASSES[b["cls"]] if b["cls"] < len(CUSTOM_CLASSES) else f"cls_{b['cls']}"
            cv2.putText(display, f"[{i}] {label}", (b["x1"], max(14, b["y1"] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Legend strip at bottom
        legend_y = h - 14
        cv2.rectangle(display, (0, h - 28), (w, h), (20, 20, 20), -1)
        cv2.putText(display,
                    f"Frame {idx+1}/{len(pool)} | box {sel}/{max(0,len(boxes)-1)} | "
                    f"N=next P=prev [/]=sel 0-9=relabel D=del Q=quit",
                    (8, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        # Class quick-reference on the right
        for ci, cname in enumerate(CUSTOM_CLASSES[:10]):
            c = REVIEW_COLORS[ci] if ci < len(REVIEW_COLORS) else (128, 128, 128)
            cv2.putText(display, f"{ci}={cname}", (w - 150, 20 + ci * 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, c, 1)

        cv2.imshow("Label Reviewer — finetune_custom_detector", display)
        key = cv2.waitKey(0) & 0xFF

        if key in (ord('q'), 27):
            break
        elif key in (ord('n'), ord(' ')):
            idx = min(idx + 1, len(pool) - 1);  sel = 0
        elif key == ord('p'):
            idx = max(idx - 1, 0);              sel = 0
        elif key == ord('[') and boxes:
            sel = max(0, sel - 1)
        elif key == ord(']') and boxes:
            sel = min(len(boxes) - 1, sel + 1)
        elif key == ord('d') and boxes:
            boxes.pop(sel)
            sel = max(0, sel - 1)
            _boxes_to_label_file(lpath, boxes)
        elif ord('0') <= key <= ord('9'):
            new_cls = key - ord('0')
            if new_cls < NC and boxes:
                boxes[sel]["cls"] = new_cls
                _boxes_to_label_file(lpath, boxes)

    cv2.destroyAllWindows()
    print("  Review complete.")


# ── Step 3: Train ──────────────────────────────────────────────────────────────

def train_model():
    print("\n[Step 3] Fine-tuning YOLOv8 …")

    # ── Build train/val split ────────────────────────────────────────────────
    all_imgs = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.jpg")))
    valid = [p for p in all_imgs
             if os.path.isfile(os.path.join(LABELS_DIR, Path(p).stem + ".txt"))
             and os.path.getsize(os.path.join(LABELS_DIR, Path(p).stem + ".txt")) > 0]

    if not valid:
        print("ERROR: No labeled images found.  Run --step extract and --step review first.")
        sys.exit(1)

    random.shuffle(valid)
    split  = int(len(valid) * (1 - VAL_RATIO))
    trains = valid[:split]
    vals   = valid[split:] or valid[:1]   # ensure at least 1 val image

    print(f"  Dataset: {len(trains)} train / {len(vals)} val")
    if len(trains) < 30:
        print(f"  WARNING: {len(trains)} training images is low.")
        print(f"  Recommended: ≥ 100 images per custom class for reliable results.")
        print(f"  Add more videos with --step extract --video <path>")

    # Copy to split directories
    for split_name, paths in [("train", trains), ("val", vals)]:
        img_dir = os.path.join(FINETUNE_DIR, split_name, "images")
        lbl_dir = os.path.join(FINETUNE_DIR, split_name, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        for src in paths:
            shutil.copy(src, os.path.join(img_dir, Path(src).name))
            lsrc = os.path.join(LABELS_DIR, Path(src).stem + ".txt")
            shutil.copy(lsrc, os.path.join(lbl_dir, Path(src).stem + ".txt"))

    # Write dataset.yaml
    yaml_data = {
        "path":  os.path.abspath(FINETUNE_DIR),
        "train": "train/images",
        "val":   "val/images",
        "nc":    NC,
        "names": CUSTOM_CLASSES,
    }
    with open(DATASET_YAML, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False)
    print(f"  YAML: {DATASET_YAML}")
    print(f"  Classes ({NC}): {CUSTOM_CLASSES}")

    # ── Train ────────────────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    model = YOLO("yolov8n.pt")   # fine-tune from COCO pretrained weights

    model.train(
        data      = os.path.abspath(DATASET_YAML),
        epochs    = 40,
        imgsz     = 640,
        batch     = 8,
        lr0       = 0.001,       # lower LR for fine-tuning
        lrf       = 0.01,
        warmup_epochs = 3,
        patience  = 12,          # early stopping
        augment   = True,        # random flip/scale/HSV helps generalise
        save      = True,
        project   = "finetune_runs",
        name      = "kitchen_detector",
        exist_ok  = True,
        device    = "cpu",       # change to "0" if GPU is available
        verbose   = True,
    )

    best = os.path.join("finetune_runs", "kitchen_detector", "weights", "best.pt")
    if os.path.isfile(best):
        shutil.copy(best, TRAINED_MODEL_PATH)
        print(f"\n  ✅ Model saved → {TRAINED_MODEL_PATH}")
        print(f"  The patched object_detector.py auto-loads it on next pipeline run.")
    else:
        print(f"  WARNING: best.pt not found at {best}")
        print(f"  Check finetune_runs/kitchen_detector/weights/ manually.")


# ── Step 4: Test ───────────────────────────────────────────────────────────────

def test_model(video_path: str):
    print(f"\n[Step 4] Testing fine-tuned model on: {video_path}")

    if not os.path.isfile(TRAINED_MODEL_PATH):
        print(f"ERROR: {TRAINED_MODEL_PATH} not found.  Run --step train first.")
        sys.exit(1)

    model = YOLO(TRAINED_MODEL_PATH)
    cap   = cv2.VideoCapture(video_path)
    n     = 0
    print("  Press Q to stop.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        n += 1
        if n % 4 != 0:
            continue

        results = model.predict(frame, conf=0.35, verbose=False)
        display = results[0].plot()

        # Overlay class legend
        for ci, cname in enumerate(CUSTOM_CLASSES[:3]):    # only custom classes
            c = REVIEW_COLORS[ci]
            cv2.putText(display, f"★ {cname}", (10, 25 + ci * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)

        cv2.putText(display, f"kitchen_detector.pt | frame {n} | Q=quit",
                    (10, display.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 2)

        cv2.imshow("Kitchen Detector — fine-tuned", display)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLO for kitchen manipulation video.")
    parser.add_argument("--step",  choices=["extract", "review", "train", "test"], required=True)
    parser.add_argument("--video", type=str, help="Path to input video (extract / test steps)")
    args = parser.parse_args()

    if args.step == "extract":
        if not args.video:
            parser.error("--video is required for --step extract")
        extract_and_label(args.video)
    elif args.step == "review":
        review_labels()
    elif args.step == "train":
        train_model()
    elif args.step == "test":
        if not args.video:
            parser.error("--video is required for --step test")
        test_model(args.video)
