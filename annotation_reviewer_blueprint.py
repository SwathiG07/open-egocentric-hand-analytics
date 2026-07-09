"""
Annotation Reviewer — Flask Blueprint
======================================
Drop-in annotation review tool for the Open Hand Intelligence pipeline.

Provides routes for a browser-based bounding-box editor that reads your
existing object_annotations.json output and lets you relabel, delete,
or draw new boxes — then saves the corrected data back.

INSTALLATION
------------
1. Copy this file into your project root:
       cp annotation_reviewer_blueprint.py annotation_reviewer_blueprint.py

2. Copy annotation_review.html into your templates folder:
       cp annotation_review.html templates/annotation_review.html

3. In app.py, register the blueprint (add these 3 lines near the top):
       from annotation_reviewer_blueprint import annotation_bp
       app.register_blueprint(annotation_bp)

4. Restart your Flask server and open:
       http://127.0.0.1:5000/annotate

That's it — no new dependencies needed.
"""

import base64
import copy
import json
import os

import cv2
import numpy as np
from flask import Blueprint, jsonify, request, send_file, render_template

annotation_bp = Blueprint("annotation", __name__)

OUTPUT_ROOT = "output"

# ── Class definitions (must match your detector's ALLOWED list) ───────────────
CLASSES = {
    # ── Custom domain classes (not in COCO — these are your target fixes) ──
    "tomato":         {"id": -1,  "color": "#ff3b30"},  # was misdetected as carrot/orange
    "chopping_board": {"id": -2,  "color": "#34c759"},  # was misdetected as hot dog/sandwich
    "bangle":         {"id": -3,  "color": "#ff2d97"},  # was misdetected as donut/knife/carrot
    # ── Standard COCO classes kept for manipulation context ──
    "bottle":         {"id": 39,  "color": "#ff9500"},
    "cup":            {"id": 41,  "color": "#ffd700"},
    "fork":           {"id": 42,  "color": "#00b4d8"},
    "knife":          {"id": 43,  "color": "#e63946"},
    "spoon":          {"id": 44,  "color": "#a8dadc"},
    "bowl":           {"id": 45,  "color": "#457b9d"},
    "laptop":         {"id": 63,  "color": "#8338ec"},
    "mouse":          {"id": 64,  "color": "#fb5607"},
    "remote":         {"id": 65,  "color": "#ffbe0b"},
    "keyboard":       {"id": 66,  "color": "#3a86ff"},
    "cell phone":     {"id": 67,  "color": "#06d6a0"},
    "book":           {"id": 73,  "color": "#ef476f"},
    "scissors":       {"id": 76,  "color": "#ffd166"},
    "other":          {"id": 999, "color": "#aaaaaa"},
}


def _session_dirs():
    """Return list of session directory names that have object_annotations.json."""
    if not os.path.isdir(OUTPUT_ROOT):
        return []
    sessions = []
    for name in sorted(os.listdir(OUTPUT_ROOT)):
        ann_path = os.path.join(OUTPUT_ROOT, name, "object_annotations.json")
        if os.path.isfile(ann_path):
            sessions.append(name)
    return sessions


def _load_annotations(session: str) -> dict | None:
    path = os.path.join(OUTPUT_ROOT, session, "object_annotations.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def _save_annotations(session: str, data: dict):
    path = os.path.join(OUTPUT_ROOT, session, "object_annotations.json")
    # Keep a backup of the original (only on first save)
    backup = path.replace(".json", ".original.json")
    if not os.path.exists(backup):
        with open(path) as f:
            original = f.read()
        with open(backup, "w") as f:
            f.write(original)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _frame_image_path(session: str, frame_id: int) -> str | None:
    rgb_dir = os.path.join(OUTPUT_ROOT, session, "rgb_frames")
    path = os.path.join(rgb_dir, f"frame_{frame_id:05d}.jpg")
    if os.path.isfile(path):
        return path
    # Try without zero-padding
    path2 = os.path.join(rgb_dir, f"frame_{frame_id}.jpg")
    return path2 if os.path.isfile(path2) else None


def _encode_frame(frame_path: str, boxes: list, frame_w: int, frame_h: int) -> str:
    """Encode frame as base64 JPEG with bounding boxes drawn on it."""
    img = cv2.imread(frame_path)
    if img is None:
        img = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

    # Draw boxes
    color_map = {name: tuple(int(info["color"].lstrip("#")[i:i+2], 16) for i in (4, 2, 0))
                 for name, info in CLASSES.items()}

    for box in boxes:
        bbox = box.get("bounding_box", {})
        cls = box.get("class_name", "other")
        conf = box.get("confidence", 0.0)
        x1, y1 = bbox.get("x1", 0), bbox.get("y1", 0)
        x2, y2 = bbox.get("x2", 0), bbox.get("y2", 0)
        color = color_map.get(cls, (170, 170, 170))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{cls} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, max(th, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode("utf-8")


# ── Routes ────────────────────────────────────────────────────────────────────

@annotation_bp.route("/annotate")
def annotate_page():
    return render_template("annotation_review.html")


@annotation_bp.route("/api/annotate/sessions")
def list_sessions():
    sessions = _session_dirs()
    result = []
    for s in sessions:
        data = _load_annotations(s)
        if data:
            total = data.get("total_frames", 0)
            frames_with = data.get("summary", {}).get("frames_with_objects", 0)
            classes = data.get("summary", {}).get("unique_classes_detected", [])
            has_backup = os.path.isfile(
                os.path.join(OUTPUT_ROOT, s, "object_annotations.original.json")
            )
            result.append({
                "name": s,
                "total_frames": total,
                "frames_with_objects": frames_with,
                "unique_classes": classes,
                "has_backup": has_backup,
            })
    return jsonify({"sessions": result})


@annotation_bp.route("/api/annotate/frames/<session>")
def list_frames(session: str):
    data = _load_annotations(session)
    if data is None:
        return jsonify({"error": f"Session '{session}' not found"}), 404

    frames_summary = []
    for f in data.get("frames", []):
        frames_summary.append({
            "frame_id": f["frame_id"],
            "timestamp_ms": f.get("timestamp_ms", 0),
            "total_objects": f.get("total_objects", len(f.get("objects", []))),
            "classes": list({obj["class_name"] for obj in f.get("objects", [])}),
        })

    return jsonify({
        "session": session,
        "total_frames": data.get("total_frames", 0),
        "frames": frames_summary,
        "classes": list(CLASSES.keys()),
        "class_colors": {name: info["color"] for name, info in CLASSES.items()},
    })


@annotation_bp.route("/api/annotate/frame/<session>/<int:frame_id>")
def get_frame(session: str, frame_id: int):
    data = _load_annotations(session)
    if data is None:
        return jsonify({"error": f"Session '{session}' not found"}), 404

    frame_entry = next(
        (f for f in data.get("frames", []) if f["frame_id"] == frame_id), None
    )
    if frame_entry is None:
        return jsonify({"error": f"Frame {frame_id} not found in session"}), 404

    frame_w = data.get("resolution", {}).get("width") or 1920
    frame_h = data.get("resolution", {}).get("height") or 1080

    # Try to get resolution from metadata
    meta_path = os.path.join(OUTPUT_ROOT, session, "metadata.json")
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        frame_w = meta.get("width", frame_w)
        frame_h = meta.get("height", frame_h)

    objects = frame_entry.get("objects", [])
    img_path = _frame_image_path(session, frame_id)

    image_b64 = None
    if img_path:
        _, buf = cv2.imencode(".jpg", cv2.imread(img_path), [cv2.IMWRITE_JPEG_QUALITY, 88])
        image_b64 = base64.b64encode(buf).decode("utf-8")
    else:
        # No image found — return a placeholder
        placeholder = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
        cv2.putText(placeholder, f"Frame {frame_id} — image not found",
                    (40, frame_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (80, 80, 80), 2)
        _, buf = cv2.imencode(".jpg", placeholder)
        image_b64 = base64.b64encode(buf).decode("utf-8")

    return jsonify({
        "frame_id": frame_id,
        "timestamp_ms": frame_entry.get("timestamp_ms", 0),
        "frame_width": frame_w,
        "frame_height": frame_h,
        "objects": objects,
        "image_b64": image_b64,
        "classes": list(CLASSES.keys()),
        "class_colors": {name: info["color"] for name, info in CLASSES.items()},
    })


@annotation_bp.route("/api/annotate/save/<session>/<int:frame_id>", methods=["POST"])
def save_frame(session: str, frame_id: int):
    """Save corrected annotations for a single frame."""
    body = request.get_json(force=True)
    objects = body.get("objects", [])

    data = _load_annotations(session)
    if data is None:
        return jsonify({"error": f"Session '{session}' not found"}), 404

    # Find and update the frame entry
    for f in data.get("frames", []):
        if f["frame_id"] == frame_id:
            # Rebuild objects with correct bounding_box fields
            cleaned = []
            for i, obj in enumerate(objects):
                bbox = obj.get("bounding_box", {})
                x1, y1 = int(bbox.get("x1", 0)), int(bbox.get("y1", 0))
                x2, y2 = int(bbox.get("x2", 0)), int(bbox.get("y2", 0))
                w = x2 - x1
                h = y2 - y1
                cleaned.append({
                    "object_id": i,
                    "class_id": CLASSES.get(obj.get("class_name", "other"), {}).get("id", 999),
                    "class_name": obj.get("class_name", "other"),
                    "confidence": float(obj.get("confidence", 1.0)),
                    "detection_quality": obj.get("detection_quality", "high"),
                    "manipulation_relevant": True,
                    "bounding_box": {
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "cx": x1 + w // 2, "cy": y1 + h // 2,
                        "width": w, "height": h,
                    },
                    "manually_reviewed": True,
                })
            f["objects"] = cleaned
            f["total_objects"] = len(cleaned)
            break

    # Recompute summary
    unique_classes = set()
    total_det = 0
    frames_with = 0
    for f in data.get("frames", []):
        if f.get("objects"):
            frames_with += 1
            total_det += len(f["objects"])
            for obj in f["objects"]:
                unique_classes.add(obj["class_name"])

    if "summary" not in data:
        data["summary"] = {}
    data["summary"]["unique_classes_detected"] = sorted(unique_classes)
    data["summary"]["total_detections"] = total_det
    data["summary"]["frames_with_objects"] = frames_with

    _save_annotations(session, data)
    return jsonify({"success": True, "frame_id": frame_id, "objects_saved": len(objects)})


@annotation_bp.route("/api/annotate/restore/<session>", methods=["POST"])
def restore_original(session: str):
    """Restore the original (pre-review) annotations from backup."""
    backup = os.path.join(OUTPUT_ROOT, session, "object_annotations.original.json")
    current = os.path.join(OUTPUT_ROOT, session, "object_annotations.json")
    if not os.path.isfile(backup):
        return jsonify({"error": "No backup found — annotations were never modified"}), 404
    with open(backup) as f:
        original = f.read()
    with open(current, "w") as f:
        f.write(original)
    return jsonify({"success": True, "message": "Restored original annotations"})


@annotation_bp.route("/api/annotate/export_training/<session>")
def export_training_labels(session: str):
    """
    Export reviewed annotations as YOLO training labels (.txt files).
    Returns a JSON manifest of label file paths written to output/<session>/yolo_labels/.
    """
    data = _load_annotations(session)
    if data is None:
        return jsonify({"error": f"Session '{session}' not found"}), 404

    meta_path = os.path.join(OUTPUT_ROOT, session, "metadata.json")
    frame_w, frame_h = 1920, 1080
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        frame_w = meta.get("width", frame_w)
        frame_h = meta.get("height", frame_h)

    label_dir = os.path.join(OUTPUT_ROOT, session, "yolo_labels")
    os.makedirs(label_dir, exist_ok=True)

    class_names = list(CLASSES.keys())
    written = 0

    for f in data.get("frames", []):
        frame_id = f["frame_id"]
        objects = f.get("objects", [])

        lines = []
        for obj in objects:
            cls_name = obj.get("class_name", "other")
            if cls_name not in class_names:
                cls_name = "other"
            cls_idx = class_names.index(cls_name)
            bbox = obj.get("bounding_box", {})
            x1, y1 = bbox.get("x1", 0), bbox.get("y1", 0)
            x2, y2 = bbox.get("x2", 0), bbox.get("y2", 0)
            cx_n = ((x1 + x2) / 2) / frame_w
            cy_n = ((y1 + y2) / 2) / frame_h
            bw_n = (x2 - x1) / frame_w
            bh_n = (y2 - y1) / frame_h
            lines.append(f"{cls_idx} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")

        label_path = os.path.join(label_dir, f"frame_{frame_id:05d}.txt")
        with open(label_path, "w") as lf:
            lf.write("\n".join(lines))
        written += 1

    # Write dataset.yaml
    yaml_path = os.path.join(OUTPUT_ROOT, session, "dataset.yaml")
    rgb_dir = os.path.abspath(os.path.join(OUTPUT_ROOT, session, "rgb_frames"))
    yaml_content = (
        f"path: {os.path.abspath(os.path.join(OUTPUT_ROOT, session))}\n"
        f"train: rgb_frames\n"
        f"val: rgb_frames\n"
        f"nc: {len(class_names)}\n"
        f"names: {class_names}\n"
    )
    with open(yaml_path, "w") as yf:
        yf.write(yaml_content)

    return jsonify({
        "success": True,
        "label_dir": label_dir,
        "yaml_path": yaml_path,
        "frames_exported": written,
        "classes": class_names,
        "next_step": f"python patches/finetune_yolo_bangles.py --step train",
    })
