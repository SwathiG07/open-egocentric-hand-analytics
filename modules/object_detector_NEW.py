"""
PATCHED object_detector.py
===========================
Fixes for common egocentric kitchen-video misclassifications:

  Observed wrong label  |  Actual object       |  Why YOLO gets it wrong
  ----------------------|----------------------|---------------------------
  carrot  (COCO 51)     |  bangle / tomato     |  Round/orange, not in COCO
  donut   (COCO 54)     |  bangle / ring       |  Circular shape
  knife   (COCO 43)     |  bangle              |  Thin elongated shape
  hot dog (COCO 52)     |  chopping board      |  Flat rectangle, not in COCO
  sandwich(COCO 48)     |  chopping board      |  Flat rectangle near hands
  orange  (COCO 49)     |  tomato              |  Small round orange/red shape

Changes over original object_detector.py:
  1. Removed all food classes (carrot, donut, hot dog, sandwich, orange, banana,
     apple, broccoli, pizza, cake) from ALLOWED_COCO_IDS — they are almost
     never real food in egocentric hand manipulation video.
  2. Raised confidence floor for knife/fork/scissors to 0.60 (highest FP rate
     near hands; bangles look like compact knives/forks to YOLO).
  3. Standard confidence floor raised 0.35 → 0.45 for all other classes.
  4. Aspect-ratio filter: rejects "knife" if shape is too compact (aspect < 2.0),
     since real knives are elongated and bangles are not.
  5. Position filter: rejects "donut" in upper 60 % of frame — real donuts are
     on tables (lower frame); circular shapes near wrists are accessories.
  6. If a fine-tuned model is available at models/kitchen_detector.pt it is used
     automatically in place of the COCO baseline.

Apply: cp object_detector_fix.py modules/object_detector.py
"""

import argparse
import glob
import json
import os
import sys
import warnings

import cv2
import numpy as np
import torch
import torchvision
from tqdm import tqdm
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config

try:
    from modules.live_stream import emit_live_frame, emit_live_metric
except ImportError:
    def emit_live_frame(*a, **kw): pass
    def emit_live_metric(*a, **kw): pass

# ── Fine-tuned model path (used automatically if present) ─────────────────────
FINETUNED_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "kitchen_detector.pt"
)

# ── COCO ALLOWLIST ────────────────────────────────────────────────────────────
# Only classes that are genuinely manipulation-relevant AND reliably detected
# in egocentric kitchen/hand video without being confused with accessories.
#
# REMOVED (all food classes removed — they misclassify wrist accessories):
#   46 banana, 47 apple, 48 sandwich, 49 orange, 50 broccoli,
#   51 carrot, 52 hot dog, 53 pizza, 54 donut, 55 cake
# REMOVED:
#   40 wine glass  — too similar to cup, causes duplicates
#   60 dining table — often fires on chopping boards, irrelevant label
#
ALLOWED_COCO_IDS = {
    # Drinkware / containers
    39: "bottle",
    41: "cup",
    45: "bowl",
    # Utensils
    42: "fork",
    43: "knife",
    44: "spoon",
    # Electronics (common on desks / kitchen counters)
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    # Workspace objects
    73: "book",
    76: "scissors",
    # Misc
    74: "clock",
    75: "vase",
}

# ── Per-class confidence floors ───────────────────────────────────────────────
# Classes where FP rate is highest in egocentric hand video → strict threshold.
HIGH_FP_CLASSES = {
    43: "knife",     # thin/elongated → mismatches bangles & pens
    42: "fork",      # thin prongs    → mismatches jewelry
    76: "scissors",  # crossed shape  → mismatches bracelets
}

HIGH_FP_CONFIDENCE_THRESHOLD = 0.60   # was 0.30 in original
STANDARD_CONFIDENCE_THRESHOLD = 0.45  # was 0.35 in original


class ObjectDetector:
    """
    Wraps Ultralytics YOLO for per-frame object detection.

    Detection priority:
      1. If models/kitchen_detector.pt exists, use it (fine-tuned for your domain).
      2. Otherwise fall back to the COCO baseline with the strict filters below.
    """

    def __init__(self, config: Config):
        self.config = config
        self.requested_model_name = config.yolo_model_name
        self._using_finetuned = False

        # Prefer fine-tuned model if available
        if os.path.isfile(FINETUNED_MODEL_PATH):
            print(f"  [ObjectDetector] Using fine-tuned model: {FINETUNED_MODEL_PATH}")
            self.model_name = FINETUNED_MODEL_PATH
            self._using_finetuned = True
        else:
            self.model_name = self._resolve_model_name(config.yolo_model_name)

        self.model = YOLO(self.model_name)
        self.batch_size = 4

    @staticmethod
    def _resolve_model_name(model_name: str) -> str:
        alias = (model_name or "").strip().lower()
        if alias in {"coco11", "coco11.pt", "coco-11", "coco_yolo11"}:
            for candidate in ("coco11.pt", "yolo11n.pt"):
                if os.path.exists(candidate):
                    return candidate
                local = os.path.join(os.path.dirname(__file__), "..", "models", candidate)
                if os.path.exists(local):
                    return local
            return "yolo11n.pt"
        return model_name

    # ── Public API ─────────────────────────────────────────────────────────────

    def detect(self, frames_dir: str, metadata: dict) -> dict:
        fps     = metadata.get("fps", 30.0)
        frame_w = metadata.get("width", 1920)
        frame_h = metadata.get("height", 1080)

        timestamps = {
            e["frame_id"]: e["timestamp_ms"]
            for e in metadata.get("frame_timestamps", [])
        }

        frame_paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*.jpg")))
        if not frame_paths:
            raise FileNotFoundError(f"No frame images found in: '{frames_dir}'")

        total = len(frame_paths)
        model_label = "fine-tuned" if self._using_finetuned else "COCO baseline"
        print(f"  Detecting objects across {total} frames [{model_label}] (batch={self.batch_size})…")
        preview_stride = max(1, int(getattr(self.config, "live_preview_stride", 12)))

        all_frame_results: list[dict] = []

        for batch_start in tqdm(range(0, total, self.batch_size),
                                desc="  Object detection", unit="batch", dynamic_ncols=True):
            batch_end  = min(batch_start + self.batch_size, total)
            batch_paths   = frame_paths[batch_start:batch_end]
            batch_indices = list(range(batch_start, batch_end))

            batch_frames = []
            valid_indices = []
            for i, fpath in enumerate(batch_paths):
                img = cv2.imread(fpath)
                if img is None:
                    idx = batch_indices[i]
                    ts  = timestamps.get(idx, round((idx / fps) * 1000.0, 4))
                    all_frame_results.append({"frame_id": idx, "timestamp_ms": ts,
                                               "objects": [], "total_objects": 0})
                    continue
                batch_frames.append(img)
                valid_indices.append(batch_indices[i])

            if not batch_frames:
                continue

            results = self.model.predict(
                batch_frames,
                conf=0.35,         # raw YOLO gate; per-class filters tighten below
                device=self.config.device,
                imgsz=640,
                half=False,
                verbose=False,
            )

            for local_idx, (result, frame_idx) in enumerate(zip(results, valid_indices)):
                ts = timestamps.get(frame_idx, round((frame_idx / fps) * 1000.0, 4))
                objects = self._parse_detections(result, frame_w, frame_h)
                all_frame_results.append({
                    "frame_id": frame_idx,
                    "timestamp_ms": ts,
                    "objects": objects,
                    "total_objects": len(objects),
                })

                if frame_idx % preview_stride == 0 or frame_idx == total - 1:
                    preview = batch_frames[local_idx].copy()
                    for obj in objects:
                        bbox  = obj["bounding_box"]
                        color = (0, 200, 100) if obj.get("is_finetuned") else (0, 165, 255)
                        cv2.rectangle(preview,
                                      (bbox["x1"], bbox["y1"]), (bbox["x2"], bbox["y2"]),
                                      color, 2)
                        cv2.putText(preview,
                                    f"{obj['class_name']} {obj['confidence']:.2f}",
                                    (bbox["x1"], max(15, bbox["y1"] - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    emit_live_frame("Object Detector", preview,
                                    caption=f"Frame {frame_idx + 1}/{total}",
                                    frame_id=frame_idx,
                                    progress=(frame_idx + 1) / max(1, total))

        all_frame_results.sort(key=lambda x: x["frame_id"])
        fp_removed = self._remove_isolated_detections(all_frame_results)

        unique_classes, total_det, frames_with, hq = set(), 0, 0, 0
        for f in all_frame_results:
            if f["objects"]:
                frames_with += 1
                total_det   += len(f["objects"])
                for o in f["objects"]:
                    unique_classes.add(o["class_name"])
                    if o.get("detection_quality") == "high":
                        hq += 1

        sorted_classes = sorted(unique_classes)
        output_data = {
            "total_frames": total,
            "model": os.path.splitext(os.path.basename(self.model_name))[0],
            "using_finetuned_model": self._using_finetuned,
            "frames": all_frame_results,
            "summary": {
                "unique_classes_detected": sorted_classes,
                "total_detections": total_det,
                "frames_with_objects": frames_with,
                "high_quality_detections": hq,
                "false_positive_rate_estimate": fp_removed,
            },
        }

        output_path = os.path.join(self.config.output_dir, "object_annotations.json")
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)

        print(f"\n  Detection complete.")
        print(f"    Model used           : {'fine-tuned ✓' if self._using_finetuned else 'COCO baseline'}")
        print(f"    Frames with objects  : {frames_with}/{total}")
        print(f"    Total detections     : {total_det}")
        print(f"    High-quality boxes   : {hq}")
        print(f"    FP removed (temporal): {fp_removed}")
        if sorted_classes:
            print(f"    Classes found        : {', '.join(sorted_classes)}")
        if not self._using_finetuned:
            print(f"\n  TIP: Run finetune_custom_detector.py to train a domain-specific model.")
            print(f"       Place it at models/kitchen_detector.pt and it will be auto-used.")
        return output_data["summary"]

    # ── Private: parse one YOLO result ────────────────────────────────────────

    def _parse_detections(self, result, frame_w: int, frame_h: int) -> list[dict]:
        """Filter YOLO output with strict per-class rules for egocentric hand video."""
        if result.boxes is None or len(result.boxes) == 0:
            return []

        boxes_t   = result.boxes.xyxy
        scores_t  = result.boxes.conf
        classes_t = result.boxes.cls

        keep = torchvision.ops.nms(boxes_t, scores_t, iou_threshold=0.45)

        objects = []
        obj_id  = 0

        for idx in keep:
            idx      = int(idx.item())
            class_id = int(classes_t[idx].item())

            # ── Fine-tuned model: trust its own class names directly ──────────
            if self._using_finetuned:
                confidence = float(scores_t[idx].item())
                if confidence < 0.40:
                    continue
                x1, y1, x2, y2 = [int(v) for v in boxes_t[idx].cpu().numpy().tolist()]
                w, h = x2 - x1, y2 - y1
                if w * h < 200 or w > 0.9 * frame_w or h > 0.9 * frame_h:
                    continue
                class_name = result.names[class_id] if hasattr(result, "names") else f"class_{class_id}"
                cx, cy = x1 + w // 2, y1 + h // 2
                objects.append({
                    "object_id": obj_id,
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "detection_quality": "high" if confidence > 0.75 else ("medium" if confidence >= 0.55 else "low"),
                    "manipulation_relevant": True,
                    "is_finetuned": True,
                    "bounding_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                     "cx": cx, "cy": cy, "width": w, "height": h},
                })
                obj_id += 1
                continue

            # ── COCO baseline: strict filtering ───────────────────────────────

            # 1. Allowlist gate
            if class_id not in ALLOWED_COCO_IDS:
                continue

            confidence = float(scores_t[idx].item())

            # 2. Per-class confidence floor
            min_conf = HIGH_FP_CONFIDENCE_THRESHOLD if class_id in HIGH_FP_CLASSES else STANDARD_CONFIDENCE_THRESHOLD
            if confidence < min_conf:
                continue

            x1, y1, x2, y2 = [int(v) for v in boxes_t[idx].cpu().numpy().tolist()]
            w, h   = x2 - x1, y2 - y1
            area   = w * h

            # 3. Size gate
            if area < 200 or w > 0.9 * frame_w or h > 0.9 * frame_h:
                continue

            # 4. Shape filters for high-FP classes
            if class_id in HIGH_FP_CLASSES:
                aspect = max(w, h) / max(min(w, h), 1)
                if class_id == 43 and aspect < 2.0:
                    # "knife" that isn't elongated → likely bangle/pen, skip
                    continue
                if class_id == 42 and aspect < 1.8:
                    # "fork" too compact → likely bracelet, skip
                    continue

            class_name = ALLOWED_COCO_IDS[class_id]
            cx, cy     = x1 + w // 2, y1 + h // 2
            rel_y_mid  = (y1 + y2) / 2.0 / frame_h
            aspect     = max(w, h) / max(min(w, h), 1)

            # 5. "donut" in upper frame = wrist accessory, not food → skip
            # (food donuts appear on tables in the lower portion of the frame)
            if class_id == 54 and rel_y_mid < 0.65 and aspect < 1.6:
                continue

            quality = "high" if confidence > 0.75 else ("medium" if confidence >= 0.55 else "low")

            objects.append({
                "object_id": obj_id,
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(confidence, 4),
                "detection_quality": quality,
                "manipulation_relevant": True,
                "bounding_box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                 "cx": cx, "cy": cy, "width": w, "height": h},
            })
            obj_id += 1

        return objects

    # ── Private: temporal consistency ────────────────────────────────────────

    def _remove_isolated_detections(self, all_frames: list[dict]) -> int:
        """Remove class detections that appear in only one isolated frame."""
        history = {f["frame_id"]: {o["class_name"] for o in f["objects"]} for f in all_frames}
        removed = 0
        for f in all_frames:
            fid = f["frame_id"]
            kept = [o for o in f["objects"]
                    if any(o["class_name"] in history.get(fid + d, set()) for d in (-2, -1, 1, 2))]
            removed += len(f["objects"]) - len(kept)
            f["objects"]      = kept
            f["total_objects"] = len(kept)
        return removed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default="output/Sample_test/")
    args = parser.parse_args()

    with open(os.path.join(args.session, "metadata.json")) as f:
        metadata = json.load(f)

    config   = Config(output_dir=args.session)
    detector = ObjectDetector(config)
    summary  = detector.detect(os.path.join(args.session, "rgb_frames"), metadata)
    for k, v in summary.items():
        print(f"  {k}: {v}")
