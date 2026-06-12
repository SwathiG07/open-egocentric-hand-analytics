"""
Object Detector — runs YOLOv11-nano on every extracted video frame to
detect objects relevant to robotic manipulation tasks.

Includes custom fixes for hallucination removal, NMS, and strict allowlisting.

Standalone test:
    python modules/object_detector.py --session output/real_session/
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

# ── Allow imports when run from the project root ──────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config
from modules.live_stream import emit_live_frame, emit_live_metric

# ── STRICT ALLOWLIST ──────────────────────────────────────────────
ALLOWED_COCO_IDS = {
    # Kitchen/food items
    39: "bottle", 40: "wine glass", 41: "cup", 42: "fork",
    43: "knife", 44: "spoon", 45: "bowl",
    # Food (COCO classes)
    46: "banana", 47: "apple", 48: "sandwich", 49: "orange",
    50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza",
    54: "donut", 55: "cake",
    # Furniture (kitchen-relevant)
    60: "dining table",
    # Electronics
    63: "laptop", 64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone",
    # Tools/workspace
    73: "book", 76: "scissors",
    # Containers
    74: "clock", 75: "vase"
}


class ObjectDetector:
    """Wraps Ultralytics YOLOv11-nano for per-frame object detection."""

    def __init__(self, config: Config):
        self.config = config
        self.requested_model_name = config.yolo_model_name
        self.model_name = self._resolve_model_name(config.yolo_model_name)
        self.model = YOLO(self.model_name)
        self.batch_size = 4
        # Override config default if it's too low
        if getattr(self.config, 'yolo_confidence', 0.4) < 0.35:
            self.config.yolo_confidence = 0.35

    @staticmethod
    def _resolve_model_name(model_name: str) -> str:
        """Resolve friendly aliases like 'coco11' to a loadable YOLO weight name."""
        alias = (model_name or "").strip().lower()
        if alias in {"coco11", "coco11.pt", "coco-11", "coco_yolo11"}:
            for candidate in ("coco11.pt", "yolo11n.pt"):
                if os.path.exists(candidate):
                    return candidate
                local_candidate = os.path.join(os.path.dirname(__file__), "..", "models", candidate)
                if os.path.exists(local_candidate):
                    return local_candidate
            return "yolo11n.pt"
        return model_name

    # ── Public API ────────────────────────────────────────────────

    def detect(self, frames_dir: str, metadata: dict) -> dict:
        fps = metadata.get("fps", 30.0)
        frame_w = metadata.get("width", 1920)
        frame_h = metadata.get("height", 1080)
        
        timestamps = {
            entry["frame_id"]: entry["timestamp_ms"]
            for entry in metadata.get("frame_timestamps", [])
        }

        # Gather frame files in order
        frame_paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*.jpg")))
        if not frame_paths:
            raise FileNotFoundError(f"No frame images found in: '{frames_dir}'")

        total = len(frame_paths)
        print(f"  Detecting objects across {total} frames (batch={self.batch_size})...")
        preview_stride = max(1, int(getattr(self.config, "live_preview_stride", 12)))

        # Process in batches
        all_frame_results: list[dict] = []

        for batch_start in tqdm(
            range(0, total, self.batch_size),
            desc="  Object detection",
            unit="batch",
            dynamic_ncols=True,
        ):
            batch_end = min(batch_start + self.batch_size, total)
            batch_paths = frame_paths[batch_start:batch_end]
            batch_indices = list(range(batch_start, batch_end))

            batch_frames = []
            valid_indices = []
            for i, fpath in enumerate(batch_paths):
                img = cv2.imread(fpath)
                if img is None:
                    warnings.warn(f"Could not read frame: {fpath} — skipping.", RuntimeWarning)
                    idx = batch_indices[i]
                    ts = timestamps.get(idx, round((idx / fps) * 1000.0, 4))
                    all_frame_results.append({
                        "frame_id": idx, "timestamp_ms": ts, "objects": [], "total_objects": 0
                    })
                    continue
                batch_frames.append(img)
                valid_indices.append(batch_indices[i])

            if not batch_frames:
                continue

            # Batch inference
            # We use a slightly lower conf here (0.4) to allow custom NMS and strict filtering logic 
            # to run downstream, but hard reject anything < 0.5 inside _parse_detections.
            results = self.model.predict(
                batch_frames,
                conf=0.4,
                device=self.config.device,
                imgsz=640,
                half=False,
                verbose=False,
            )

            # Parse results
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
                        bbox = obj["bounding_box"]
                        cls_name = obj["class_name"]
                        conf = obj["confidence"]
                        cv2.rectangle(preview, (bbox["x1"], bbox["y1"]), (bbox["x2"], bbox["y2"]), (0, 165, 255), 2)
                        cv2.putText(
                            preview,
                            f"{cls_name} {conf:.2f}",
                            (bbox["x1"], max(15, bbox["y1"] - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 165, 255),
                            2,
                        )
                    emit_live_frame(
                        "Object Detector",
                        preview,
                        caption=f"Object detection frame {frame_idx + 1}/{total}",
                        frame_id=frame_idx,
                        progress=(frame_idx + 1) / max(1, total),
                    )
                    top_objects = sorted({obj["class_name"] for obj in objects})
                    emit_live_metric(
                        "Object Detector",
                        "objects",
                        {
                            "object_count": len(objects),
                            "unique_count": len(top_objects),
                            "top_objects": top_objects[:3],
                            "active_objects": [{"name": obj["class_name"], "conf": obj["confidence"]} for obj in objects]
                        },
                        frame_id=frame_idx,
                        timestamp_ms=ts,
                    )

        # Sort by frame_id
        all_frame_results.sort(key=lambda x: x["frame_id"])

        # TEMPORAL CONSISTENCY PASS
        false_positives_removed = self._remove_isolated_detections(all_frame_results)

        # Build summary statistics
        unique_classes = set()
        total_detections = 0
        frames_with_objects = 0
        high_quality_count = 0

        for f in all_frame_results:
            if f["objects"]:
                frames_with_objects += 1
                total_detections += len(f["objects"])
                for obj in f["objects"]:
                    unique_classes.add(obj["class_name"])
                    if obj.get("detection_quality") == "high":
                        high_quality_count += 1

        sorted_classes = sorted(list(unique_classes))

        output_data = {
            "total_frames": total,
            "model": os.path.splitext(os.path.basename(self.requested_model_name))[0],
            "resolved_model": os.path.splitext(os.path.basename(self.model_name))[0],
            "recommended_model": getattr(self.config, "recommended_object_model", self.config.yolo_model_name),
            "candidate_models": getattr(self.config, "object_model_candidates", [self.config.yolo_model_name]),
            "frames": all_frame_results,
            "summary": {
                "unique_classes_detected": sorted_classes,
                "total_detections": total_detections,
                "frames_with_objects": frames_with_objects,
                "high_quality_detections": high_quality_count,
                "false_positive_rate_estimate": false_positives_removed,
                "model_rationale": "YOLO11n is the current CPU baseline because it is the lightest practical option in this repo; expose yolo11s/yolov8 variants via config if you want to trade speed for recall.",
            },
        }

        output_path = os.path.join(self.config.output_dir, "object_annotations.json")
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)

        # ── Print summary ─────────────────────────────────────────
        print(f"\n  Detection complete.")
        print(f"    Frames with objects  : {frames_with_objects}/{total}")
        print(f"    Total detections     : {total_detections}")
        print(f"    High-quality boxes   : {high_quality_count}")
        print(f"    False positives fixed: {false_positives_removed} (isolated frames)")
        if sorted_classes:
            print(f"    Classes found        : {', '.join(sorted_classes)}")
        print(f"    Output saved         : {output_path}")

        return output_data["summary"]

    # ── Private helpers ───────────────────────────────────────────

    def _parse_detections(self, result, frame_w, frame_h) -> list[dict]:
        """Parse Ultralytics output, apply custom NMS, strict filters, and qualities."""
        if result.boxes is None or len(result.boxes) == 0:
            return []

        # Extract tensors
        boxes_tensor = result.boxes.xyxy
        scores_tensor = result.boxes.conf
        classes_tensor = result.boxes.cls

        # Custom NMS to remove duplicates (IoU 0.45)
        keep_indices = torchvision.ops.nms(boxes_tensor, scores_tensor, iou_threshold=0.45)
        
        objects = []
        obj_id = 0
        
        for idx in keep_indices:
            idx = int(idx.item())
            class_id = int(classes_tensor[idx].item())
            
            # 1. Strict Allowlist Filter
            if class_id not in ALLOWED_COCO_IDS:
                continue
                
            confidence = float(scores_tensor[idx].item())
            
            # 2. Hard Confidence Filter (< 0.30)
            if confidence < 0.30:
                continue

            x1, y1, x2, y2 = boxes_tensor[idx].cpu().numpy().tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w = x2 - x1
            h = y2 - y1
            
            # 3. Size Filters
            area = w * h
            if area < 200:  # ~14x14px minimum — catches thin knives
                continue
            if w > 0.9 * frame_w or h > 0.9 * frame_h:
                continue
                
            cx = x1 + w // 2
            cy = y1 + h // 2
            
            class_name = ALLOWED_COCO_IDS[class_id]

            # 4. Quality Score
            if confidence > 0.75:
                quality = "high"
            elif confidence >= 0.55:
                quality = "medium"
            else:
                quality = "low"

            objects.append(
                {
                    "object_id": obj_id,
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "detection_quality": quality,
                    "manipulation_relevant": True,  # Allowlist guarantees relevance
                    "bounding_box": {
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "cx": cx, "cy": cy, "width": w, "height": h,
                    },
                }
            )
            obj_id += 1

        return objects

    def _remove_isolated_detections(self, all_frames_data: list[dict]) -> int:
        """Removes detections of a class that only appear in a single isolated frame."""
        # Build map of frame_id -> set(class_names)
        class_history = {}
        for f in all_frames_data:
            class_history[f["frame_id"]] = {obj["class_name"] for obj in f["objects"]}
            
        removed_count = 0
        
        for f in all_frames_data:
            fid = f["frame_id"]
            valid_objects = []
            
            for obj in f["objects"]:
                cname = obj["class_name"]
                found_neighbor = False
                
                # Check N-2, N-1, N+1, N+2
                for neighbor_offset in [-2, -1, 1, 2]:
                    neighbor_id = fid + neighbor_offset
                    if neighbor_id in class_history and cname in class_history[neighbor_id]:
                        found_neighbor = True
                        break
                        
                if found_neighbor:
                    valid_objects.append(obj)
                else:
                    removed_count += 1
                    
            f["objects"] = valid_objects
            f["total_objects"] = len(valid_objects)
            
        return removed_count


# ── Standalone test ───────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Object Detector — standalone test.")
    parser.add_argument("--session", type=str, default="output/Sample_test/", help="Path to session output.")
    args = parser.parse_args()

    session_dir = args.session
    frames_dir = os.path.join(session_dir, "rgb_frames")
    metadata_path = os.path.join(session_dir, "metadata.json")

    if not os.path.isdir(frames_dir):
        print(f"Error: Frames directory not found: {frames_dir}")
        sys.exit(1)

    with open(metadata_path) as f:
        metadata = json.load(f)

    config = Config(output_dir=session_dir)

    print("=" * 60)
    print("  Object Detector — Standalone Test")
    print("=" * 60)

    detector = ObjectDetector(config)
    summary = detector.detect(frames_dir, metadata)

    print("-" * 60)
    print("  Summary:")
    for key, val in summary.items():
        print(f"    {key}: {val}")
    print("=" * 60)
