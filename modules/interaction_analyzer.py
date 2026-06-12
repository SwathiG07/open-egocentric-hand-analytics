import argparse
import json
import math
import os
import sys
from collections import Counter
import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import Config
from modules.live_stream import emit_live_frame, emit_live_metric, emit_live_annotation

FINGERTIP_IDS = {4, 8, 12, 16, 20}
EGOCENTRIC_IGNORE_CLASSES = {"person"}
MAX_OBJECT_AREA_RATIO = 0.50

# Colors for visualization
COLORS = {
    "holding": (0, 230, 0),
    "touching": (0, 180, 255),
    "near": (255, 180, 80),
    "none": (100, 100, 100),
    "no_object_detected": (100, 100, 100),
}


class InteractionAnalyzer:
    """Analyzes hand-object interactions using pure geometric rules."""

    def __init__(self, config: Config, debug_mode: bool = False):
        self.config = config
        self.debug_mode = debug_mode
        self.debug_data = []
        self.failure_reasons = Counter()

    def _norm_to_pixel(self, x_norm, y_norm, frame_w, frame_h):
        """Convert normalized (0-1) coordinates to pixel coordinates."""
        return (x_norm * frame_w, y_norm * frame_h)

    @staticmethod
    def _select_primary_interaction(interactions):
        """Pick the strongest interaction so the dashboard can surface it consistently."""
        priority = {"holding": 3, "touching": 2, "near": 1, "no_object_detected": 0, "none": 0}
        best = None
        best_key = (-1, -1.0)
        for interaction in interactions:
            key = (
                priority.get(interaction.get("interaction_type", "none"), 0),
                float(interaction.get("confidence", 0.0)),
            )
            if key > best_key:
                best_key = key
                best = interaction
        return best

    def analyze(self, hand_keypoints_path: str, object_annotations_path: str, metadata: dict) -> dict:
        frame_w = metadata.get("width", 1920)
        frame_h = metadata.get("height", 1080)
        fps = metadata.get("fps", 30.0)
        frame_area = frame_w * frame_h

        with open(hand_keypoints_path) as f:
            hand_data = json.load(f)
        with open(object_annotations_path) as f:
            object_data = json.load(f)

        # 4. FIX THE FRAME MATCHING: Load as dict mapped by frame_id
        hand_by_frame = {fr["frame_id"]: fr for fr in hand_data["frames"]}
        obj_by_frame = {fr["frame_id"]: fr for fr in object_data["frames"]}

        all_frame_ids = sorted(set(hand_by_frame.keys()) | set(obj_by_frame.keys()))
        total = len(all_frame_ids)

        rgb_frames_dir = os.path.join(self.config.output_dir, "rgb_frames")
        video_writer = None
        if self.debug_mode:
            out_mp4 = os.path.join(self.config.output_dir, "interaction_preview.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(out_mp4, fourcc, fps, (frame_w, frame_h))
            print(f"  Debug mode enabled. Generating {out_mp4}")

        result_frames = []
        interaction_counter = Counter()
        objects_interacted = set()
        total_interaction_frames = 0
        skipped_self_body = 0
        skipped_too_large = 0
        preview_stride = max(1, int(getattr(self.config, "live_preview_stride", 12)))

        print(f"  Analyzing interactions across {total} frames...")

        for frame_id in tqdm(all_frame_ids, desc="  Analyzing", unit="frame", dynamic_ncols=True):
            h_frame = hand_by_frame.get(frame_id, {"hands": []})
            o_frame = obj_by_frame.get(frame_id, {"objects": []})
            timestamp_ms = h_frame.get("timestamp_ms", o_frame.get("timestamp_ms", 0.0))

            hands = h_frame.get("hands", [])
            objects = o_frame.get("objects", [])
            interactions = []
            active_manipulations = []

            debug_frame_info = {
                "frame_id": frame_id,
                "timestamp_ms": timestamp_ms,
                "pairs": []
            }

            frame_img = None
            if self.debug_mode:
                img_path = os.path.join(rgb_frames_dir, f"frame_{frame_id:05d}.jpg")
                if os.path.exists(img_path):
                    frame_img = cv2.imread(img_path)
                else:
                    frame_img = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

            # 6. ADD FALLBACK "near_hand" DETECTION
            if hands and not objects:
                for hand in hands:
                    hand_id = hand["hand_id"]
                    desc = f"{hand_id} hand free"
                    interactions.append({
                        "hand_id": hand_id,
                        "object_class": "none",
                        "object_id": -1,
                        "interaction_type": "no_object_detected",
                        "confidence": 0.0,
                        "description": desc
                    })
                    if self.debug_mode and frame_img is not None:
                        hand_bbox = hand["bounding_box"]
                        cv2.rectangle(frame_img, (hand_bbox["x1"], hand_bbox["y1"]), (hand_bbox["x2"], hand_bbox["y2"]), (100, 100, 100), 2)
                        cv2.putText(frame_img, desc, (hand_bbox["x1"], hand_bbox["y1"] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1, cv2.LINE_AA)

            for hand in hands:
                hand_id = hand["hand_id"]
                hand_bbox = hand["bounding_box"]
                
                # 1. FIX COORDINATE MISMATCH: Convert normalized keypoints to pixels
                fingertips = []
                for kp in hand["keypoints_2d"]:
                    if kp["id"] in FINGERTIP_IDS:
                        px_x, px_y = self._norm_to_pixel(kp["x"], kp["y"], frame_w, frame_h)
                        fingertips.append((px_x, px_y))

                hand_cx = (hand_bbox["x1"] + hand_bbox["x2"]) / 2.0
                hand_cy = (hand_bbox["y1"] + hand_bbox["y2"]) / 2.0
                
                if self.debug_mode and frame_img is not None:
                    cv2.rectangle(frame_img, (hand_bbox["x1"], hand_bbox["y1"]), (hand_bbox["x2"], hand_bbox["y2"]), (255, 200, 60), 2)
                    for (tx, ty) in fingertips:
                        cv2.circle(frame_img, (int(tx), int(ty)), 5, (255, 255, 255), -1)

                hand_has_interaction = False

                for obj in objects:
                    obj_bbox = obj["bounding_box"]
                    obj_class = obj["class_name"]
                    obj_id = obj["object_id"]

                    if obj_class in EGOCENTRIC_IGNORE_CLASSES:
                        if hand_id == hands[0]["hand_id"]: skipped_self_body += 1
                        continue

                    obj_w = obj_bbox.get("width", obj_bbox["x2"] - obj_bbox["x1"])
                    obj_h = obj_bbox.get("height", obj_bbox["y2"] - obj_bbox["y1"])
                    obj_area = obj_w * obj_h

                    if obj_area / frame_area > MAX_OBJECT_AREA_RATIO:
                        if hand_id == hands[0]["hand_id"]: skipped_too_large += 1
                        continue

                    if self.debug_mode and frame_img is not None and hand_id == hands[0]["hand_id"]:
                        cv2.rectangle(frame_img, (obj_bbox["x1"], obj_bbox["y1"]), (obj_bbox["x2"], obj_bbox["y2"]), (200, 200, 200), 1)

                    # Compute metrics
                    iou, io_hand, io_obj = self._compute_overlaps(hand_bbox, obj_bbox)
                    
                    expanded_obj_bbox = {
                        "x1": obj_bbox["x1"] - 25,
                        "y1": obj_bbox["y1"] - 25,
                        "x2": obj_bbox["x2"] + 25,
                        "y2": obj_bbox["y2"] + 25
                    }
                    fingertips_inside_expanded = sum(1 for pt in fingertips if self._point_in_box(pt, expanded_obj_bbox))
                    
                    min_dist = min((self._distance_point_to_box(pt, obj_bbox) for pt in fingertips), default=9999.0)
                    
                    obj_cx = obj_bbox.get("cx", (obj_bbox["x1"] + obj_bbox["x2"]) / 2.0)
                    obj_cy = obj_bbox.get("cy", (obj_bbox["y1"] + obj_bbox["y2"]) / 2.0)
                    center_dist = math.hypot(hand_cx - obj_cx, hand_cy - obj_cy)

                    # 3. RELAX THE INTERACTION THRESHOLDS
                    interaction_type = "none"
                    if iou > 0.15 or fingertips_inside_expanded >= 2:
                        interaction_type = "holding"
                    elif min_dist <= 50:
                        interaction_type = "touching"
                    elif center_dist <= 150:
                        interaction_type = "near"

                    if interaction_type == "none":
                        self.failure_reasons["did not meet thresholds"] += 1
                    else:
                        hand_has_interaction = True
                        confidence = 1.0 if interaction_type == "holding" else 0.8
                        # 7. FIX description FIELD
                        desc = f"{hand_id} hand {interaction_type} {obj_class}"
                        interactions.append({
                            "hand_id": hand_id,
                            "object_class": obj_class,
                            "object_id": obj_id,
                            "interaction_type": interaction_type,
                            "confidence": round(confidence, 4),
                            "iou": round(iou, 4),
                            "fingertips_inside_expanded": fingertips_inside_expanded,
                            "fingertips_inside_object": fingertips_inside_expanded,
                            "distance_px": round(min_dist, 2),
                            "description": desc,
                        })
                        interaction_counter[interaction_type] += 1
                        objects_interacted.add(obj_class)
                        if interaction_type in ("holding", "touching"):
                            active_manipulations.append(desc)

                    debug_pair = {
                        "hand_id": hand_id,
                        "object_class": obj_class,
                        "iou": round(iou, 4),
                        "center_dist": round(center_dist, 2),
                        "min_tip_dist": round(min_dist, 2),
                        "tips_inside_expanded": fingertips_inside_expanded,
                        "interaction_type": interaction_type
                    }
                    debug_frame_info["pairs"].append(debug_pair)

                    if self.debug_mode and frame_img is not None:
                        color = COLORS.get(interaction_type, COLORS["none"])
                        if interaction_type != "none":
                            cv2.rectangle(frame_img, (obj_bbox["x1"], obj_bbox["y1"]), (obj_bbox["x2"], obj_bbox["y2"]), color, 3)
                            cv2.line(frame_img, (int(hand_cx), int(hand_cy)), (int(obj_cx), int(obj_cy)), color, 2, cv2.LINE_AA)
                            
                            text_y = obj_bbox["y1"] - 10 if hand_id == "left" else obj_bbox["y2"] + 20
                            info_str = f"{interaction_type.upper()} | IoU:{iou:.2f} Tips:{fingertips_inside_expanded} Dist:{min_dist:.0f}"
                            cv2.putText(frame_img, info_str, (obj_bbox["x1"], text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

                # Fallback if hand had no valid interactions with any objects
                if not hand_has_interaction and objects:
                    desc = f"{hand_id} hand free"
                    interactions.append({
                        "hand_id": hand_id,
                        "object_class": "none",
                        "object_id": -1,
                        "interaction_type": "none",
                        "confidence": 0.0,
                        "description": desc
                    })

            if any(i["interaction_type"] not in ("none", "no_object_detected") for i in interactions):
                total_interaction_frames += 1

            primary_interaction = self._select_primary_interaction(interactions)

            # 5. ALWAYS OUTPUT SOMETHING per frame
            result_frames.append({
                "frame_id": frame_id,
                "timestamp_ms": timestamp_ms,
                "interactions": interactions,
                "active_manipulations": active_manipulations,
                "primary_interaction": primary_interaction,
            })

            if frame_id % preview_stride == 0 or frame_id == all_frame_ids[-1]:
                preview = frame_img
                if preview is None:
                    img_path = os.path.join(rgb_frames_dir, f"frame_{frame_id:05d}.jpg")
                    if os.path.exists(img_path):
                        preview = cv2.imread(img_path)
                if preview is not None:
                    if primary_interaction and primary_interaction.get("interaction_type") not in ("none", "no_object_detected"):
                        p = primary_interaction
                        obj = next((o for o in objects if o.get("object_id") == p.get("object_id")), None)
                        if obj:
                            bbox = obj["bounding_box"]
                            color = COLORS.get(p.get("interaction_type"), COLORS["near"])
                            cv2.rectangle(preview, (bbox["x1"], bbox["y1"]), (bbox["x2"], bbox["y2"]), color, 3)
                            cv2.putText(
                                preview,
                                p.get("description", "interaction"),
                                (bbox["x1"], max(20, bbox["y1"] - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                color,
                                2,
                            )
                    emit_live_frame(
                        "Interaction Analyzer",
                        preview,
                        caption=f"Interaction analysis frame {frame_id + 1}/{total}",
                        frame_id=frame_id,
                        progress=(frame_id + 1) / max(1, total),
                    )
                    if primary_interaction and primary_interaction.get("interaction_type") not in ("none", "no_object_detected"):
                        emit_live_metric(
                            "Interaction Analyzer",
                            "interactions",
                            {
                                "interaction_count": len([i for i in interactions if i.get("interaction_type") not in ("none", "no_object_detected")]),
                                "primary_interaction": primary_interaction.get("interaction_type"),
                                "object": primary_interaction.get("object_class"),
                                "hand": primary_interaction.get("hand_id"),
                                "active_interactions": [
                                    {
                                        "hand": i.get("hand_id", "unknown").upper(),
                                        "action": i.get("interaction_type", ""),
                                        "object": i.get("object_class", "unknown"),
                                        "conf": i.get("confidence", 0)
                                    } for i in interactions if i.get("interaction_type") not in ("none", "no_object_detected")
                                ]
                            },
                            frame_id=frame_id,
                            timestamp_ms=timestamp_ms,
                        )
                        emit_live_annotation(
                            "Interaction Analyzer",
                            f"{primary_interaction.get('hand_id', '?').upper()} hand {primary_interaction.get('interaction_type', 'near')} {primary_interaction.get('object_class', '?')}",
                            frame_id=frame_id,
                            timestamp_ms=timestamp_ms,
                            level="warning",
                            extra={
                                "hand": primary_interaction.get("hand_id", ""),
                                "object": primary_interaction.get("object_class", ""),
                                "interaction": primary_interaction.get("interaction_type", ""),
                                "confidence": primary_interaction.get("confidence", 0),
                                "annotation_type": "interaction",
                            },
                        )

            if self.debug_mode:
                self.debug_data.append(debug_frame_info)
                if video_writer and frame_img is not None:
                    video_writer.write(frame_img)

        if video_writer:
            video_writer.release()

        if self.debug_mode:
            debug_path = os.path.join(self.config.output_dir, "interaction_debug.json")
            with open(debug_path, "w") as f:
                json.dump(self.debug_data, f, indent=2)
            print(f"  Saved debug data to {debug_path}")

        most_common = interaction_counter.most_common(1)
        most_common_type = most_common[0][0] if most_common else "none"

        summary = {
            "most_common_interaction": most_common_type,
            "interaction_counts": dict(interaction_counter),
            "objects_interacted_with": sorted(objects_interacted),
            "total_interaction_frames": total_interaction_frames,
        }

        output_path = os.path.join(self.config.output_dir, "hand_object_interactions.json")
        output = {
            "total_frames": total,
            "resolution": {"width": frame_w, "height": frame_h},
            "frames": result_frames,
            "summary": summary,
            "output_path": output_path,
        }
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)

        return output

    # 2. FIX THE IoU CALCULATION
    @staticmethod
    def _compute_overlaps(box1, box2):
        ix1 = max(box1["x1"], box2["x1"])
        iy1 = max(box1["y1"], box2["y1"])
        ix2 = min(box1["x2"], box2["x2"])
        iy2 = min(box1["y2"], box2["y2"])
        
        area1 = max(1.0, (box1["x2"] - box1["x1"]) * (box1["y2"] - box1["y1"]))
        area2 = max(1.0, (box2["x2"] - box2["x1"]) * (box2["y2"] - box2["y1"]))
        
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0, 0.0, 0.0
            
        intersection = (ix2 - ix1) * (iy2 - iy1)
        iou = intersection / (area1 + area2 - intersection + 1e-6)
        io_1 = intersection / area1
        io_2 = intersection / area2
        
        return iou, io_1, io_2

    @staticmethod
    def _point_in_box(point, box, margin=0):
        x, y = point
        return (box["x1"] - margin) <= x <= (box["x2"] + margin) and (box["y1"] - margin) <= y <= (box["y2"] + margin)

    @staticmethod
    def _distance_point_to_box(point, box):
        x, y = point
        cx = max(box["x1"], min(x, box["x2"]))
        cy = max(box["y1"], min(y, box["y2"]))
        return math.hypot(x - cx, y - cy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interaction Analyzer")
    parser.add_argument("--session", type=str, default="output/Sample_test/", help="Session output directory.")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (generates video & debug JSON).")
    args = parser.parse_args()

    session_dir = args.session
    hand_kp_path = os.path.join(session_dir, "hand_keypoints_2d.json")
    obj_ann_path = os.path.join(session_dir, "object_annotations.json")
    metadata_path = os.path.join(session_dir, "metadata.json")

    for label, path in [("Hand keypoints", hand_kp_path), ("Object annotations", obj_ann_path), ("Metadata", metadata_path)]:
        if not os.path.isfile(path):
            print(f"Error: {label} not found: {path}")
            sys.exit(1)

    with open(metadata_path) as f:
        metadata = json.load(f)

    config = Config(output_dir=session_dir)
    analyzer = InteractionAnalyzer(config, debug_mode=args.debug)
    analyzer.analyze(hand_kp_path, obj_ann_path, metadata)
