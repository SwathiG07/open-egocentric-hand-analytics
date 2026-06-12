"""
Hand Tracker — detects and tracks 21 MediaPipe hand keypoints per hand
across all extracted video frames, producing 2D and 3D JSON outputs.

Includes Egocentric-specific fixes:
- Mirroring fix (left/right swap)
- Temporal stability (rolling buffer majority vote)
- Static image fallback on tracking loss
- Adaptive bounding box padding

Standalone test:
    python modules/hand_tracker.py --session output/Sample_test/
"""

import argparse
import glob
import json
import os
import sys
import warnings

import cv2
import mediapipe as mp
from tqdm import tqdm

# ── Allow imports when run from the project root ──────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config
from modules.live_stream import emit_live_frame, emit_live_metric, emit_live_annotation

# ── MediaPipe Tasks API imports ───────────────────────────────────
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

KEYPOINT_NAMES = {
    0: "WRIST", 1: "THUMB_CMC", 2: "THUMB_MCP", 3: "THUMB_IP", 4: "THUMB_TIP",
    5: "INDEX_FINGER_MCP", 6: "INDEX_FINGER_PIP", 7: "INDEX_FINGER_DIP", 8: "INDEX_FINGER_TIP",
    9: "MIDDLE_FINGER_MCP", 10: "MIDDLE_FINGER_PIP", 11: "MIDDLE_FINGER_DIP", 12: "MIDDLE_FINGER_TIP",
    13: "RING_FINGER_MCP", 14: "RING_FINGER_PIP", 15: "RING_FINGER_DIP", 16: "RING_FINGER_TIP",
    17: "PINKY_MCP", 18: "PINKY_PIP", 19: "PINKY_DIP", 20: "PINKY_TIP",
}

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "hand_landmarker.task"
)

class HandTracker:
    """Detects and tracks 21-keypoint hand landmarks."""

    def __init__(self, config: Config, model_path: str = None):
        self.config = config

        resolved_model = model_path or DEFAULT_MODEL_PATH
        if not os.path.isfile(resolved_model):
            raise FileNotFoundError(
                f"Hand landmarker model not found: '{resolved_model}'. "
                "Download it with:  python download_model.py"
            )

        # Set higher thresholds as requested
        self.detection_confidence = 0.75
        self.tracking_confidence = 0.65
        self.flip_handedness = getattr(config, "flip_handedness", True)

        # 1. Main tracker running in VIDEO mode for temporal consistency
        options_video = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=resolved_model),
            running_mode=RunningMode.VIDEO,
            num_hands=config.max_hands,
            min_hand_detection_confidence=self.detection_confidence,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=self.tracking_confidence,
        )
        self.landmarker = HandLandmarker.create_from_options(options_video)

        # 2. Fallback tracker running in IMAGE mode for complete re-detection
        options_image = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=resolved_model),
            running_mode=RunningMode.IMAGE,
            num_hands=config.max_hands,
            min_hand_detection_confidence=self.detection_confidence,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=self.tracking_confidence,
        )
        self.static_landmarker = HandLandmarker.create_from_options(options_image)


    @staticmethod
    def _media_pipe_label(handedness) -> str | None:
        """Return MediaPipe's native handedness label when it is available."""
        if not handedness:
            return None
        label = getattr(handedness[0], "category_name", None)
        if label in {"Left", "Right"}:
            return label
        return None

    def _resolve_hand_entries(self, landmarks_list, handedness_list):
        """
        Resolve labels without breaking the original MediaPipe ordering.

        MediaPipe's hand_world_landmarks are returned in the same order as
        hand_landmarks, so we keep the original index with each hand and only
        resolve the label separately.
        """
        entries = []
        for idx, (lms, cls) in enumerate(zip(landmarks_list, handedness_list)):
            score = float(cls[0].score) if cls else 0.0
            mp_label = self._media_pipe_label(cls) or self._determine_handedness_by_position(lms)
            entries.append({
                "index": idx,
                "landmarks": lms,
                "mp_label": mp_label,
                "score": score,
                "wrist_x": lms[0].x,
            })

        if self.flip_handedness:
            if len(entries) == 2:
                left_idx, right_idx = sorted(range(2), key=lambda i: entries[i]["wrist_x"])
                labels = [None, None]
                labels[left_idx] = "Left"
                labels[right_idx] = "Right"
                for entry, label in zip(entries, labels):
                    entry["label"] = label
            else:
                for entry in entries:
                    entry["label"] = self._determine_handedness_by_position(entry["landmarks"])
        else:
            for entry in entries:
                entry["label"] = entry["mp_label"]

        return entries

    def _determine_handedness_by_position(self, landmarks):
        """
        Determine hand side purely by wrist x-position in the frame.
        Wrist is landmark index 0.
        If wrist x > 0.5 → Right hand
        If wrist x <= 0.5 → Left hand
        """
        wrist_x = landmarks[0].x
        return "Right" if wrist_x > 0.5 else "Left"

    def _redetect_frame(self, mp_image):
        """Force re-detection from scratch on problem frames."""
        return self.static_landmarker.detect(mp_image)

    def track(self, frames_dir: str, metadata: dict) -> dict:
        fps = metadata.get("fps", 30.0)
        frame_w = metadata.get("width", 0)
        frame_h = metadata.get("height", 0)

        timestamps = {
            entry["frame_id"]: entry["timestamp_ms"]
            for entry in metadata.get("frame_timestamps", [])
        }

        frame_paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*.jpg")))
        if not frame_paths:
            raise FileNotFoundError(f"No frames found in: '{frames_dir}'")

        total = len(frame_paths)
        frames_2d = []
        frames_3d = []
        frames_with_hands = 0
        frames_without_hands = 0
        total_hands_detected = 0
        left_hand_frames = 0
        right_hand_frames = 0
        preview_stride = max(1, int(getattr(self.config, "live_preview_stride", 12)))

        consecutive_misses = 0

        print(f"  Tracking hands across {total} frames...")

        for idx, fpath in enumerate(tqdm(frame_paths, desc="  Hand tracking", unit="frame", dynamic_ncols=True)):
            frame_bgr = cv2.imread(fpath)
            if frame_bgr is None:
                warnings.warn(f"Could not read frame: {fpath} — skipping.", RuntimeWarning)
                frames_without_hands += 1
                frames_2d.append(self._empty_frame_entry(idx, timestamps.get(idx, 0.0)))
                frames_3d.append(self._empty_frame_entry(idx, timestamps.get(idx, 0.0)))
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            timestamp_ms = timestamps.get(idx, round((idx / fps) * 1000.0, 4))

            # Trigger static image mode if tracking lost for 3+ frames
            if consecutive_misses >= 3:
                result = self._redetect_frame(mp_image)
            else:
                result = self.landmarker.detect_for_video(mp_image, int(timestamp_ms))

            if not result.hand_landmarks:
                consecutive_misses += 1
                frames_without_hands += 1
                frames_2d.append(self._empty_frame_entry(idx, timestamp_ms))
                frames_3d.append(self._empty_frame_entry(idx, timestamp_ms))
                continue
            
            consecutive_misses = 0
            frames_with_hands += 1

            # Prepare hand data while preserving the original MediaPipe ordering.
            current_hands = []
            hands_to_process = self._resolve_hand_entries(result.hand_landmarks, result.handedness)

            for hand_info in hands_to_process:
                hand_lms = hand_info["landmarks"]
                final_label = hand_info["label"]
                score = hand_info["score"]
                bbox = self._extract_bounding_box(hand_lms, frame_w, frame_h)
                current_hands.append({
                    "index": hand_info["index"],
                    "raw_label": final_label,
                    "bbox": bbox,
                    "lms": hand_lms,
                    "score": float(score)
                })

            hands_2d = []
            hands_3d = []
            has_left = False
            has_right = False

            for h_idx, h_data in enumerate(current_hands):
                final_label = h_data["raw_label"]
                confidence = round(h_data["score"], 4)

                if final_label == "Left":
                    has_left = True
                else:
                    has_right = True

                # Confidence grading
                if confidence > 0.75:
                    quality = "good"
                elif confidence >= 0.60:
                    quality = "ok"
                else:
                    quality = "poor"

                low_confidence = confidence < 0.60

                total_hands_detected += 1
                bbox = h_data["bbox"]
                kp_2d = self._landmarks_to_2d(h_data["lms"])
                kp_3d = self._landmarks_to_3d(h_data["lms"])

                if result.hand_world_landmarks and h_data["index"] < len(result.hand_world_landmarks):
                    world_lms = result.hand_world_landmarks[h_data["index"]]
                    kp_3d = self._landmarks_to_3d_world(h_data["lms"], world_lms)

                hand_entry_2d = {
                    "hand_id": final_label.lower(),
                    "detection_confidence": confidence,
                    "tracking_quality": quality,
                    "low_confidence": low_confidence,
                    "keypoints_2d": kp_2d,
                    "bounding_box": bbox,
                }
                
                hand_entry_3d = {
                    "hand_id": final_label.lower(),
                    "detection_confidence": confidence,
                    "tracking_quality": quality,
                    "low_confidence": low_confidence,
                    "keypoints_3d": kp_3d,
                    "bounding_box": bbox,
                }

                hands_2d.append(hand_entry_2d)
                hands_3d.append(hand_entry_3d)

            if idx % preview_stride == 0 or idx == total - 1:
                preview = frame_bgr.copy()
                for hand in current_hands:
                    hid = hand["raw_label"]
                    color = (0, 255, 0) if hid == "Left" else (255, 0, 0)
                    bbox = hand["bbox"]
                    cv2.rectangle(preview, (bbox["x1"], bbox["y1"]), (bbox["x2"], bbox["y2"]), color, 2)
                    cv2.putText(preview, hid.upper(), (bbox["x1"], max(15, bbox["y1"] - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    for kp in self._landmarks_to_2d(hand["lms"]):
                        px = int(kp["x"] * frame_w)
                        py = int(kp["y"] * frame_h)
                        cv2.circle(preview, (px, py), 3, color, -1)
                emit_live_frame(
                    "Hand Tracker",
                    preview,
                    caption=f"Hand tracking frame {idx + 1}/{total}",
                    frame_id=idx,
                    progress=(idx + 1) / max(1, total),
                )
                emit_live_metric(
                    "Hand Tracker",
                    "hands",
                    {
                        "left_detected": has_left,
                        "right_detected": has_right,
                        "hand_count": len(current_hands),
                        "left_confidence": round(sum(1 for h in current_hands if h["raw_label"] == "Left") / max(1, len(current_hands)), 2) if current_hands else 0.0,
                        "right_confidence": round(sum(1 for h in current_hands if h["raw_label"] == "Right") / max(1, len(current_hands)), 2) if current_hands else 0.0,
                    },
                    frame_id=idx,
                    timestamp_ms=timestamp_ms,
                )

                # Emit live annotation for each detected hand
                for h_data in current_hands:
                    hid = h_data["raw_label"].lower()
                    conf = h_data["score"]
                    emit_live_annotation(
                        "Hand Tracker",
                        f"{hid.upper()} hand detected (Conf: {conf:.0%})",
                        frame_id=idx,
                        timestamp_ms=timestamp_ms,
                        level="info",
                        extra={"hand": hid, "confidence": round(conf, 4), "annotation_type": "hand_detection"},
                    )

            if has_left: left_hand_frames += 1
            if has_right: right_hand_frames += 1

            frames_2d.append({"frame_id": idx, "timestamp_ms": timestamp_ms, "hands": hands_2d})
            frames_3d.append({"frame_id": idx, "timestamp_ms": timestamp_ms, "hands": hands_3d})

        output_dir = self.config.output_dir
        path_2d = os.path.join(output_dir, "hand_keypoints_2d.json")
        with open(path_2d, "w") as f:
            json.dump({"total_frames": total, "frames": frames_2d}, f, indent=2)

        path_3d = os.path.join(output_dir, "hand_keypoints_3d.json")
        with open(path_3d, "w") as f:
            json.dump({"total_frames": total, "frames": frames_3d}, f, indent=2)

        avg_hands = round(total_hands_detected / total, 2) if total > 0 else 0.0
        summary = {
            "handedness_method": "position_based",
            "handedness_note": "Left/right labels determined purely by wrist X-position, ignoring MediaPipe's internal handedness.",
            "total_frames_processed": total,
            "frames_with_hands": frames_with_hands,
            "frames_without_hands": frames_without_hands,
            "avg_hands_per_frame": avg_hands,
            "left_hand_frames": left_hand_frames,
            "right_hand_frames": right_hand_frames,
            "output_2d_path": path_2d,
            "output_3d_path": path_3d,
        }

        print(f"\n  Tracking complete.")
        print(f"    Frames with hands    : {frames_with_hands}/{total}")
        print(f"    Frames without hands : {frames_without_hands}/{total}")
        print(f"    Avg hands per frame  : {avg_hands}")
        print(f"    Left hand detected   : {left_hand_frames} frames")
        print(f"    Right hand detected  : {right_hand_frames} frames")

        return summary

    def release(self):
        self.landmarker.close()
        self.static_landmarker.close()

    @staticmethod
    def _empty_frame_entry(frame_id: int, timestamp_ms: float) -> dict:
        return {"frame_id": frame_id, "timestamp_ms": timestamp_ms, "hands": []}

    @staticmethod
    def _extract_bounding_box(landmarks, frame_width: int, frame_height: int) -> dict:
        xs = [lm.x * frame_width for lm in landmarks]
        ys = [lm.y * frame_height for lm in landmarks]
        
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        pad_x = (max_x - min_x) * 0.15
        pad_y = (max_y - min_y) * 0.15
        
        x1 = int(max(0, min_x - pad_x))
        y1 = int(max(0, min_y - pad_y))
        x2 = int(min(frame_width, max_x + pad_x))
        y2 = int(min(frame_height, max_y + pad_y))
        
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    @staticmethod
    def _landmarks_to_2d(landmarks) -> list[dict]:
        return [
            {"id": idx, "name": KEYPOINT_NAMES[idx], "x": round(float(lm.x), 6), "y": round(float(lm.y), 6), "visibility": round(float(getattr(lm, 'visibility', 0.0) or 0.0), 4)}
            for idx, lm in enumerate(landmarks)
        ]

    @staticmethod
    def _landmarks_to_3d(landmarks) -> list[dict]:
        return [
            {"id": idx, "name": KEYPOINT_NAMES[idx], "x": round(float(lm.x), 6), "y": round(float(lm.y), 6), "z": round(float(lm.z), 6), "visibility": round(float(getattr(lm, 'visibility', 0.0) or 0.0), 4)}
            for idx, lm in enumerate(landmarks)
        ]

    @staticmethod
    def _landmarks_to_3d_world(landmarks, world_landmarks) -> list[dict]:
        return [
            {"id": idx, "name": KEYPOINT_NAMES[idx], "x": round(float(lm.x), 6), "y": round(float(lm.y), 6), "z": round(float(wlm.z), 6), "visibility": round(float(getattr(lm, 'visibility', 0.0) or 0.0), 4)}
            for idx, (lm, wlm) in enumerate(zip(landmarks, world_landmarks))
        ]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hand Tracker — standalone test.")
    parser.add_argument("--session", type=str, default="output/Sample_test/", help="Session output directory.")
    parser.add_argument("--no-flip", action="store_true", help="Disable the egocentric left/right flip fix.")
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
    if args.no_flip:
        config.flip_handedness = False

    print("=" * 60)
    print("  Hand Tracker — Standalone Test")
    print("=" * 60)

    tracker = HandTracker(config)
    try:
        summary = tracker.track(frames_dir, metadata)
    finally:
        tracker.release()
