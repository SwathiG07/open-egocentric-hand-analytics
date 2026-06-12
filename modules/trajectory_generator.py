import argparse
import json
import math
import os
import sys

import numpy as np
from scipy.signal import savgol_filter
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config

class TrajectoryGenerator:
    """Tracks and smooths trajectories for hands and objects across video frames."""

    def __init__(self, config: Config):
        self.config = config

    def generate(self, hand_keypoints_path: str, object_annotations_path: str, metadata: dict):
        print("  Loading tracking data for trajectory generation...")
        with open(hand_keypoints_path, "r") as f:
            hand_data = json.load(f)
        with open(object_annotations_path, "r") as f:
            object_data = json.load(f)

        frame_w = metadata.get("width", 1920)
        frame_h = metadata.get("height", 1080)
        
        # Determine total frames
        total_frames = max(
            hand_data.get("total_frames", 0),
            object_data.get("total_frames", 0)
        )
        if total_frames == 0:
            print("  Warning: No frames found in tracking data.")
            return None

        # 1. Parse Hand Trajectories (Wrist: id=0)
        hands_obs = {"left": {}, "right": {}}
        for frame in hand_data.get("frames", []):
            fid = frame["frame_id"]
            ts = frame.get("timestamp_ms", 0.0)
            for hand in frame.get("hands", []):
                hid = hand.get("hand_id")
                if hid not in hands_obs:
                    continue
                
                # Find wrist keypoint
                wrist = None
                for kp in hand.get("keypoints_2d", []):
                    if kp["id"] == 0:
                        wrist = kp
                        break
                
                if wrist:
                    hands_obs[hid][fid] = {
                        "frame_id": fid,
                        "timestamp_ms": ts,
                        "x": wrist["x"], # Already normalized
                        "y": wrist["y"]
                    }

        # 2. Parse Object Trajectories
        objects_obs = {}
        for frame in object_data.get("frames", []):
            fid = frame["frame_id"]
            ts = frame.get("timestamp_ms", 0.0)
            
            # Group by class, take highest confidence
            class_best = {}
            for obj in frame.get("objects", []):
                cls = obj["class_name"]
                conf = obj["confidence"]
                if cls not in class_best or conf > class_best[cls]["confidence"]:
                    class_best[cls] = obj
                    
            for cls, obj in class_best.items():
                if cls not in objects_obs:
                    objects_obs[cls] = {}
                
                bbox = obj["bounding_box"]
                cx = bbox.get("cx", (bbox["x1"] + bbox["x2"]) / 2.0)
                cy = bbox.get("cy", (bbox["y1"] + bbox["y2"]) / 2.0)
                
                objects_obs[cls][fid] = {
                    "frame_id": fid,
                    "timestamp_ms": ts,
                    "x": cx / frame_w, # Normalize to 0-1
                    "y": cy / frame_h
                }

        # 3. Process Entities (Segmentation, Interpolation, Smoothing)
        def _process_entity(obs_dict, total_frames):
            if not obs_dict:
                return {
                    "total_points": 0,
                    "occluded_frames": list(range(total_frames)),
                    "segments": []
                }
                
            raw_obs = sorted(obs_dict.values(), key=lambda o: o["frame_id"])
            observed_fids = {o["frame_id"] for o in raw_obs}
            occluded_frames = [f for f in range(total_frames) if f not in observed_fids]
            
            # Segment splitting (gap > 5 frames = split)
            raw_segments = []
            current_seg = [raw_obs[0]]
            
            for i in range(1, len(raw_obs)):
                curr = raw_obs[i]
                prev = raw_obs[i-1]
                gap = curr["frame_id"] - prev["frame_id"]
                
                if gap > 6: # missing 5 frames means gap is 6
                    raw_segments.append(current_seg)
                    current_seg = [curr]
                else:
                    current_seg.append(curr)
            raw_segments.append(current_seg)
            
            final_segments = []
            total_points = 0
            
            for seg_id, seg_raw in enumerate(raw_segments):
                # Linear interpolation for gaps <= 5
                filled_points = []
                for i in range(len(seg_raw) - 1):
                    curr = seg_raw[i]
                    nxt = seg_raw[i+1]
                    filled_points.append(curr)
                    
                    gap = nxt["frame_id"] - curr["frame_id"]
                    if gap > 1:
                        for step in range(1, gap):
                            alpha = step / gap
                            filled_points.append({
                                "frame_id": curr["frame_id"] + step,
                                "timestamp_ms": curr["timestamp_ms"] * (1 - alpha) + nxt["timestamp_ms"] * alpha,
                                "x": curr["x"] * (1 - alpha) + nxt["x"] * alpha,
                                "y": curr["y"] * (1 - alpha) + nxt["y"] * alpha,
                            })
                filled_points.append(seg_raw[-1])
                total_points += len(filled_points)
                
                # Savitzky-Golay Smoothing
                window = min(11, len(filled_points))
                if window % 2 == 0:
                    window -= 1
                
                x_arr = np.array([pt["x"] for pt in filled_points])
                y_arr = np.array([pt["y"] for pt in filled_points])
                
                if window >= 3:
                    poly = min(2, window - 1)
                    x_smooth = savgol_filter(x_arr, window_length=window, polyorder=poly)
                    y_smooth = savgol_filter(y_arr, window_length=window, polyorder=poly)
                else:
                    x_smooth = x_arr
                    y_smooth = y_arr
                    
                points_smoothed = []
                for pt, sx, sy in zip(filled_points, x_smooth, y_smooth):
                    points_smoothed.append({
                        "frame_id": pt["frame_id"],
                        "x": round(float(sx), 4),
                        "y": round(float(sy), 4)
                    })
                    
                # Format raw points
                points_raw_clean = []
                for r in seg_raw:
                    points_raw_clean.append({
                        "frame_id": r["frame_id"],
                        "x": round(r["x"], 4),
                        "y": round(r["y"], 4),
                        "timestamp_ms": round(r["timestamp_ms"], 2)
                    })
                    
                # Statistics
                total_dist = 0.0
                max_speed = 0.0
                for i in range(1, len(filled_points)):
                    dx = filled_points[i]["x"] - filled_points[i-1]["x"]
                    dy = filled_points[i]["y"] - filled_points[i-1]["y"]
                    dist = math.hypot(dx, dy)
                    total_dist += dist
                    max_speed = max(max_speed, dist)
                    
                dx_tot = filled_points[-1]["x"] - filled_points[0]["x"]
                dy_tot = filled_points[-1]["y"] - filled_points[0]["y"]
                disp = math.hypot(dx_tot, dy_tot)
                
                fc = len(filled_points)
                avg_speed = total_dist / fc if fc > 0 else 0.0
                
                final_segments.append({
                    "segment_id": seg_id,
                    "start_frame": filled_points[0]["frame_id"],
                    "end_frame": filled_points[-1]["frame_id"],
                    "points_raw": points_raw_clean,
                    "points_smoothed": points_smoothed,
                    "total_distance_normalized": round(total_dist, 4),
                    "displacement_normalized": round(disp, 4),
                    "avg_speed": round(avg_speed, 4),
                    "max_speed": round(max_speed, 4)
                })
                
            return {
                "total_points": total_points,
                "occluded_frames": occluded_frames,
                "segments": final_segments
            }

        print("  Processing hand trajectories...")
        hands_output = {
            "left": _process_entity(hands_obs["left"], total_frames),
            "right": _process_entity(hands_obs["right"], total_frames)
        }
        
        print("  Processing object trajectories...")
        objects_output = {}
        for cls, obs_dict in tqdm(objects_obs.items(), desc="  Objects", unit="cls", dynamic_ncols=True):
            objects_output[cls] = _process_entity(obs_dict, total_frames)
            
        output = {
            "total_frames": total_frames,
            "hands": hands_output,
            "objects": objects_output
        }
        
        out_path = os.path.join(self.config.output_dir, "trajectories.json")
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
            
        print(f"  Trajectory generation complete. Saved to {out_path}")
        return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trajectory Generator")
    parser.add_argument("--session", type=str, default="output/Sample_test/", help="Session output directory.")
    args = parser.parse_args()
    
    session_dir = args.session
    hand_kp_path = os.path.join(session_dir, "hand_keypoints_2d.json")
    obj_ann_path = os.path.join(session_dir, "object_annotations.json")
    metadata_path = os.path.join(session_dir, "metadata.json")
    
    for label, path in [("Hand keypoints", hand_kp_path), ("Object annotations", obj_ann_path), ("Metadata", metadata_path)]:
        if not os.path.isfile(path):
            print(f"Error: {label} not found: {path}")
            sys.exit(1)
            
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
        
    config = Config(output_dir=session_dir)
    
    print("=" * 60)
    print("  Trajectory Generator — Standalone Test")
    print("=" * 60)
    
    generator = TrajectoryGenerator(config)
    generator.generate(hand_kp_path, obj_ann_path, metadata)
