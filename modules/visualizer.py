import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config
from modules.video_writer_utils import FallbackVideoWriter, ensure_video_exists
from modules.live_stream import emit_live_frame, emit_live_annotation

CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,4),       # thumb
    (0,5), (5,6), (6,7), (7,8),       # index
    (0,9), (9,10), (10,11), (11,12),  # middle
    (0,13), (13,14), (14,15), (15,16),# ring
    (0,17), (17,18), (18,19), (19,20),# pinky
    (5,9), (9,13), (13,17)            # palm
]


def _put_text_box(frame, lines, origin=(20, 30), font_scale=0.55, thickness=1,
                  text_color=(255, 255, 255), box_color=(0, 0, 0), alpha=0.55, pad=8,
                  line_gap=7):
    """Draw a compact semi-transparent text box in the top overlay area."""
    if not lines:
        return

    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    text_w = max((w for w, _ in sizes), default=0)
    text_h = sum((h for _, h in sizes)) + line_gap * max(0, len(lines) - 1)
    box_w = text_w + pad * 2
    box_h = text_h + pad * 2

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y - pad), (x + box_w, y - pad + box_h), box_color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    cursor_y = y + 2
    for line, (w, h) in zip(lines, sizes):
        cv2.putText(frame, line, (x + pad, cursor_y + h), font, font_scale, text_color, thickness, cv2.LINE_AA)
        cursor_y += h + line_gap

class Visualizer:
    def __init__(self, config: Config):
        self.config = config

    def create_visualization(self, rgb_frames_dir, all_json_paths, output_dir, metadata, depth_maps=None):
        print("  Loading annotation data for visualization...")
        data = {}
        for name, path in all_json_paths.items():
            if os.path.exists(path):
                with open(path, "r") as f:
                    data[name] = json.load(f)
            else:
                data[name] = {}

        total_frames = metadata.get("total_frames", 0)
        fps = metadata.get("fps", 30.0)
        frame_w = metadata.get("width", 1920)
        frame_h = metadata.get("height", 1080)

        # Parse interactions
        interactions = {}
        for f in data.get("interactions", {}).get("frames", []):
            fid = f["frame_id"]
            ints = f.get("active_manipulations", [])
            if not ints:
                ints = [i.get("description", "") for i in f.get("interactions", []) if i.get("interaction_type") not in ("none", "no_object_detected")]
            interactions[fid] = ", ".join(ints)

        # Parse actions
        actions = {}
        for f in data.get("actions", {}).get("frames", []):
            actions[f["frame_id"]] = f.get("smoothed_activity", "idle").upper()

        # Parse objects
        objects = {}
        for f in data.get("objects", {}).get("frames", []):
            objects[f["frame_id"]] = f.get("objects", [])

        # Build object interaction map so we only draw boxes for active hand-object pairs.
        interaction_targets = {}
        for f in data.get("interactions", {}).get("frames", []):
            fid = f["frame_id"]
            active = set()
            for inter in f.get("interactions", []):
                if inter.get("interaction_type") not in ("none", "no_object_detected"):
                    active.add((inter.get("object_id", -1), inter.get("object_class", "none")))
            interaction_targets[fid] = active

        # Parse hands
        hands = {}
        for f in data.get("hands", {}).get("frames", []):
            hands[f["frame_id"]] = f.get("hands", [])

        # Parse trajectories (for wrist paths)
        traj_hands = {"left": {}, "right": {}}
        t_data = data.get("trajectories", {}).get("hands", {})
        for hid in ["left", "right"]:
            for seg in t_data.get(hid, {}).get("segments", []):
                for pt in seg.get("points_smoothed", []):
                    traj_hands[hid][pt["frame_id"]] = (pt["x"], pt["y"])

        frame_paths = sorted(glob.glob(os.path.join(rgb_frames_dir, "frame_*.jpg")))
        if not frame_paths:
            print("  Warning: No RGB frames found for visualization.")
            return

        # 1. Verify frame dimensions from the ACTUAL first frame to prevent silent cv2 write failures
        first_frame = cv2.imread(frame_paths[0])
        if first_frame is None:
            print("  CRITICAL ERROR: Could not read the first frame.")
            return
            
        actual_h, actual_w = first_frame.shape[:2]
        if actual_w != frame_w or actual_h != frame_h:
            print(f"  Warning: Metadata dimensions ({frame_w}x{frame_h}) don't match actual frames ({actual_w}x{actual_h}). Using actual.")
            frame_w, frame_h = actual_w, actual_h

        execution_mode = getattr(self.config, 'execution_mode', "FAST_ANALYSIS")
        save_disk = (execution_mode == "EXPORT_DATASET")
        
        if save_disk:
            viz_dir = os.path.join(output_dir, "viz_frames")
            os.makedirs(viz_dir, exist_ok=True)
        
        video_path = os.path.join(output_dir, "visualization.mp4")
        
        video_writer = None
        try:
            video_writer = FallbackVideoWriter(video_path, fps, (frame_w, frame_h))
            print("  --- VideoWriter Status ---")
            print(f"  Output Resolution : {frame_w}x{frame_h}")
            print(f"  FPS               : {fps}")
            print(f"  Status            : SUCCESS ({video_writer.backend})")
            print("  --------------------------")
        except Exception as e:
            print(f"  CRITICAL ERROR: video writer failed to open: {e}")
            fallback_rgb = os.path.join(output_dir, "rgb.mp4")
            if ensure_video_exists(video_path, fallback_source=fallback_rgb):
                print(f"  Fallback video copied from {fallback_rgb}")
                return video_path
            return
            
        # Optional: Depth video writer
        depth_writer = None
        if depth_maps is not None and len(depth_maps) > 0:
            depth_path = os.path.join(output_dir, "depth.mp4")
            try:
                depth_writer = FallbackVideoWriter(depth_path, fps, (frame_w, frame_h))
            except Exception as e:
                print(f"  Warning: depth video writer failed: {e}")

        print(f"  Rendering visualization for {len(frame_paths)} frames...")
        
        frames_written = 0
        preview_stride = max(1, int(getattr(self.config, "live_preview_stride", 12)))
        last_live_annotation = None
        try:
            for fid, path in enumerate(tqdm(frame_paths, desc="  Rendering", unit="frame", dynamic_ncols=True)):
                frame = cv2.imread(path)
                if frame is None: continue
                trajectory_layer = np.zeros_like(frame)
                timestamp_ms = metadata.get("frame_timestamps", [{}])[fid].get("timestamp_ms") if fid < len(metadata.get("frame_timestamps", [])) else None
                
                # c) OBJECT DETECTIONS
                active_objects = interaction_targets.get(fid, set())
                for obj in objects.get(fid, []):
                    obj_key = (obj.get("object_id", -1), obj.get("class_name", "none"))
                    if obj_key not in active_objects:
                        continue
                    bbox = obj["bounding_box"]
                    cls_name = obj["class_name"]
                    conf = obj["confidence"]
                    cv2.rectangle(frame, (bbox["x1"], bbox["y1"]), (bbox["x2"], bbox["y2"]), (0, 165, 255), 2)
                    cv2.putText(frame, f"{cls_name} {conf:.2f}", (bbox["x1"], max(15, bbox["y1"] - 5)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

                # a) & b) HAND KEYPOINTS & BOUNDING BOX
                for hand in hands.get(fid, []):
                    hid = hand["hand_id"]
                    color = (0, 255, 0) if hid == "left" else (255, 0, 0) # Green left, Blue right
                    
                    bbox = hand["bounding_box"]
                    cv2.rectangle(frame, (bbox["x1"], bbox["y1"]), (bbox["x2"], bbox["y2"]), color, 2)
                    hand_conf = float(hand.get("detection_confidence", 0.0))
                    cv2.putText(frame, f"{hid.upper()} {hand_conf:.2f}", (bbox["x1"], max(15, bbox["y1"] - 5)), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # keypoints
                    kps = hand.get("keypoints_2d", [])
                    kp_dict = {kp["id"]: (int(kp["x"] * frame_w), int(kp["y"] * frame_h)) for kp in kps}
                    
                    for k_id, pt in kp_dict.items():
                        cv2.circle(frame, pt, 4, color, -1)
                    
                    for conn in CONNECTIONS:
                        if conn[0] in kp_dict and conn[1] in kp_dict:
                            cv2.line(frame, kp_dict[conn[0]], kp_dict[conn[1]], color, 2)

                # f) TRAJECTORY OVERLAY (alpha blended fading line)
                for hid, color in [("left", (0, 255, 0)), ("right", (255, 0, 0))]:
                    pts = []
                    for hist_f in range(max(0, fid - 30), fid + 1):
                        if hist_f in traj_hands[hid]:
                            pts.append(traj_hands[hid][hist_f])
                    
                    if len(pts) > 1:
                        for i in range(1, len(pts)):
                            pt1 = (int(pts[i-1][0] * frame_w), int(pts[i-1][1] * frame_h))
                            pt2 = (int(pts[i][0] * frame_w), int(pts[i][1] * frame_h))
                            # Draw onto a separate layer so boxes/skeletons stay crisp.
                            cv2.line(trajectory_layer, pt1, pt2, color, thickness=3)

                # Blend only the trajectory layer to preserve annotation sharpness.
                cv2.addWeighted(frame, 1.0, trajectory_layer, 0.85, 0, frame)

                interaction_text = interactions.get(fid, "").strip()
                activity_text = actions.get(fid, "IDLE").strip()
                timestamp_sec = fid * (1000.0 / fps) / 1000.0
                timestamp_str = f"{timestamp_sec:0.3f}s"
                frame_label = f"Frame {fid + 1}/{len(frame_paths)}"
                active_object_count = len(active_objects)
                top_lines = [
                    f"{frame_label}   |   {timestamp_str}",
                    f"Activity: {activity_text}",
                    f"Interaction: {interaction_text or 'none'}",
                ]
                if active_object_count:
                    top_lines.append(f"Active objects: {active_object_count}")
                _put_text_box(frame, top_lines, origin=(18, 18), font_scale=0.56, thickness=1, alpha=0.60)

                annotation_parts = []
                if interaction_text:
                    annotation_parts.append(interaction_text)
                if activity_text and activity_text.upper() != "IDLE":
                    annotation_parts.append(f"Activity: {activity_text}")
                live_annotation = " | ".join(annotation_parts)
                if live_annotation and live_annotation != last_live_annotation:
                    emit_live_annotation(
                        "Visualizer",
                        live_annotation,
                        frame_id=fid,
                        timestamp_ms=timestamp_ms,
                        level="success" if activity_text and activity_text.upper() != "IDLE" else "info",
                    )
                    last_live_annotation = live_annotation

                # h) DEPTH MAP (Write to separate video)
                if depth_maps is not None and fid < len(depth_maps) and depth_maps[fid] is not None:
                    d_norm = depth_maps[fid]
                    # Map to uint8 INFERNO
                    d_uint8 = ((1.0 - d_norm) * 255).clip(0, 255).astype(np.uint8)
                    d_color = cv2.applyColorMap(d_uint8, cv2.COLORMAP_INFERNO)
                    
                    if depth_writer is not None:
                        d_color_resized = cv2.resize(d_color, (frame_w, frame_h))
                        depth_writer.write(d_color_resized)

                # Write main frame
                if video_writer is not None:
                    video_writer.write(frame)
                frames_written += 1

                # g) FRAME INFO (Bottom Bar)
                ts = fid * (1000.0 / fps)
                info_text = f"Frame: {fid + 1} | Time: {ts/1000:.2f}s | FPS: {fps:.1f}"
                cv2.rectangle(frame, (0, frame_h - 40), (frame_w, frame_h), (0, 0, 0), -1)
                cv2.putText(frame, info_text, (20, frame_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

                if save_disk:
                    cv2.imwrite(os.path.join(viz_dir, f"viz_{fid:05d}.jpg"), frame)
                
                if fid % preview_stride == 0 or fid == len(frame_paths) - 1:
                    emit_live_frame(
                        "Visualizer",
                        frame,
                        caption=f"{frame_label} • {activity_text} • {interaction_text or 'no active interaction'}",
                        frame_id=fid,
                        progress=(fid + 1) / max(1, len(frame_paths)),
                        extra={
                            "timestamp_ms": timestamp_ms,
                            "activity": activity_text,
                            "interaction": interaction_text,
                            "frame_number": fid + 1,
                            "total_frames": len(frame_paths),
                        },
                    )

                video_writer.write(frame)
                frames_written += 1

        finally:
            if video_writer:
                video_writer.close()
            print(f"  Debug: VideoWriter released. Wrote {frames_written} frames.")
            if ensure_video_exists(video_path, fallback_source=os.path.join(output_dir, "rgb.mp4")):
                size_mb = os.path.getsize(video_path) / (1024 * 1024)
                print(f"  Debug: Output file size is {size_mb:.2f} MB")
            else:
                print("  CRITICAL ERROR: Generated video file does not exist.")

        print(f"  Visualization complete. Saved to {video_path}")
        return video_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualizer")
    parser.add_argument("--session", type=str, default="output/Sample_test/", help="Session output directory.")
    args = parser.parse_args()
    
    session_dir = args.session
    rgb_dir = os.path.join(session_dir, "rgb_frames")
    metadata_path = os.path.join(session_dir, "metadata.json")
    
    all_json_paths = {
        "hands": os.path.join(session_dir, "hand_keypoints_2d.json"),
        "objects": os.path.join(session_dir, "object_annotations.json"),
        "interactions": os.path.join(session_dir, "hand_object_interactions.json"),
        "trajectories": os.path.join(session_dir, "trajectories.json"),
        "actions": os.path.join(session_dir, "actions.json")
    }
    
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
        
    config = Config(output_dir=session_dir)
    viz = Visualizer(config)
    viz.create_visualization(rgb_dir, all_json_paths, session_dir, metadata)
