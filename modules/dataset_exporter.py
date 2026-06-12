import argparse
import csv
import hashlib
import json
import os
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config

class DatasetExporter:
    """Exports all analysis data into consolidated CSV and HDF5 datasets with a manifest."""

    def __init__(self, config: Config):
        self.config = config

    def _md5(self, fname):
        hash_md5 = hashlib.md5()
        with open(fname, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def export(self, session_dir, config):
        start_time = time.time()
        print("  Loading all session data for export...")

        metadata_path = os.path.join(session_dir, "metadata.json")
        with open(metadata_path, "r") as f: metadata = json.load(f)
        
        total_frames = metadata.get("total_frames", 0)
        
        # Load all JSONs safely
        data = {}
        for name, filename in [
            ("hands", "hand_keypoints_2d.json"),
            ("objects", "object_annotations.json"),
            ("interactions", "hand_object_interactions.json"),
            ("trajectories", "trajectories.json"),
            ("motion", "motion_statistics.json"),
            ("actions", "actions.json"),
            ("depth", "depth_metadata.json")
        ]:
            path = os.path.join(session_dir, filename)
            if os.path.exists(path):
                with open(path, "r") as f: data[name] = json.load(f)
            else:
                data[name] = {}

        # If total_frames wasn't in metadata, try to find it
        if total_frames == 0:
            for v in data.values():
                if "total_frames" in v:
                    total_frames = v["total_frames"]
                    break

        print("  Generating combined_dataset.csv...")
        csv_path = os.path.join(session_dir, "combined_dataset.csv")
        
        # Pre-parse for CSV
        left_det = [False] * total_frames
        right_det = [False] * total_frames
        objs_det = [[] for _ in range(total_frames)]
        interactions = [[] for _ in range(total_frames)]
        activities = ["idle"] * total_frames
        mean_depths = [0.0] * total_frames
        wrist_x_l = [None] * total_frames
        wrist_y_l = [None] * total_frames
        wrist_x_r = [None] * total_frames
        wrist_y_r = [None] * total_frames

        for f in data.get("hands", {}).get("frames", []):
            fid = f["frame_id"]
            if fid >= total_frames: continue
            for h in f.get("hands", []):
                if h["hand_id"] == "left": left_det[fid] = True
                if h["hand_id"] == "right": right_det[fid] = True
                for kp in h.get("keypoints_2d", []):
                    if kp["id"] == 0:
                        if h["hand_id"] == "left":
                            wrist_x_l[fid] = kp["x"]
                            wrist_y_l[fid] = kp["y"]
                        else:
                            wrist_x_r[fid] = kp["x"]
                            wrist_y_r[fid] = kp["y"]

        for f in data.get("objects", {}).get("frames", []):
            fid = f["frame_id"]
            if fid >= total_frames: continue
            objs_det[fid] = list(set([o["class_name"] for o in f.get("objects", [])]))

        for f in data.get("interactions", {}).get("frames", []):
            fid = f["frame_id"]
            if fid >= total_frames: continue
            for i in f.get("interactions", []):
                if i["interaction_type"] not in ("none", "no_object_detected"):
                    interactions[fid].append(f"{i['hand_id']} {i['interaction_type']} {i['object_class']}")

        for f in data.get("actions", {}).get("frames", []):
            fid = f["frame_id"]
            if fid >= total_frames: continue
            activities[fid] = f["smoothed_activity"]

        for d in data.get("depth", {}).get("relative_distances", []):
            fid = d["frame_id"]
            if fid < total_frames:
                mean_depths[fid] = d.get("mean_depth", 0.0)

        with open(csv_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["frame_id", "timestamp_ms", "left_hand_detected", "right_hand_detected", 
                             "objects_detected", "interaction", "activity", "mean_depth", 
                             "left_wrist_x", "left_wrist_y", "right_wrist_x", "right_wrist_y"])
            
            for fid in range(total_frames):
                ts = fid * (1000.0 / metadata.get("fps", 30.0))
                writer.writerow([
                    fid, round(ts, 2), left_det[fid], right_det[fid],
                    ", ".join(objs_det[fid]), ", ".join(interactions[fid]),
                    activities[fid], round(mean_depths[fid], 4),
                    wrist_x_l[fid] if wrist_x_l[fid] is not None else "",
                    wrist_y_l[fid] if wrist_y_l[fid] is not None else "",
                    wrist_x_r[fid] if wrist_x_r[fid] is not None else "",
                    wrist_y_r[fid] if wrist_y_r[fid] is not None else ""
                ])

        print("  Generating dataset.h5 (HDF5)...")
        h5_path = os.path.join(session_dir, "dataset.h5")
        with h5py.File(h5_path, "w") as h5f:
            # /rgb/frame_timestamps
            ts_array = np.array([f * (1000.0 / metadata.get("fps", 30.0)) for f in range(total_frames)], dtype=np.float32)
            h5f.create_dataset("/rgb/frame_timestamps", data=ts_array)
            
            # /hands/keypoints_2d
            kp_left = np.full((total_frames, 21, 2), np.nan, dtype=np.float32)
            kp_right = np.full((total_frames, 21, 2), np.nan, dtype=np.float32)
            
            for f in data.get("hands", {}).get("frames", []):
                fid = f["frame_id"]
                if fid >= total_frames: continue
                for h in f.get("hands", []):
                    arr = kp_left if h["hand_id"] == "left" else kp_right
                    for kp in h.get("keypoints_2d", []):
                        arr[fid, kp["id"], 0] = kp["x"]
                        arr[fid, kp["id"], 1] = kp["y"]
                        
            h5f.create_dataset("/hands/left/keypoints_2d", data=kp_left)
            h5f.create_dataset("/hands/right/keypoints_2d", data=kp_right)
            
            # /objects/detections
            det_list = []
            for f in data.get("objects", {}).get("frames", []):
                fid = f["frame_id"]
                for o in f.get("objects", []):
                    bb = o["bounding_box"]
                    det_list.append((fid, o["class_name"].encode("utf-8"), o["confidence"], 
                                     bb["x1"], bb["y1"], bb["x2"], bb["y2"]))
            
            if det_list:
                dt = np.dtype([('frame_id', 'i4'), ('class_name', 'S50'), ('confidence', 'f4'),
                               ('x1', 'f4'), ('y1', 'f4'), ('x2', 'f4'), ('y2', 'f4')])
                det_array = np.array(det_list, dtype=dt)
                h5f.create_dataset("/objects/detections", data=det_array)
            
            # /motion/velocity
            for hid in ["left", "right"]:
                vel_data = data.get("motion", {}).get("hands", {}).get(hid, {}).get("velocity", [])
                vel_arr = np.full((total_frames, 2), np.nan, dtype=np.float32)
                for i, v in enumerate(vel_data):
                    if i < total_frames and v is not None:
                        vel_arr[i, 0] = v.get("x", np.nan)
                        vel_arr[i, 1] = v.get("y", np.nan)
                h5f.create_dataset(f"/motion/{hid}/velocity", data=vel_arr)
                
            # /actions/per_frame
            act_array = np.array([a.encode("utf-8") for a in activities], dtype="S50")
            h5f.create_dataset("/actions/per_frame", data=act_array)

        print("  Generating summary_report.txt...")
        report_path = os.path.join(session_dir, "summary_report.txt")
        proc_time = time.time() - start_time
        
        all_activities = set(activities)
        all_objects = set()
        for frame_objs in objs_det:
            all_objects.update(frame_objs)
            
        left_rate = sum(left_det) / total_frames if total_frames else 0.0
        right_rate = sum(right_det) / total_frames if total_frames else 0.0

        with open(report_path, "w") as f:
            f.write("=================================================\n")
            f.write("      OPEN HAND INTELLIGENCE - SUMMARY REPORT    \n")
            f.write("=================================================\n\n")
            f.write(f"Total Frames Processed : {total_frames}\n")
            f.write(f"Export Processing Time : {proc_time:.2f} seconds\n\n")
            f.write(f"Recommended Object Model: {getattr(config, 'recommended_object_model', 'yolo11n.pt')}\n")
            f.write(f"Active Object Model     : {data.get('objects', {}).get('model', getattr(config, 'yolo_model_name', 'yolo11n.pt'))}\n")
            if os.path.exists(os.path.join(session_dir, "task_summary.json")):
                f.write("Task Summary File       : task_summary.json\n")
            f.write("\n")
            f.write(f"Activities Detected    : {', '.join(sorted(all_activities))}\n")
            f.write(f"Unique Objects Found   : {', '.join(sorted(all_objects))}\n\n")
            f.write(f"Left Hand Detect Rate  : {left_rate:.1%}\n")
            f.write(f"Right Hand Detect Rate : {right_rate:.1%}\n")

        print("  Generating manifest.json...")
        manifest_path = os.path.join(session_dir, "manifest.json")
        manifest = {}
        
        for root, _, files in os.walk(session_dir):
            for file in files:
                if file == "manifest.json": continue
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, session_dir)
                size = os.path.getsize(full_path)
                md5 = self._md5(full_path)
                manifest[rel_path] = {"size_bytes": size, "md5": md5}
                
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        print("  Dataset export complete.")
        return manifest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset Exporter")
    parser.add_argument("--session", type=str, default="output/Sample_test/", help="Session output directory.")
    args = parser.parse_args()
    
    session_dir = args.session
    if not os.path.exists(session_dir):
        print(f"Error: Session directory not found: {session_dir}")
        sys.exit(1)
        
    config = Config(output_dir=session_dir)
    print("=" * 60)
    print("  Dataset Exporter — Standalone Test")
    print("=" * 60)
    
    exporter = DatasetExporter(config)
    exporter.export(session_dir, config)
