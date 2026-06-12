import argparse
import json
import math
import os
import sys
from collections import Counter

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config
from modules.live_stream import emit_live_annotation, emit_live_metric

class TaskRecognizer:
    """Identifies actions and tasks using rule-based heuristics over motion and interactions."""

    def __init__(self, config: Config):
        self.config = config

    @staticmethod
    def _humanize_task(activity: str, objects_used: set[str], interactions: dict) -> tuple[str, float]:
        """Map raw rule-based signals to a short human-readable task label."""
        activity = (activity or "idle").lower()
        objects = {o.lower() for o in objects_used}

        kitchen = {"knife", "cutting board", "bowl", "carrot", "tomato", "onion", "broccoli", "apple", "banana", "orange", "hot dog"}
        office = {"keyboard", "mouse", "laptop", "cell phone"}
        assembly = {"screw", "scissors", "vase", "bottle", "cup"}

        if activity in {"cut", "chop"} or {"knife", "cutting board"} <= objects or len(objects & kitchen) >= 2:
            return "Cutting Vegetables", 0.92 if "knife" in objects else 0.88
        if "knife" in objects and activity in {"pick", "place", "remove"} and objects & kitchen:
            return "Food Preparation / Chopping", 0.9
        if activity in {"pour"} or objects & {"bottle", "cup", "wine glass", "bowl"}:
            return "Pouring / Transferring", 0.87
        if activity in {"type", "write"} or objects & office:
            return "Typing / Writing", 0.85
        if activity in {"assemble", "insert", "remove", "operate_machine"} or objects & assembly:
            return "Assembly / Manipulation", 0.83
        if any(v in interactions for v in ("holding", "touching", "near")):
            return "Hand-Based Manipulation", 0.72
        if activity != "idle":
            return activity.replace("_", " ").title(), 0.7
        return "Idle / No dominant task", 0.45

    def _write_task_summary(self, session_dir: str, actions_data: dict, interactions_data: dict, motion_data: dict, traj_data: dict, metadata: dict) -> dict:
        frames = actions_data.get("frames", [])
        activities = [f.get("smoothed_activity", f.get("activity", "idle")) for f in frames]
        active_activities = [a for a in activities if a and a.lower() != "idle"]
        dominant_activity = actions_data.get("summary", {}).get("dominant_activity")
        if not dominant_activity and active_activities:
            dominant_activity = max(set(active_activities), key=active_activities.count)
        dominant_activity = dominant_activity or "idle"

        objects_used = set()
        hands_used = set()
        interaction_counter = 0
        for frame in interactions_data.get("frames", []):
            for inter in frame.get("interactions", []):
                if inter.get("interaction_type") in ("none", "no_object_detected"):
                    continue
                interaction_counter += 1
                if inter.get("object_class") and inter["object_class"] != "none":
                    objects_used.add(inter["object_class"])
                if inter.get("hand_id"):
                    hands_used.add(inter["hand_id"])

        for hid in ("left", "right"):
            hand_motion = motion_data.get("hands", {}).get(hid, {})
            if hand_motion:
                hands_used.add(hid)
            for cls in traj_data.get("objects", {}).keys():
                if cls != "none":
                    objects_used.add(cls)

        primary_task, task_confidence = self._humanize_task(dominant_activity, objects_used, interactions_data.get("summary", {}))
        if active_activities:
            task_confidence = max(task_confidence, min(0.98, 0.5 + (len(active_activities) / max(1, len(activities))) * 0.5))

        detected_actions = []
        for seg in actions_data.get("activity_segments", []):
            act = (seg.get("activity") or "").replace("_", " ").title()
            if act and act.lower() not in {"Idle", "None"}:
                detected_actions.append({
                    "activity": act,
                    "start_frame": seg.get("start_frame"),
                    "end_frame": seg.get("end_frame"),
                    "duration_seconds": seg.get("duration_seconds"),
                    "confidence": seg.get("confidence"),
                })

        summary = {
            "primary_task": primary_task,
            "task_confidence": round(float(task_confidence), 2),
            "dominant_activity": dominant_activity,
            "detected_actions": detected_actions,
            "objects_used": sorted(objects_used),
            "hands_used": sorted(hands_used) if hands_used else ["left", "right"],
            "total_interactions": interaction_counter,
            "total_frames": metadata.get("total_frames", actions_data.get("total_frames", len(frames))),
            "notes": [
                "This summary is generated from rule-based signals combining interactions, motion, and activity recognition.",
                "Pseudo-IMU values are derived from 2D motion trajectories and are not physical sensor measurements.",
            ],
        }

        json_path = os.path.join(session_dir, "task_summary.json")
        txt_path = os.path.join(session_dir, "task_summary.txt")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("OPEN HAND INTELLIGENCE - TASK SUMMARY\n")
            f.write("=" * 42 + "\n\n")
            f.write(f"Primary Task   : {summary['primary_task']}\n")
            f.write(f"Confidence     : {summary['task_confidence'] * 100:.0f}%\n")
            f.write(f"Dominant Act.  : {summary['dominant_activity']}\n")
            f.write(f"Hands Used     : {', '.join(summary['hands_used'])}\n")
            f.write(f"Objects Used   : {', '.join(summary['objects_used']) or 'None'}\n")
            f.write(f"Interactions   : {summary['total_interactions']}\n\n")
            f.write("Detected Actions:\n")
            for action in summary["detected_actions"][:20]:
                f.write(
                    f"- {action['activity']} "
                    f"({action.get('start_frame', 0)}-{action.get('end_frame', 0)}, "
                    f"conf={action.get('confidence', 0)})\n"
                )

        emit_live_annotation(
            "Task Recognizer",
            f"Primary task: {summary['primary_task']} ({summary['task_confidence'] * 100:.0f}% confidence)",
            level="success",
        )
        emit_live_metric(
            "Task Recognizer",
            "activity",
            {
                "primary_task": summary["primary_task"],
                "task_confidence": summary["task_confidence"],
                "dominant_activity": summary["dominant_activity"],
                "activities_detected": summary["detected_actions"][:5],
            },
        )

        return summary

    def recognize(self, interactions_path, motion_statistics_path, trajectories_path, metadata):
        print("  Loading tracking, motion, and interaction data...")
        with open(interactions_path, "r") as f: int_data = json.load(f)
        with open(motion_statistics_path, "r") as f: motion_data = json.load(f)
        with open(trajectories_path, "r") as f: traj_data = json.load(f)

        total_frames = metadata.get("total_frames", 0)
        if total_frames == 0:
            total_frames = int_data.get("total_frames", 0)
            
        fps = metadata.get("fps", 30.0)

        # 1. Parse Interactions
        interactions_dict = {"left": [{"type": "none", "obj": "none"} for _ in range(total_frames)],
                             "right": [{"type": "none", "obj": "none"} for _ in range(total_frames)]}

        for frame in int_data.get("frames", []):
            fid = frame["frame_id"]
            if fid >= total_frames: continue
            for inter in frame.get("interactions", []):
                hid = inter["hand_id"]
                if hid not in interactions_dict: continue
                
                # Priority: holding > touching > near > none
                priority = {"holding": 3, "touching": 2, "near": 1, "no_object_detected": 0, "none": 0}
                curr = interactions_dict[hid][fid]
                if priority.get(inter["interaction_type"], 0) > priority.get(curr["type"], 0):
                    interactions_dict[hid][fid] = {"type": inter["interaction_type"], "obj": inter["object_class"]}

        # 2. Parse Motion Statistics
        speed_left = motion_data["hands"].get("left", {}).get("speed", [0]*total_frames)
        speed_right = motion_data["hands"].get("right", {}).get("speed", [0]*total_frames)
        
        vy_left = [v["y"] if v else 0.0 for v in motion_data["hands"].get("left", {}).get("velocity", [])]
        vx_left = [v["x"] if v else 0.0 for v in motion_data["hands"].get("left", {}).get("velocity", [])]
        vy_right = [v["y"] if v else 0.0 for v in motion_data["hands"].get("right", {}).get("velocity", [])]
        vx_right = [v["x"] if v else 0.0 for v in motion_data["hands"].get("right", {}).get("velocity", [])]

        speed_left = [s if s is not None else 0.0 for s in speed_left]
        speed_right = [s if s is not None else 0.0 for s in speed_right]

        # 3. Parse Pseudo IMU
        pseudo_imu_path = os.path.join(os.path.dirname(motion_statistics_path), "pseudo_imu.json")
        if os.path.exists(pseudo_imu_path):
            with open(pseudo_imu_path) as f: imu_data = json.load(f)
            ang_vel_left = imu_data["hands"].get("left", {}).get("pseudo_angular_velocity", [0]*total_frames)
            ang_vel_right = imu_data["hands"].get("right", {}).get("pseudo_angular_velocity", [0]*total_frames)
        else:
            ang_vel_left = [0.0] * total_frames
            ang_vel_right = [0.0] * total_frames

        ang_vel_left = [a if a is not None else 0.0 for a in ang_vel_left]
        ang_vel_right = [a if a is not None else 0.0 for a in ang_vel_right]

        # 4. Parse Hand Areas (from 2D keypoints if available) for open/close
        hand_kp_path = os.path.join(os.path.dirname(trajectories_path), "hand_keypoints_2d.json")
        area_left = [0.0] * total_frames
        area_right = [0.0] * total_frames
        
        if os.path.exists(hand_kp_path):
            with open(hand_kp_path) as f: kp_data = json.load(f)
            for frame in kp_data.get("frames", []):
                fid = frame["frame_id"]
                if fid >= total_frames: continue
                for hand in frame.get("hands", []):
                    hid = hand["hand_id"]
                    bbox = hand.get("bounding_box", {})
                    w = bbox.get("width", bbox.get("x2", 0) - bbox.get("x1", 0))
                    h = bbox.get("height", bbox.get("y2", 0) - bbox.get("y1", 0))
                    a_norm = (w / metadata.get("width", 1920)) * (h / metadata.get("height", 1080))
                    if hid == "left": area_left[fid] = a_norm
                    elif hid == "right": area_right[fid] = a_norm
                    
        d_area_left = np.gradient(area_left) if any(area_left) else np.zeros(total_frames)
        d_area_right = np.gradient(area_right) if any(area_right) else np.zeros(total_frames)

        # 5. Get hands distance for assemble
        x_l = np.zeros(total_frames)
        y_l = np.zeros(total_frames)
        x_r = np.zeros(total_frames)
        y_r = np.zeros(total_frames)
        
        for seg in traj_data.get("hands", {}).get("left", {}).get("segments", []):
            for pt in seg.get("points_smoothed", []):
                if pt["frame_id"] < total_frames:
                    x_l[pt["frame_id"]] = pt["x"]
                    y_l[pt["frame_id"]] = pt["y"]
        for seg in traj_data.get("hands", {}).get("right", {}).get("segments", []):
            for pt in seg.get("points_smoothed", []):
                if pt["frame_id"] < total_frames:
                    x_r[pt["frame_id"]] = pt["x"]
                    y_r[pt["frame_id"]] = pt["y"]
                    
        dist_hands = np.hypot(x_l - x_r, y_l - y_r)
        d_dist_hands = np.gradient(dist_hands)

        # ==========================================
        # RULE EVALUATION
        # ==========================================
        ACTIVITY_LIST = ["pick", "place", "pour", "open", "close", "insert", "remove", "type", "write", "operate_machine", "assemble", "idle"]
        
        scores = {act: np.zeros(total_frames) for act in ACTIVITY_LIST}
        hand_inv = {act: ["none"]*total_frames for act in ACTIVITY_LIST}
        obj_inv = {act: ["none"]*total_frames for act in ACTIVITY_LIST}
        
        def assign(act, f, score, hand, obj):
            if f < total_frames and score > scores[act][f]:
                scores[act][f] = score
                hand_inv[act][f] = hand
                obj_inv[act][f] = obj

        is_holding_left = [interactions_dict["left"][f]["type"] == "holding" for f in range(total_frames)]
        is_holding_right = [interactions_dict["right"][f]["type"] == "holding" for f in range(total_frames)]

        print("  Evaluating rule-based action detectors...")

        # idle
        idle_count = 0
        for f in range(total_frames):
            if speed_left[f] < 0.01 and speed_right[f] < 0.01:
                idle_count += 1
                if idle_count > 30:
                    for k in range(f - idle_count + 1, f + 1):
                        assign("idle", k, 0.5, "none", "none")
            else:
                idle_count = 0

        for hid in ["left", "right"]:
            is_h = is_holding_left if hid == "left" else is_holding_right
            v_y = vy_left if hid == "left" else vy_right
            v_x = vx_left if hid == "left" else vx_right
            spd = speed_left if hid == "left" else speed_right
            a_vel = ang_vel_left if hid == "left" else ang_vel_right
            d_area = d_area_left if hid == "left" else d_area_right

            op_count = 0

            for f in range(total_frames):
                obj = interactions_dict[hid][f]["obj"]
                itype = interactions_dict[hid][f]["type"]

                if f >= 10:
                    # pick
                    if not is_h[f-10] and is_h[f] and v_y[f] < -0.01:
                        for k in range(max(0, f-5), min(total_frames, f+6)):
                            assign("pick", k, 0.8, hid, obj)
                    # remove
                    if not is_h[f-10] and is_h[f] and (v_y[f] > 0.01 or abs(v_x[f]) > 0.02):
                        for k in range(max(0, f-5), min(total_frames, f+6)):
                            assign("remove", k, 0.75, hid, obj)
                    # place
                    if is_h[f-10] and not is_h[f] and spd[f] < 0.05:
                        for k in range(max(0, f-5), min(total_frames, f+6)):
                            assign("place", k, 0.8, hid, interactions_dict[hid][f-10]["obj"])

                # pour
                if is_h[f] and obj in ["bottle", "cup", "wine glass", "bowl", "vase"] and abs(a_vel[f]) > 0.5:
                    assign("pour", f, 0.75, hid, obj)

                # open / close
                if itype in ["touching", "holding"]:
                    if d_area[f] > 0.001:
                        assign("open", f, 0.7, hid, obj)
                    elif d_area[f] < -0.001:
                        assign("close", f, 0.7, hid, obj)

                # insert
                if is_h[f] and spd[f] > 0.02 and obj not in ["laptop", "keyboard", "tv", "chair", "dining table", "person", "none"]:
                    assign("insert", f, 0.6, hid, obj)

                # write
                if obj in ["book", "paper", "notebook", "scissors"] and 0.005 < spd[f] < 0.05:
                    assign("write", f, 0.7, hid, obj)

                # operate_machine
                if obj in ["laptop", "tv", "keyboard", "cell phone"] and itype in ["touching", "holding"]:
                    op_count += 1
                    if op_count > 60:
                        for k in range(f - op_count + 1, f + 1):
                            assign("operate_machine", k, 0.65, hid, obj)
                else:
                    op_count = 0

        # type
        for f in range(total_frames):
            l_obj = interactions_dict["left"][f]["obj"]
            r_obj = interactions_dict["right"][f]["obj"]
            if l_obj in ["keyboard", "laptop"] or r_obj in ["keyboard", "laptop"]:
                if speed_left[f] > 0.01 and speed_right[f] > 0.01:
                    assign("type", f, 0.85, "both", "keyboard")

        # assemble
        for f in range(total_frames):
            if is_holding_left[f] and is_holding_right[f]:
                if d_dist_hands[f] < -0.01:
                    assign("assemble", f, 0.75, "both", interactions_dict["left"][f]["obj"])

        # ==========================================
        # AGGREGATION & SMOOTHING
        # ==========================================
        raw_activity = []
        for f in range(total_frames):
            best_act = "idle"
            best_score = 0.1
            best_hand = "none"
            best_obj = "none"
            for act in ACTIVITY_LIST:
                if scores[act][f] > best_score:
                    best_score = scores[act][f]
                    best_act = act
                    best_hand = hand_inv[act][f]
                    best_obj = obj_inv[act][f]
            raw_activity.append({
                "activity": best_act,
                "confidence": round(best_score, 2),
                "active_hand": best_hand,
                "object_involved": best_obj
            })

        print("  Applying temporal smoothing...")
        # Window of 7 frames
        smoothed_acts = []
        half_w = 3
        acts = [r["activity"] for r in raw_activity]
        for f in range(total_frames):
            start = max(0, f - half_w)
            end = min(total_frames, f + half_w + 1)
            window = acts[start:end]
            vote = Counter(window).most_common(1)[0][0]
            smoothed_acts.append(vote)

        # Merge segments < 5 frames
        segments = []
        curr_act = smoothed_acts[0]
        curr_start = 0
        for f in range(1, total_frames):
            if smoothed_acts[f] != curr_act:
                segments.append([curr_act, curr_start, f-1])
                curr_act = smoothed_acts[f]
                curr_start = f
        segments.append([curr_act, curr_start, total_frames-1])

        for i in range(1, len(segments)-1):
            act, start, end = segments[i]
            if (end - start + 1) < 5:
                prev_len = segments[i-1][2] - segments[i-1][1] + 1
                next_len = segments[i+1][2] - segments[i+1][1] + 1
                if prev_len > next_len:
                    segments[i][0] = segments[i-1][0]
                else:
                    segments[i][0] = segments[i+1][0]

        final_smoothed = []
        for act, start, end in segments:
            final_smoothed.extend([act] * (end - start + 1))

        # Re-group final segments
        final_segments = []
        curr_act = final_smoothed[0]
        curr_start = 0
        for f in range(1, total_frames):
            if final_smoothed[f] != curr_act:
                dur = round((f - curr_start) / fps, 2)
                conf = round(sum(raw_activity[k]["confidence"] for k in range(curr_start, f)) / (f - curr_start), 2)
                final_segments.append({
                    "segment_id": len(final_segments),
                    "activity": curr_act,
                    "start_frame": curr_start,
                    "end_frame": f-1,
                    "duration_seconds": dur,
                    "confidence": conf
                })
                curr_act = final_smoothed[f]
                curr_start = f
                
        dur = round((total_frames - curr_start) / fps, 2)
        conf = round(sum(raw_activity[k]["confidence"] for k in range(curr_start, total_frames)) / (total_frames - curr_start), 2)
        final_segments.append({
            "segment_id": len(final_segments),
            "activity": curr_act,
            "start_frame": curr_start,
            "end_frame": total_frames-1,
            "duration_seconds": dur,
            "confidence": conf
        })

        frames_out = []
        for f in range(total_frames):
            obj_involved = raw_activity[f]["object_involved"]
            objs = {obj_involved} if obj_involved != "none" else set()
            if f < len(interactions_dict["left"]):
                if interactions_dict["left"][f]["obj"] != "none": objs.add(interactions_dict["left"][f]["obj"])
            if f < len(interactions_dict["right"]):
                if interactions_dict["right"][f]["obj"] != "none": objs.add(interactions_dict["right"][f]["obj"])
                
            inter_vals = {}
            if f < len(interactions_dict["left"]): inter_vals[interactions_dict["left"][f]["type"]] = 1
            if f < len(interactions_dict["right"]): inter_vals[interactions_dict["right"][f]["type"]] = 1
            
            curr_task, curr_conf = self._humanize_task(final_smoothed[f], objs, inter_vals)
            
            frames_out.append({
                "frame_id": f,
                "timestamp_ms": round(f * 1000 / fps, 2),
                "activity": final_smoothed[f],
                "confidence": raw_activity[f]["confidence"],
                "active_hand": raw_activity[f]["active_hand"],
                "object_involved": raw_activity[f]["object_involved"],
                "raw_activity": raw_activity[f]["activity"],
                "smoothed_activity": final_smoothed[f],
                "current_task": curr_task,
                "task_confidence": curr_conf
            })

        unique_acts = list(set(final_smoothed))
        counts = Counter(final_smoothed)
        if "idle" in counts and len(counts) > 1:
            del counts["idle"]
        dom = counts.most_common(1)[0][0]

        total_active = sum(1 for a in final_smoothed if a != "idle")

        summary = {
            "activities_detected": unique_acts,
            "dominant_activity": dom,
            "total_active_frames": total_active
        }

        output = {
            "total_frames": total_frames,
            "recognition_method": "rule_based_v1",
            "frames": frames_out,
            "activity_segments": final_segments,
            "summary": summary
        }

        out_path = os.path.join(self.config.output_dir, "actions.json")
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)

        self._write_task_summary(
            self.config.output_dir,
            output,
            int_data,
            motion_data,
            traj_data,
            metadata,
        )

        print(f"  Task recognition complete. Saved to {out_path}")
        return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task Recognizer")
    parser.add_argument("--session", type=str, default="output/Sample_test/", help="Session output directory.")
    args = parser.parse_args()
    
    session_dir = args.session
    interactions_path = os.path.join(session_dir, "hand_object_interactions.json")
    motion_statistics_path = os.path.join(session_dir, "motion_statistics.json")
    trajectories_path = os.path.join(session_dir, "trajectories.json")
    metadata_path = os.path.join(session_dir, "metadata.json")
    
    for label, path in [("Interactions", interactions_path), ("Motion Stats", motion_statistics_path), ("Trajectories", trajectories_path), ("Metadata", metadata_path)]:
        if not os.path.isfile(path):
            print(f"Error: {label} not found: {path}")
            sys.exit(1)
            
    with open(metadata_path, "r") as f:
        metadata = json.load(f)
        
    config = Config(output_dir=session_dir)
    
    print("=" * 60)
    print("  Task Recognizer — Standalone Test")
    print("=" * 60)
    
    recognizer = TaskRecognizer(config)
    recognizer.recognize(interactions_path, motion_statistics_path, trajectories_path, metadata)
