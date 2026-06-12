import argparse
import json
import os
import sys

# Allow imports when run from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config
from modules.live_stream import emit_live_annotation, emit_live_metric

class SemanticActionEngine:
    """
    Converts low-level detections (hands, objects, interactions, motions, activities)
    into high-level human-readable semantic action sentences.
    """

    def __init__(self, config: Config):
        self.config = config

    def _generate_sentence(self, hand: str, obj: str, interaction: str, activity: str, motion_speed: float) -> str:
        """
        Rule-based NLP generator for semantic sentences.
        """
        if interaction in ("none", "no_object_detected") or obj == "none":
            if activity not in ("idle", "none") and activity:
                return f"{hand.upper()} hand performing {activity.replace('_', ' ')}"
            return None

        # Format inputs
        h = hand.upper()
        o = obj.lower()
        act = activity.lower() if activity else "idle"

        # Action-specific templates
        if act in ("cut", "chop"):
            if o == "knife":
                return f"{h} hand cutting with knife"
            return f"{h} hand cutting {o}"
            
        if act == "pour":
            return f"{h} hand pouring from {o}"
            
        if act == "pick":
            return f"{h} hand picked up {o}"
            
        if act == "place":
            return f"{h} hand placed {o}"
            
        if act == "type":
            return f"{h} hand typing on {o}"
            
        if act == "write":
            return f"{h} hand writing on {o}"
            
        if act == "stir":
            return f"{h} hand stirring ingredients in {o}"
            
        if act == "transfer":
            return f"{h} hand transferred {o}"

        # Interaction-based fallback templates
        if interaction == "holding":
            if motion_speed > 0.05:
                return f"{h} hand moving {o}"
            return f"{h} hand holding {o}"
            
        if interaction == "touching":
            return f"{h} hand touching {o}"

        return None

    def generate(self, interactions_path: str, motion_path: str, actions_path: str, metadata: dict) -> str:
        print("  Generating semantic actions...")
        
        # Load input data
        with open(interactions_path, "r") as f: int_data = json.load(f)
        with open(motion_path, "r") as f: motion_data = json.load(f)
        with open(actions_path, "r") as f: act_data = json.load(f)

        total_frames = metadata.get("total_frames", act_data.get("total_frames", 0))
        fps = metadata.get("fps", 30.0)

        # 1. Parse Interactions
        interactions_by_frame = { "left": ["none"]*total_frames, "right": ["none"]*total_frames }
        objects_by_frame = { "left": ["none"]*total_frames, "right": ["none"]*total_frames }
        int_conf_by_frame = { "left": [0.0]*total_frames, "right": [0.0]*total_frames }
        
        for frame in int_data.get("frames", []):
            fid = frame["frame_id"]
            if fid >= total_frames: continue
            for inter in frame.get("interactions", []):
                hid = inter["hand_id"]
                if hid in ("left", "right"):
                    interactions_by_frame[hid][fid] = inter["interaction_type"]
                    objects_by_frame[hid][fid] = inter["object_class"]
                    int_conf_by_frame[hid][fid] = inter.get("confidence", 0.5)

        # 2. Parse Motion
        speed_left = motion_data.get("hands", {}).get("left", {}).get("speed", [0.0]*total_frames)
        speed_right = motion_data.get("hands", {}).get("right", {}).get("speed", [0.0]*total_frames)
        
        # Safe access handling None values
        speed_left = [s if s is not None else 0.0 for s in speed_left]
        speed_right = [s if s is not None else 0.0 for s in speed_right]

        # 3. Parse Activities
        activities_by_frame = ["idle"] * total_frames
        act_conf_by_frame = [0.0] * total_frames
        
        for frame in act_data.get("frames", []):
            fid = frame["frame_id"]
            if fid < total_frames:
                activities_by_frame[fid] = frame.get("smoothed_activity", "idle")
                act_conf_by_frame[fid] = frame.get("confidence", 0.5)

        semantic_actions = []
        current_semantic_left = None
        current_semantic_right = None

        for fid in range(total_frames):
            timestamp_ms = round((fid / fps) * 1000.0, 2)
            act = activities_by_frame[fid]
            act_conf = act_conf_by_frame[fid]
            
            for hid in ("left", "right"):
                interaction = interactions_by_frame[hid][fid]
                obj = objects_by_frame[hid][fid]
                spd = speed_left[fid] if hid == "left" else speed_right[fid]
                int_conf = int_conf_by_frame[hid][fid]
                
                sentence = self._generate_sentence(hid, obj, interaction, act, spd)
                
                # State tracking per hand to prevent spamming the exact same sentence continuously
                curr_state = current_semantic_left if hid == "left" else current_semantic_right
                
                if sentence and sentence != curr_state:
                    # New distinct semantic action detected
                    confidence = round((act_conf + int_conf) / 2.0, 2)
                    
                    event = {
                        "frame_id": fid,
                        "timestamp_ms": timestamp_ms,
                        "timestamp_str": self._format_timestamp(timestamp_ms),
                        "action": sentence,
                        "confidence": confidence,
                        "hand": hid,
                        "object": obj,
                        "interaction": interaction,
                        "activity": act
                    }
                    semantic_actions.append(event)
                    
                    # Emit live annotation
                    emit_live_annotation(
                        "Semantic Action",
                        sentence,
                        frame_id=fid,
                        timestamp_ms=timestamp_ms,
                        level="error", # High priority visual style
                        extra={
                            "annotation_type": "semantic",
                            "action": sentence,
                            "confidence": confidence,
                            "hand": hid,
                            "object": obj
                        }
                    )
                    
                    if hid == "left":
                        current_semantic_left = sentence
                    else:
                        current_semantic_right = sentence

        # Save to JSON
        output = {
            "total_frames": total_frames,
            "total_actions": len(semantic_actions),
            "events": semantic_actions
        }
        
        out_path = os.path.join(self.config.output_dir, "semantic_actions.json")
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
            
        # Append to Task Summary
        summary_json_path = os.path.join(self.config.output_dir, "task_summary.json")
        if os.path.exists(summary_json_path):
            with open(summary_json_path, "r", encoding="utf-8") as f:
                tsum = json.load(f)
            tsum["semantic_actions"] = [
                {"timestamp": e["timestamp_str"], "action": e["action"], "confidence": e["confidence"]}
                for e in semantic_actions
            ]
            with open(summary_json_path, "w", encoding="utf-8") as f:
                json.dump(tsum, f, indent=2)
                
        summary_txt_path = os.path.join(self.config.output_dir, "task_summary.txt")
        if os.path.exists(summary_txt_path):
            with open(summary_txt_path, "a", encoding="utf-8") as f:
                f.write("\nSemantic Actions:\n")
                for e in semantic_actions:
                    f.write(f"- [{e['timestamp_str']}] {e['action']} (conf={e['confidence']})\n")
            
        print(f"  Semantic actions generated: {len(semantic_actions)} events. Saved to {out_path}")
        return out_path

    @staticmethod
    def _format_timestamp(ms: float) -> str:
        s = int(ms / 1000)
        m = s // 60
        s = s % 60
        ms_frac = int((ms % 1000) / 100)
        return f"{m:02d}:{s:02d}.{ms_frac}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semantic Action Engine")
    parser.add_argument("--session", type=str, default="output/Sample_test/", help="Session output directory.")
    args = parser.parse_args()
    
    session_dir = args.session
    int_path = os.path.join(session_dir, "hand_object_interactions.json")
    mot_path = os.path.join(session_dir, "motion_statistics.json")
    act_path = os.path.join(session_dir, "actions.json")
    meta_path = os.path.join(session_dir, "metadata.json")
    
    for label, path in [("Interactions", int_path), ("Motion", mot_path), ("Actions", act_path), ("Metadata", meta_path)]:
        if not os.path.isfile(path):
            print(f"Error: {label} not found: {path}")
            sys.exit(1)
            
    with open(meta_path, "r") as f:
        metadata = json.load(f)
        
    config = Config(output_dir=session_dir)
    
    print("=" * 60)
    print("  Semantic Action Engine — Standalone Test")
    print("=" * 60)
    
    engine = SemanticActionEngine(config)
    engine.generate(int_path, mot_path, act_path, metadata)
