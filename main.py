import argparse
import json
import os
import sys
import time

from config import Config
from modules.rgb_extractor import RGBExtractor
from modules.hand_tracker import HandTracker
from modules.object_detector import ObjectDetector
from modules.interaction_analyzer import InteractionAnalyzer
from modules.depth_estimator import DepthEstimator
from modules.trajectory_generator import TrajectoryGenerator
from modules.motion_analyzer import MotionAnalyzer
from modules.task_recognizer import TaskRecognizer
from modules.visualizer import Visualizer
from modules.visualizer_skeleton import VisualizerSkeleton
from modules.dataset_exporter import DatasetExporter


def print_table(results):
    print("\n" + "="*80)
    print(f"{'Module':<25} | {'Status':<12} | {'Output':<25} | {'Time Taken'}")
    print("-" * 80)
    for name, status, out, t in results:
        out_str = str(out) if out is not None else "None"
        if len(out_str) > 22:
            out_str = "..." + out_str[-19:]
        print(f"{name:<25} | {status:<12} | {out_str:<25} | {t}")
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Open Hand Intelligence Pipeline")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default="output", help="Output directory for session")
    parser.add_argument("--frame-skip", type=int, default=1, help="Process every Nth frame in analysis stages")
    parser.add_argument("--mode", type=str, choices=["fast", "export"], default="fast",
                        help="Fast live analysis or full dataset export mode")
    parser.add_argument("--skip_depth", action="store_true", help="Skip depth estimation (heavy CPU process)")
    parser.add_argument("--skeleton-only", action="store_true", help="Use skeleton-only visualizer (no bounding boxes)")
    parser.add_argument("--visualize_only", action="store_true", help="Re-run visualization on existing outputs")
    args = parser.parse_args()

    session_name = os.path.splitext(os.path.basename(args.video))[0]
    session_dir = os.path.join(args.output, session_name)
    os.makedirs(session_dir, exist_ok=True)

    config = Config(output_dir=session_dir)
    config.frame_skip = max(1, int(args.frame_skip))
    config.execution_mode = "EXPORT_DATASET" if args.mode == "export" else "FAST_ANALYSIS"
    config.skip_frames = args.skip_depth or config.execution_mode == "FAST_ANALYSIS"

    results = []

    def run_step(name, func, *args_f):
        print(f"\n[{name}] Starting...")
        start = time.time()
        try:
            out = func(*args_f)
            t = time.time() - start
            results.append((name, "SUCCESS", out if isinstance(out, str) else "Multiple/Dir", f"{t:.2f}s"))
            return out
        except KeyboardInterrupt:
            t = time.time() - start
            results.append((name, "INTERRUPTED", "-", f"{t:.2f}s"))
            print(f"\n[{name}] Interrupted by user! Saving partial state...")
            print_table(results)
            sys.exit(0)
        except Exception as e:
            t = time.time() - start
            results.append((name, "FAILED", str(e), f"{t:.2f}s"))
            print(f"\n[{name}] Failed: {e}")
            print_table(results)
            sys.exit(1)

    rgb_dir = os.path.join(session_dir, "rgb_frames")
    meta_path = os.path.join(session_dir, "metadata.json")
    
    hand_json = os.path.join(session_dir, "hand_keypoints_2d.json")
    obj_json = os.path.join(session_dir, "object_annotations.json")
    inter_json = os.path.join(session_dir, "hand_object_interactions.json")
    traj_json = os.path.join(session_dir, "trajectories.json")
    motion_json = os.path.join(session_dir, "motion_statistics.json")
    action_json = os.path.join(session_dir, "actions.json")

    all_json_paths = {
        "hands": hand_json,
        "objects": obj_json,
        "interactions": inter_json,
        "trajectories": traj_json,
        "motion": motion_json,
        "actions": action_json
    }

    if args.visualize_only:
        with open(meta_path, "r") as f: metadata = json.load(f)
        viz = Visualizer(config)
        run_step("Visualizer", viz.create_visualization, rgb_dir, all_json_paths, session_dir, metadata)
        print_table(results)
        return

    # Pipeline Execution
    print(f"Starting Open Hand Intelligence Pipeline on: {args.video}")
    print(f"Session Directory: {session_dir}")

    ext = RGBExtractor(config)
    run_step("RGB Extractor", ext.extract, args.video)
    
    with open(meta_path, "r") as f: metadata = json.load(f)

    tracker = HandTracker(config)
    run_step("Hand Tracker", tracker.track, rgb_dir, metadata)

    detector = ObjectDetector(config)
    run_step("Object Detector", detector.detect, rgb_dir, metadata)

    analyzer = InteractionAnalyzer(config)
    run_step("Interaction Analyzer", analyzer.analyze, hand_json, obj_json, metadata)

    depth_maps = None
    if not args.skip_depth:
        depth = DepthEstimator(config)
        res = run_step("Depth Estimator", depth.estimate, rgb_dir, session_dir, metadata)
        if isinstance(res, tuple) and len(res) == 4:
            depth_maps = res[3]

    traj = TrajectoryGenerator(config)
    run_step("Trajectory Generator", traj.generate, hand_json, obj_json, metadata)

    motion = MotionAnalyzer(config)
    run_step("Motion Analyzer", motion.analyze, traj_json, metadata, hand_json)

    task = TaskRecognizer(config)
    run_step("Task Recognizer", task.recognize, inter_json, motion_json, traj_json, metadata)

    if args.skeleton_only:
        viz = VisualizerSkeleton(config)
        run_step("Visualizer (Skeleton Only)", viz.create_visualization, rgb_dir, all_json_paths, session_dir, metadata, depth_maps)
    else:
        viz = Visualizer(config)
        run_step("Visualizer", viz.create_visualization, rgb_dir, all_json_paths, session_dir, metadata, depth_maps)

    exp = DatasetExporter(config)
    run_step("Dataset Exporter", exp.export, session_dir, config)

    print("\nPipeline Complete!")
    print_table(results)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Run CLI mode
        main()
    else:
        # Run Web UI mode
        print("No CLI arguments provided. Launching Web UI...")
        import app
        app.start_server()
