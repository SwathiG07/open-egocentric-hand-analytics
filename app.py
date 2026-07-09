"""
Open Hand Intelligence - Flask Web Server
Orchestrates the 10-module pipeline via a background thread and streams
live status updates to the browser via Socket.IO.
"""

import json
import logging
import os
import sys
import threading
import time
import zipfile

from flask import Flask, jsonify, render_template, request, send_file, send_from_directory
from flask_socketio import SocketIO
from werkzeug.utils import secure_filename

# ── Pipeline modules (imported at top-level for import error detection) ───────
from config import Config
from modules.rgb_extractor import RGBExtractor
from modules.hand_tracker import HandTracker
from modules.object_detector import ObjectDetector
from modules.depth_estimator import DepthEstimator
from modules.interaction_analyzer import InteractionAnalyzer
from modules.trajectory_generator import TrajectoryGenerator
from modules.motion_analyzer import MotionAnalyzer
from modules.task_recognizer import TaskRecognizer
from modules.semantic_action_engine import SemanticActionEngine
from modules.visualizer import Visualizer
from modules.visualizer_skeleton import VisualizerSkeleton
from modules.dataset_exporter import DatasetExporter
from modules.live_stream import set_emitter


from annotation_reviewer_blueprint import annotation_bp


# ── Flask / SocketIO setup ─────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = 'open-hand-intelligence-secret'
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('output', exist_ok=True)

app.register_blueprint(annotation_bp)

# async_mode='threading' avoids eventlet/gevent monkey-patching issues on Windows
socketio = SocketIO(app, async_mode='threading', cors_allowed_origins='*', ping_timeout=120, ping_interval=60)
set_emitter(lambda event, data: socketio.emit(event, data))

# ── Global pipeline state ──────────────────────────────────────────────────────
_processing_thread: threading.Thread | None = None
_is_processing: bool = False


# ── Helpers ────────────────────────────────────────────────────────────────────

def _log(message: str, level: str = "info"):
    """Emit a log line to the browser console."""
    socketio.emit('log_event', {'message': message, 'level': level,
                                 'timestamp': time.time()})

def _status(module_name: str, status: str, detail: str = ""):
    """Emit a module status update (running / completed / failed)."""
    socketio.emit('module_status', {'module': module_name,
                                     'status': status, 'detail': detail})


# ── Pipeline runner (background thread) ───────────────────────────────────────

def run_pipeline(video_path: str, output_dir: str, skeleton_only: bool = False):
    """
    Runs the complete 10-module pipeline sequentially.
    Arguments passed to each module match the EXACT signatures in their source.
    """
    global _is_processing

    try:
        # ── Config ──────────────────────────────────────────────────────────
        config = Config(input_video_path=video_path, output_dir=output_dir)
        os.makedirs(output_dir, exist_ok=True)

        _log(f"Pipeline starting — source: {video_path}")
        _log(f"Output directory  : {output_dir}")

        # ── Pre-compute standard output paths (mirrors main.py) ─────────────
        rgb_dir    = os.path.join(output_dir, "rgb_frames")
        meta_path  = os.path.join(output_dir, "metadata.json")
        hand_json  = os.path.join(output_dir, "hand_keypoints_2d.json")
        obj_json   = os.path.join(output_dir, "object_annotations.json")
        inter_json = os.path.join(output_dir, "hand_object_interactions.json")
        traj_json  = os.path.join(output_dir, "trajectories.json")
        motion_json = os.path.join(output_dir, "motion_statistics.json")
        action_json = os.path.join(output_dir, "actions.json")
        semantic_json = os.path.join(output_dir, "semantic_actions.json")

        all_json_paths = {
            "hands":        hand_json,
            "objects":      obj_json,
            "interactions": inter_json,
            "trajectories": traj_json,
            "motion":       motion_json,
            "actions":      action_json,
            "semantic":     semantic_json,
        }

        metadata: dict = {}
        state = {"depth_maps": None, "visualization_video": None}

        # ── Module execution table ───────────────────────────────────────────
        # Format: (display_name, callable_factory)
        # Each factory is called with (config) and returns a (func, args) tuple.
        steps = [
            ("RGB Extractor",        lambda c: (RGBExtractor(c).extract,         (video_path,))),
            ("Hand Tracker",         lambda c: (HandTracker(c).track,             (rgb_dir, metadata))),
            ("Object Detector",      lambda c: (ObjectDetector(c).detect,         (rgb_dir, metadata))),
            ("Depth Estimator",      lambda c: (DepthEstimator(c).estimate,       (rgb_dir, output_dir, metadata))),
            ("Interaction Analyzer", lambda c: (InteractionAnalyzer(c).analyze,   (hand_json, obj_json, metadata))),
            ("Trajectory Generator", lambda c: (TrajectoryGenerator(c).generate,  (hand_json, obj_json, metadata))),
            ("Motion Analyzer",      lambda c: (MotionAnalyzer(c).analyze,        (traj_json, metadata, hand_json))),
            ("Task Recognizer",      lambda c: (TaskRecognizer(c).recognize,      (inter_json, motion_json, traj_json, metadata))),
            ("Semantic Action Engine", lambda c: (SemanticActionEngine(c).generate, (inter_json, motion_json, action_json, metadata))),
            ("Visualizer" if not skeleton_only else "Visualizer (Skeleton)", 
             lambda c: (Visualizer(c).create_visualization if not skeleton_only else VisualizerSkeleton(c).create_visualization, 
                        (rgb_dir, all_json_paths, output_dir, metadata, state["depth_maps"]))),
            ("Dataset Exporter",     lambda c: (DatasetExporter(c).export,        (output_dir, config))),
        ]

        for idx, (name, factory) in enumerate(steps):
            if not _is_processing:
                _log("Pipeline stopped by user.", "warning")
                return

            _status(name, "running")
            _log(f"[{name}] Starting…")
            t0 = time.time()

            try:
                func, args = factory(config)
                
                # Dynamic arg injection for Visualizer
                if "Visualizer" in name:
                    args = (rgb_dir, all_json_paths, output_dir, metadata, state["depth_maps"])
                    
                res = func(*args)

                # After RGB Extractor runs, load metadata so every later step gets it
                if name == "RGB Extractor":
                    with open(meta_path, "r") as f:
                        metadata.update(json.load(f))
                        
                if name == "Task Recognizer" and isinstance(res, str):
                    action_json = res

                if name == "Semantic Action Engine" and isinstance(res, str):
                    all_json_paths["semantic"] = res

                if name == "Depth Estimator":
                    # Capture the in-memory depth maps (4th return value)
                    if isinstance(res, tuple) and len(res) == 4:
                        state["depth_maps"] = res[3]

                if "Visualizer" in name and isinstance(res, str):
                    state["visualization_video"] = res

                elapsed = time.time() - t0
                _log(f"[{name}] Done in {elapsed:.1f}s", "success")
                _status(name, "completed", f"{elapsed:.1f}s")

            except Exception as exc:
                _log(f"[{name}] FAILED — {exc}", "error")
                _status(name, "failed", str(exc))
                _is_processing = False
                return

        _log("Pipeline completely finished!", "success")
        session_name = os.path.basename(os.path.normpath(output_dir))
        visualization_path = None
        if state.get("visualization_video") and os.path.exists(state["visualization_video"]):
            vid_base = os.path.basename(state["visualization_video"])
            visualization_path = f"/output/{session_name}/{vid_base}"
        socketio.emit("pipeline_complete", {
            "success": True,
            "session_name": session_name,
            "visualization_path": visualization_path,
        })

    except Exception as exc:
        _log(f"Fatal pipeline error: {exc}", "error")
    finally:
        _is_processing = False


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file in request'}), 400
    f = request.files['video']
    if not f.filename:
        return jsonify({'error': 'Empty filename'}), 400
    filename = secure_filename(f.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    f.save(filepath)
    # Return the absolute path so the pipeline can open it
    return jsonify({'success': True,
                    'filepath': os.path.abspath(filepath),
                    'filename': filename})


@app.route('/start_pipeline', methods=['POST'])
def start_pipeline():
    global _processing_thread, _is_processing
    data = request.get_json(force=True)
    video_path = data.get('video_path', '')
    skeleton_only = data.get('skeleton_only', False)

    if not video_path or not os.path.isfile(video_path):
        return jsonify({'error': f'Video not found: {video_path}'}), 400

    if _is_processing:
        return jsonify({'error': 'Pipeline already running'}), 409

    base_name  = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join('output', base_name)
    
    counter = 2
    while os.path.exists(output_dir):
        output_dir = os.path.join('output', f"{base_name}_{counter}")
        counter += 1

    _is_processing = True
    _processing_thread = threading.Thread(
        target=run_pipeline,
        args=(video_path, output_dir, skeleton_only),
        daemon=True
    )
    _processing_thread.start()
    return jsonify({'success': True, 'output_dir': output_dir})


@app.route('/stop_pipeline', methods=['POST'])
def stop_pipeline():
    global _is_processing
    _is_processing = False
    return jsonify({'success': True})


@app.route('/output/<path:filename>')
def serve_output(filename):
    return send_from_directory(os.path.abspath('output'), filename)


@app.route('/download_export/<path:session_name>')
def download_export(session_name):
    session_dir = os.path.abspath(os.path.join('output', session_name))
    if not os.path.isdir(session_dir):
        return jsonify({'error': f'Session not found: {session_name}'}), 404

    zip_name = f"{session_name}_export.zip"
    zip_path = os.path.join(session_dir, zip_name)

    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(session_dir):
            for file in files:
                if file == zip_name:
                    continue
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, session_dir)
                zf.write(full_path, rel_path)

    return send_file(zip_path, as_attachment=True, download_name=zip_name)


# ── Server entry point ─────────────────────────────────────────────────────────

def start_server(port: int = 5000):
    import webbrowser
    url = f"http://127.0.0.1:{port}"

    print("\n" + "=" * 60)
    print("  🚀  OPEN HAND INTELLIGENCE — AI Platform")
    print("=" * 60)
    print(f"  Web UI        : {url}")
    print(f"  Device        : CPU")
    print(f"  Lazy Loading  : Enabled (models load on demand)")
    print("=" * 60 + "\n")

    # Suppress Werkzeug request noise
    logging.getLogger('werkzeug').setLevel(logging.ERROR)

    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    port = int(os.environ.get('PORT', 5000))
    socketio.run(app, host='0.0.0.0', port=port,
                 debug=False, use_reloader=False,
                 allow_unsafe_werkzeug=True)


if __name__ == '__main__':
    start_server()
