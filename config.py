"""
Central configuration for the Open Hand Intelligence pipeline.
All tunable parameters live here so no module needs hardcoded values.
"""

import os


class Config:
    """Pipeline-wide configuration with sensible CPU-laptop defaults."""

    def __init__(self, input_video_path: str = "", **overrides):
        # ── Paths ──────────────────────────────────────────────
        self.input_video_path: str = input_video_path
        self.output_dir: str = "output/session_001/"

        # ── Execution Mode ─────────────────────────────────────────────
        # "FAST_ANALYSIS": No intermediate frames saved, purely in-memory.
        # "EXPORT_DATASET": Saves all intermediate RGB, Depth, and Viz frames.
        self.execution_mode: str = "FAST_ANALYSIS"

        # ── Video Processing ───────────────────────────────────
        self.frame_skip: int = 1          # 1 = process every frame

        # ── Hand Tracking (MediaPipe) ──────────────────────────
        self.max_hands: int = 2
        self.hand_detection_confidence: float = 0.7
        self.hand_tracking_confidence: float = 0.5

        # ── Object Detection (YOLOv11-nano) ─────────────────────
        self.yolo_model_name: str = "coco11"
        self.yolo_confidence: float = 0.35
        self.object_model_candidates: list[str] = ["coco11", "yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt"]
        self.recommended_object_model: str = "coco11"

        # ── Depth Estimation (Depth-Anything-V2-Small) ─────────
        self.depth_model_name: str = "depth-anything/Depth-Anything-V2-Small-hf"
        self.depth_inference_size: int = 256  # Downscale to this size before inference for massive CPU speedup
        self.depth_batch_size: int = 4        # Batch processing
        self.depth_skip_frames: int = 10       # Process every Nth frame, interpolate the rest (1 = no skip)

        # ── Interaction Analysis ───────────────────────────────
        self.iou_threshold: float = 0.2

        # ── Device ─────────────────────────────────────────────
        self.device: str = "cpu"

        # Apply any keyword overrides
        for key, value in overrides.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown config parameter: '{key}'")

    def ensure_output_dir(self):
        """Create the output directory tree if it does not exist."""
        os.makedirs(self.output_dir, exist_ok=True)

    def __repr__(self):
        fields = "\n".join(f"  {k} = {v!r}" for k, v in vars(self).items())
        return f"Config(\n{fields}\n)"
