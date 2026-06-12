"""
RGB Frame Extractor — reads an input video, extracts every frame as a
numbered JPEG, copies the video stream to rgb.mp4, and writes a full
metadata.json with per-frame timestamps.

Standalone test:
    python modules/rgb_extractor.py --video test.mp4 --output output/test_session/
"""

import argparse
import json
import os
import sys
import warnings
from datetime import datetime, timezone

import cv2
import numpy as np
from tqdm import tqdm

# ── Allow imports when run from the project root ──────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import Config
from modules.video_writer_utils import FallbackVideoWriter, ensure_video_exists
from modules.live_stream import emit_live_frame


class RGBExtractor:
    """Extracts RGB frames, copies the source video, and writes metadata."""

    def __init__(self, config: Config):
        self.config = config

    # ── Public API ────────────────────────────────────────────────

    def extract(self, video_path: str) -> dict:
        """
        Run the full extraction pipeline on *video_path*.

        Returns a dict with:
            - 'rgb_frames_dir'  : path to the folder of JPEG frames
            - 'rgb_video_path'  : path to the copied rgb.mp4
            - 'metadata_path'   : path to metadata.json
            - 'frame_paths'     : list of individual JPEG paths written
            - 'total_frames'    : number of frames successfully extracted
        """
        # ── Validate input ────────────────────────────────────────
        if not os.path.isfile(video_path):
            raise FileNotFoundError(
                f"Video file not found: '{video_path}'. "
                "Please check the path and try again."
            )

        # ── Open video capture ────────────────────────────────────
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(
                f"OpenCV could not open the video file: '{video_path}'. "
                "The file may be corrupted or use an unsupported codec."
            )

        # ── Read metadata ─────────────────────────────────────────
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            probe_ok, probe_frame = cap.read()
            if probe_ok and probe_frame is not None:
                height, width = probe_frame.shape[:2]
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                cap.release()
                raise IOError("Could not determine video dimensions from the source file.")
        duration_seconds = round(total_frames / fps, 4) if fps > 0 else 0.0
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = (
            chr(fourcc_int & 0xFF)
            + chr((fourcc_int >> 8) & 0xFF)
            + chr((fourcc_int >> 16) & 0xFF)
            + chr((fourcc_int >> 24) & 0xFF)
        )

        print(f"  Source       : {os.path.basename(video_path)}")
        print(f"  Resolution   : {width}×{height}")
        print(f"  FPS          : {fps}")
        print(f"  Total Frames : {total_frames}")
        print(f"  Duration     : {duration_seconds:.2f}s")
        print(f"  Codec        : {codec}")

        # ── Prepare output directories ────────────────────────────
        output_dir = self.config.output_dir
        rgb_frames_dir = os.path.join(output_dir, "rgb_frames")
        os.makedirs(rgb_frames_dir, exist_ok=True)

        # ── Prepare VideoWriter for rgb.mp4 ──────────────────────
        rgb_video_path = os.path.join(output_dir, "rgb.mp4")
        writer = FallbackVideoWriter(rgb_video_path, fps, (width, height))

        # ── Frame-by-frame extraction ─────────────────────────────
        frame_paths: list[str] = []
        frame_timestamps: list[dict] = []
        extracted_count = 0
        skipped_count = 0
        preview_stride = max(1, int(getattr(self.config, "live_preview_stride", 20)))

        for frame_idx in tqdm(range(total_frames), desc="  Extracting frames", unit="frame", dynamic_ncols=True):
            ret, frame = cap.read()

            if not ret or frame is None:
                warnings.warn(
                    f"Corrupted or unreadable frame at index {frame_idx} — skipping.",
                    RuntimeWarning,
                )
                skipped_count += 1
                continue

            # Save JPEG frame  (5-digit zero-padded)
            frame_filename = f"frame_{frame_idx:05d}.jpg"
            frame_path = os.path.join(rgb_frames_dir, frame_filename)
            cv2.imwrite(frame_path, frame)
            frame_paths.append(frame_path)

            # Write to video copy
            writer.write(frame)

            if frame_idx % preview_stride == 0 or frame_idx == total_frames - 1:
                emit_live_frame(
                    "RGB Extractor",
                    frame,
                    caption=f"RGB extraction frame {frame_idx + 1}/{total_frames}",
                    frame_id=frame_idx,
                    progress=(frame_idx + 1) / max(1, total_frames),
                )

            # Record timestamp
            timestamp_ms = self._get_timestamp(frame_idx, fps)
            frame_timestamps.append(
                {"frame_id": frame_idx, "timestamp_ms": timestamp_ms}
            )

            extracted_count += 1

        cap.release()
        writer.close()

        if skipped_count > 0:
            print(f"  ⚠ Skipped {skipped_count} corrupted frame(s).")

        # ── Write metadata.json ───────────────────────────────────
        session_id = os.path.basename(os.path.normpath(output_dir))

        metadata = {
            "session_id": session_id,
            "source_video": os.path.basename(video_path),
            "total_frames": extracted_count,
            "fps": fps,
            "width": width,
            "height": height,
            "duration_seconds": duration_seconds,
            "codec": codec,
            "frame_timestamps": frame_timestamps,
            "processing_date": datetime.now(timezone.utc).isoformat(),
        }

        metadata_path = os.path.join(output_dir, "metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        if not ensure_video_exists(rgb_video_path, fallback_source=video_path):
            raise IOError(f"Could not create a playable RGB video at '{rgb_video_path}'.")

        print(f"  Frames saved : {extracted_count}")
        print(f"  Video copy   : {rgb_video_path}")
        print(f"  Metadata     : {metadata_path}")

        return {
            "rgb_frames_dir": rgb_frames_dir,
            "rgb_video_path": rgb_video_path,
            "metadata_path": metadata_path,
            "frame_paths": frame_paths,
            "total_frames": extracted_count,
        }

    # ── Private helpers ───────────────────────────────────────────

    @staticmethod
    def _get_timestamp(frame_idx: int, fps: float) -> float:
        """Convert a frame index to a millisecond timestamp."""
        if fps <= 0:
            return 0.0
        return round((frame_idx / fps) * 1000.0, 4)


# ── Standalone test ───────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RGB Extractor — standalone test for the extraction module."
    )
    parser.add_argument(
        "--video", type=str, required=True, help="Path to the input video file."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory (optional). If omitted, auto-creates "
        "output/<video_name>/ based on the video filename.",
    )
    args = parser.parse_args()

    # Auto-derive output folder from video filename if not specified
    if args.output:
        output_dir = args.output
    else:
        video_stem = os.path.splitext(os.path.basename(args.video))[0]
        output_dir = os.path.join("output", video_stem)

    config = Config(input_video_path=args.video, output_dir=output_dir)
    config.ensure_output_dir()

    print("=" * 60)
    print("  RGB Extractor — Standalone Test")
    print("=" * 60)
    print(f"  Video  : {args.video}")
    print(f"  Output : {output_dir}")

    extractor = RGBExtractor(config)
    result = extractor.extract(args.video)

    print("-" * 60)
    print("  Results:")
    print(f"    Frames directory : {result['rgb_frames_dir']}")
    print(f"    Video copy       : {result['rgb_video_path']}")
    print(f"    Metadata file    : {result['metadata_path']}")
    print(f"    Total frames     : {result['total_frames']}")
    print("=" * 60)
