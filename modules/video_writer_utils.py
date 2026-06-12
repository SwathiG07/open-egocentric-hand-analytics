"""Resilient video writer helpers for CPU-only export paths."""

from __future__ import annotations

import os
import shutil

import cv2
import imageio


class FallbackVideoWriter:
    """Try multiple backends so we still emit a playable video on Windows."""

    def __init__(self, output_path: str, fps: float, frame_size: tuple[int, int]):
        self.output_path = output_path
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.frame_size = (max(1, int(frame_size[0])), max(1, int(frame_size[1])))
        self.backend = None
        self.writer = None

        self._open()

    def _open(self) -> None:
        # First try imageio with libx264 because it guarantees browser playback and seekability (avc1)
        for codec in ("libx264", "mpeg4"):
            try:
                writer = imageio.get_writer(
                    self.output_path,
                    fps=self.fps,
                    codec=codec,
                    macro_block_size=None,
                )
                self.backend = "imageio"
                self.writer = writer
                return
            except Exception:
                continue

        # Fallback to OpenCV
        fourcc_candidates = ["avc1", "H264", "mp4v", "XVID", "MJPG"]
        ext = os.path.splitext(self.output_path)[1].lower()

        for code in fourcc_candidates:
            if ext == ".mp4" and code in {"XVID", "MJPG"}:
                continue
            writer = cv2.VideoWriter(
                self.output_path,
                cv2.VideoWriter_fourcc(*code),
                self.fps,
                self.frame_size,
            )
            if writer.isOpened():
                self.backend = "cv2"
                self.writer = writer
                return
            writer.release()

        raise RuntimeError(f"Unable to initialise a video writer for {self.output_path}")

    def write(self, frame_bgr):
        if self.backend == "cv2":
            self.writer.write(frame_bgr)
            return
        if self.backend == "imageio":
            rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            self.writer.append_data(rgb_frame)
            return
        raise RuntimeError("Video writer was not initialised")

    def close(self) -> None:
        if self.writer is None:
            return
        try:
            if self.backend == "cv2":
                self.writer.release()
            else:
                self.writer.close()
        finally:
            self.writer = None


def ensure_video_exists(output_path: str, fallback_source: str | None = None) -> bool:
    """Guarantee that a playable file exists, using a fallback source if needed."""
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        return True

    if fallback_source and os.path.exists(fallback_source) and os.path.getsize(fallback_source) > 0:
        shutil.copy2(fallback_source, output_path)
        return True

    return False
