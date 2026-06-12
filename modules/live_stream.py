"""Shared live-preview emitter for the browser dashboard."""

from __future__ import annotations

import base64
import threading

import cv2

_EMITTER = None
_LOCK = threading.Lock()
_ALLOWED_FRAME_MODULES = {"Interaction Analyzer", "Visualizer"}


def set_emitter(emitter) -> None:
    """Register a Socket.IO-compatible emit callback."""
    global _EMITTER
    with _LOCK:
        _EMITTER = emitter


def emit_live_frame(
    module: str,
    frame_bgr,
    caption: str = "",
    frame_id: int | None = None,
    progress: float | None = None,
    extra: dict | None = None,
    max_width: int = 640,
    jpeg_quality: int = 72,
) -> None:
    """Emit a downscaled JPEG preview to the UI if an emitter is registered."""
    emitter = _EMITTER
    if emitter is None or frame_bgr is None or module not in _ALLOWED_FRAME_MODULES:
        return

    preview = frame_bgr
    height, width = preview.shape[:2]
    if max_width and width > max_width:
        scale = max_width / float(width)
        new_w = max(1, int(width * scale))
        new_h = max(1, int(height * scale))
        preview = cv2.resize(preview, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, buffer = cv2.imencode(
        ".jpg",
        preview,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(max(30, min(95, jpeg_quality)))],
    )
    if not ok:
        return

    payload = {
        "module": module,
        "caption": caption,
        "frame_id": frame_id,
        "image": "data:image/jpeg;base64," + base64.b64encode(buffer).decode("ascii"),
    }
    if progress is not None:
        payload["progress"] = progress
    if extra:
        payload.update(extra)

    try:
        emitter("live_frame", payload)
    except Exception:
        pass


def emit_live_annotation(
    module: str,
    message: str,
    frame_id: int | None = None,
    timestamp_ms: float | None = None,
    level: str = "info",
    extra: dict | None = None,
) -> None:
    """Emit a short textual annotation for the live event log."""
    emitter = _EMITTER
    if emitter is None:
        return

    payload = {
        "module": module,
        "message": message,
        "level": level,
        "frame_id": frame_id,
        "timestamp_ms": timestamp_ms,
    }
    if extra:
        payload.update(extra)

    try:
        emitter("live_annotation", payload)
    except Exception:
        pass


def emit_live_metric(
    module: str,
    metric_type: str,
    values: dict,
    frame_id: int | None = None,
    timestamp_ms: float | None = None,
) -> None:
    """Emit lightweight metric updates for the dashboard cards."""
    emitter = _EMITTER
    if emitter is None:
        return

    payload = {
        "module": module,
        "metric_type": metric_type,
        "values": values,
        "frame_id": frame_id,
        "timestamp_ms": timestamp_ms,
    }

    try:
        emitter("live_metric", payload)
    except Exception:
        pass
