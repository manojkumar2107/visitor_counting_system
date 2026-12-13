"""ByteTrack object tracking module for assigning temporary IDs to detected people."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Dict, List, Optional

import cv2
import numpy as np


def _ensure_accessible_yolo_config_dir() -> None:
    """Fall back to temp dir if the default Ultralytics config folder is not accessible."""
    if "YOLO_CONFIG_DIR" in os.environ:
        return
    default_cfg = Path.home() / "AppData" / "Roaming" / "Ultralytics" / "settings.json"
    try:
        default_cfg.exists()
    except PermissionError:
        fallback_dir = Path(tempfile.gettempdir()) / "Ultralytics"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(fallback_dir)


class _DetectionBatch:
    """Lightweight NumPy container matching the interface expected by Ultralytics BYTETracker."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: np.ndarray) -> "_DetectionBatch":
        return _DetectionBatch(self.xywh[mask], self.conf[mask], self.cls[mask])


class ObjectTracker:
    """Wraps ByteTrack to maintain temporary tracking IDs across video frames."""

    def __init__(
        self,
        track_high_thresh: float = 0.4,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.4,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        fuse_score: bool = True,
    ) -> None:
        """Initialize the ByteTrack tracker with beginner-friendly defaults."""
        _ensure_accessible_yolo_config_dir()
        from ultralytics.trackers.byte_tracker import BYTETracker

        self._tracker_cls = BYTETracker
        self._args = SimpleNamespace(
            track_high_thresh=float(track_high_thresh),
            track_low_thresh=float(track_low_thresh),
            new_track_thresh=float(new_track_thresh),
            track_buffer=int(track_buffer),
            match_thresh=float(match_thresh),
            fuse_score=bool(fuse_score),
        )
        self.tracker = self._tracker_cls(self._args)

    def reset(self) -> None:
        """Reset tracker state and temporary ID counter for a new video session."""
        self.tracker = self._tracker_cls(self._args)

    def update(
        self,
        detections: List[Dict],
        frame: Optional[np.ndarray] = None,
    ) -> List[Dict]:
        """Update ByteTrack with current frame detections and return tracked people."""
        if detections:
            xywh_rows = []
            conf_rows = []
            cls_rows = []
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                w = max(1.0, float(x2 - x1))
                h = max(1.0, float(y2 - y1))
                cx = float(x1) + w / 2.0
                cy = float(y1) + h / 2.0
                xywh_rows.append([cx, cy, w, h])
                conf_rows.append(float(det["confidence"]))
                cls_rows.append(float(det.get("class_id", 0)))

            batch = _DetectionBatch(
                xywh=np.array(xywh_rows, dtype=np.float32),
                conf=np.array(conf_rows, dtype=np.float32),
                cls=np.array(cls_rows, dtype=np.float32),
            )
        else:
            batch = _DetectionBatch(
                xywh=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
            )

        tracks = self.tracker.update(batch, img=frame)

        tracked_people: List[Dict] = []
        if tracks is None or len(tracks) == 0:
            return tracked_people

        for row in tracks:
            x1, y1, x2, y2, track_id, score = row[:6]
            ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
            cx = int(round((ix1 + ix2) / 2.0))
            cy = int(round((iy1 + iy2) / 2.0))
            tracked_people.append(
                {
                    "tracking_id": int(track_id),
                    "bbox": [ix1, iy1, ix2, iy2],
                    "confidence": round(float(score), 4),
                    "center": (cx, cy),
                }
            )

        return tracked_people

    @staticmethod
    def draw_tracks(frame: np.ndarray, tracked_people: List[Dict]) -> np.ndarray:
        """Draw bounding boxes, temporary tracking IDs, and center points on the frame."""
        annotated = frame.copy()
        for person in tracked_people:
            x1, y1, x2, y2 = person["bbox"]
            track_id = person["tracking_id"]
            conf = person["confidence"]
            cx, cy = person["center"]

            color = (0, 215, 255)  # Bright amber-gold for tracked people
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated, (cx, cy), 4, (0, 0, 255), -1)

            label = f"ID #{track_id} ({conf:.2f})"
            label_y = max(y1 - 10, 22)
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(
                annotated,
                (x1, label_y - text_h - 6),
                (x1 + text_w + 8, label_y + 4),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 4, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
        return annotated
