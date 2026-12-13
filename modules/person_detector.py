"""Pretrained YOLO person detection module using Ultralytics."""

import os
from pathlib import Path
import tempfile
from typing import Dict, List, Optional

import cv2
import numpy as np


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "yolov8n.pt"
PERSON_CLASS_ID = 0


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


class PersonDetector:
    """Detects only people (COCO class 0) in video frames using a pretrained YOLO model."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.4,
        allow_download: bool = True,
    ) -> None:
        """Load the pretrained YOLO model from disk (or download standard weights if allowed)."""
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.confidence_threshold = float(confidence_threshold)
        self.model_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.model_path.exists() and not allow_download:
            raise FileNotFoundError(
                f"YOLO model file not found at '{self.model_path}'. "
                "Please place a pretrained weights file (e.g., yolov8n.pt) in the models/ folder."
            )

        _ensure_accessible_yolo_config_dir()
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is not installed. Run 'pip install ultralytics' first."
            ) from exc

        try:
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            raise FileNotFoundError(
                f"Failed to load YOLO model from '{self.model_path}': {exc}"
            ) from exc

    def detect_people(self, frame: np.ndarray) -> List[Dict]:
        """Detect people in a BGR frame and return bounding boxes with confidence scores."""
        if frame is None or frame.size == 0:
            return []

        results = self.model.predict(
            source=frame,
            classes=[PERSON_CLASS_ID],
            conf=self.confidence_threshold,
            verbose=False,
        )

        detections: List[Dict] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_list = boxes.xyxy.cpu().numpy()
        conf_list = boxes.conf.cpu().numpy()
        cls_list = boxes.cls.cpu().numpy()

        for xyxy, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
            if int(cls_id) != PERSON_CLASS_ID:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": round(float(conf), 4),
                    "class_id": PERSON_CLASS_ID,
                }
            )

        return detections

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """Draw person bounding boxes and confidence labels on a copy of the frame."""
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["confidence"]
            label = f"Person {conf:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 83), 2)
            label_y = max(y1 - 10, 20)
            cv2.putText(
                annotated,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 83),
                2,
                cv2.LINE_AA,
            )
        return annotated
