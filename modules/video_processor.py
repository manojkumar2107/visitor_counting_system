"""Video input, validation, metadata extraction, and frame I/O using OpenCV."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator, Tuple

import cv2
import numpy as np


SUPPORTED_EXTENSIONS = {".mp4", ".avi"}


class _BrowserMP4Writer:
    """Writes H.264 MP4 frames via PyAV so processed videos play directly in browsers."""

    def __init__(self, output_path: Path, fps: float, width: int, height: int) -> None:
        import av

        # H.264 yuv420p requires even width and height
        self.width = max(2, int(width) - (int(width) % 2))
        self.height = max(2, int(height) - (int(height) % 2))
        self._container = av.open(str(output_path), mode="w")
        fps_fraction = Fraction(max(1, int(round(fps * 100))), 100)
        self._stream = self._container.add_stream("libx264", rate=fps_fraction)
        self._stream.width = self.width
        self._stream.height = self.height
        self._stream.pix_fmt = "yuv420p"

    def write(self, frame_bgr: np.ndarray) -> None:
        """Encode and mux a single BGR frame."""
        import av

        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))

        av_frame = av.VideoFrame.from_ndarray(frame_bgr, format="bgr24")
        for packet in self._stream.encode(av_frame):
            self._container.mux(packet)

    def release(self) -> None:
        """Flush buffered encoder packets and close the output container."""
        try:
            for packet in self._stream.encode():
                self._container.mux(packet)
        finally:
            self._container.close()


@dataclass
class VideoInfo:
    """Stores basic metadata extracted from an uploaded CCTV video."""

    path: str
    filename: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration_seconds: float

    @property
    def resolution(self) -> str:
        """Return resolution formatted as 'WIDTHxHEIGHT'."""
        return f"{self.width}x{self.height}"


class VideoProcessor:
    """Reads CCTV video files, extracts frames, and writes annotated videos."""

    @staticmethod
    def validate_video(video_path: str) -> Path:
        """Validate that the video file exists, has a supported extension, and opens cleanly."""
        path = Path(video_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(
                f"Unsupported video format '{path.suffix}'. Supported formats: {supported}"
            )

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Unable to open video file (corrupted or unsupported codec): {video_path}")

        ret, _ = cap.read()
        cap.release()
        if not ret:
            raise ValueError(f"Video contains no readable frames: {video_path}")

        return path

    @classmethod
    def get_video_info(cls, video_path: str) -> VideoInfo:
        """Extract FPS, resolution, frame count, and duration from a video file."""
        path = cls.validate_video(video_path)
        cap = cv2.VideoCapture(str(path))
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0:
                fps = 25.0  # Safe fallback if video header omits FPS
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration_seconds = round(frame_count / fps, 2) if frame_count > 0 else 0.0
            return VideoInfo(
                path=str(path),
                filename=path.name,
                fps=round(fps, 2),
                width=width,
                height=height,
                frame_count=frame_count,
                duration_seconds=duration_seconds,
            )
        finally:
            cap.release()

    @classmethod
    def iter_frames(cls, video_path: str) -> Iterator[Tuple[int, float, np.ndarray]]:
        """Yield (frame_index, timestamp_seconds, frame_bgr) for each frame in the video."""
        info = cls.get_video_info(video_path)
        cap = cv2.VideoCapture(info.path)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video for frame extraction: {video_path}")

        frame_index = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                timestamp_seconds = frame_index / info.fps if info.fps > 0 else 0.0
                yield frame_index, timestamp_seconds, frame
                frame_index += 1
        finally:
            cap.release()

    @staticmethod
    def create_video_writer(
        output_path: str,
        fps: float,
        width: int,
        height: int,
        prefer_h264: bool = True,
    ) -> Any:
        """Create a video writer for saving processed output videos."""
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        safe_fps = fps if fps > 0 else 25.0

        if prefer_h264 and out_path.suffix.lower() == ".mp4":
            try:
                return _BrowserMP4Writer(out_path, safe_fps, width, height)
            except Exception:
                # Fall back to OpenCV VideoWriter if PyAV/libx264 is unavailable
                pass

        codec_candidates = ["mp4v", "XVID"] if out_path.suffix.lower() == ".mp4" else ["XVID", "mp4v"]

        for codec in codec_candidates:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(out_path), fourcc, safe_fps, (int(width), int(height)))
            if writer.isOpened():
                return writer
            writer.release()

        raise RuntimeError(f"Could not initialize VideoWriter for output path: {output_path}")
