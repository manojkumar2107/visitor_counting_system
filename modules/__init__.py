"""Modules package and end-to-end visitor counting & analytics pipeline coordinator."""

from datetime import datetime, timedelta
from pathlib import Path
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from modules.database import VisitorDatabase
from modules.event_logger import EventLogger
from modules.line_counter import (
    CrowdMovementMonitor,
    LineCounter,
    format_video_timestamp,
)
from modules.object_tracker import ObjectTracker
from modules.person_detector import PersonDetector
from modules.video_processor import VideoInfo, VideoProcessor


def compute_counting_line(
    width: int,
    height: int,
    orientation: str = "horizontal",
    position_ratio: float = 0.5,
):
    """Compute (line_start, line_end) pixel coordinates from orientation and ratio."""
    clamped_ratio = max(0.05, min(0.95, float(position_ratio)))
    if orientation == "vertical":
        x = int(round(width * clamped_ratio))
        return (x, 0), (x, height)
    y = int(round(height * clamped_ratio))
    return (0, y), (width, y)


def process_video(
    video_path: str,
    output_video_path: str,
    line_orientation: str = "horizontal",
    line_position_ratio: float = 0.5,
    entry_direction: str = "down",
    confidence_threshold: float = 0.4,
    initial_occupancy: int = 0,
    high_density_threshold: int = 5,
    speed_threshold_px_per_sec: float = 250.0,
    linger_seconds_threshold: float = 8.0,
    model_path: Optional[str] = None,
    db: Optional[VisitorDatabase] = None,
    logger: Optional[EventLogger] = None,
    progress_callback: Optional[
        Callable[[int, int, np.ndarray, Dict], None]
    ] = None,
) -> Dict:
    """Run people detection, ByteTrack tracking, line counting, crowd monitoring, and logging."""
    info: VideoInfo = VideoProcessor.get_video_info(video_path)
    line_start, line_end = compute_counting_line(
        info.width,
        info.height,
        orientation=line_orientation,
        position_ratio=line_position_ratio,
    )

    detector = PersonDetector(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
    )
    tracker = ObjectTracker(track_high_thresh=max(0.25, confidence_threshold))
    counter = LineCounter(
        line_start=line_start,
        line_end=line_end,
        entry_direction=entry_direction,
        initial_occupancy=initial_occupancy,
    )
    monitor = CrowdMovementMonitor(
        high_density_threshold=high_density_threshold,
        speed_threshold_px_per_sec=speed_threshold_px_per_sec,
        linger_seconds_threshold=linger_seconds_threshold,
    )

    database = db or VisitorDatabase()
    event_logger = logger or EventLogger()

    session_id = database.create_session(
        video_name=info.filename,
        fps=info.fps,
        resolution=info.resolution,
        duration_seconds=info.duration_seconds,
        processed_video_path=str(output_video_path),
        initial_occupancy=initial_occupancy,
        confidence_threshold=confidence_threshold,
    )

    session_start_dt = datetime.now()
    recorded_events: List[Dict] = []
    frames_processed = 0
    last_video_sec = 0.0

    writer = VideoProcessor.create_video_writer(
        output_path=str(output_video_path),
        fps=info.fps,
        width=info.width,
        height=info.height,
    )

    start_perf = time.perf_counter()
    try:
        for frame_idx, video_sec, frame in VideoProcessor.iter_frames(video_path):
            frames_processed += 1
            last_video_sec = float(video_sec)

            detections = detector.detect_people(frame)
            tracked_people = tracker.update(detections, frame=frame)

            event_dt = session_start_dt + timedelta(seconds=video_sec)
            timestamp_str = event_dt.strftime("%Y-%m-%d %H:%M:%S")

            new_events = counter.update(
                tracked_people,
                timestamp_str=timestamp_str,
                video_seconds=video_sec,
            )
            monitor.update(tracked_people, video_seconds=video_sec)

            for ev in new_events:
                database.insert_event(
                    tracking_id=ev["tracking_id"],
                    event_type=ev["event"],
                    timestamp=ev["timestamp"],
                    video_name=info.filename,
                    session_id=session_id,
                    video_timestamp=ev["video_timestamp"],
                    video_seconds=ev["video_seconds"],
                    occupancy_after=ev["occupancy_after"],
                )
                logged = event_logger.log_event(
                    tracking_id=ev["tracking_id"],
                    event_type=ev["event"],
                    timestamp=ev["timestamp"],
                    video_name=info.filename,
                    video_timestamp=ev["video_timestamp"],
                    occupancy=ev["occupancy_after"],
                    session_id=session_id,
                )
                recorded_events.append(logged)

            annotated = tracker.draw_tracks(frame, tracked_people)
            annotated = counter.draw(annotated)
            writer.write(annotated)

            if progress_callback is not None:
                total_frames = max(1, info.frame_count)
                progress_callback(
                    frame_idx + 1,
                    total_frames,
                    annotated,
                    counter.get_statistics(),
                )
    finally:
        writer.release()

    processing_time_seconds = round(max(0.001, time.perf_counter() - start_perf), 3)
    average_processing_fps = round(frames_processed / processing_time_seconds, 2)

    # Ensure occupancy history includes an end-of-video point for full timeline charting
    occupancy_history = list(counter.occupancy_history)
    end_sec = round(max(last_video_sec, float(info.duration_seconds)), 2)
    if end_sec > occupancy_history[-1]["video_seconds"]:
        occupancy_history.append(
            {
                "video_seconds": end_sec,
                "video_timestamp": format_video_timestamp(end_sec),
                "occupancy": counter.current_occupancy,
                "event_type": "end",
            }
        )

    stats = counter.get_statistics()
    stats["max_detected_density"] = monitor.max_detected_density
    stats["confidence_threshold"] = round(float(confidence_threshold), 2)
    stats["processing_time_seconds"] = processing_time_seconds
    stats["total_frames_processed"] = frames_processed
    stats["average_processing_fps"] = average_processing_fps
    stats["duration_seconds"] = info.duration_seconds

    all_alerts = list(monitor.alerts)
    for inc in counter.inconsistency_events:
        all_alerts.append(
            {
                "alert_type": "occupancy_inconsistency",
                "video_timestamp": inc["video_timestamp"],
                "video_seconds": inc["video_seconds"],
                "tracking_id": inc["tracking_id"],
                "details": inc["message"],
            }
        )

    database.insert_occupancy_points(session_id=session_id, points=occupancy_history)
    database.insert_crowd_alerts(session_id=session_id, alerts=all_alerts)
    database.update_session_stats(
        session_id=session_id,
        total_entries=stats["total_entries"],
        total_exits=stats["total_exits"],
        current_occupancy=stats["current_occupancy"],
        processed_video_path=str(output_video_path),
        initial_occupancy=stats["initial_occupancy"],
        peak_occupancy=stats["peak_occupancy"],
        peak_occupancy_time=stats["peak_occupancy_timestamp"],
        lowest_occupancy=stats["lowest_occupancy"],
        net_footfall=stats["net_footfall"],
        total_movements=stats["total_movements"],
        entry_exit_ratio=stats["entry_exit_ratio"],
        max_detected_density=stats["max_detected_density"],
        inconsistency_count=stats["inconsistency_count"],
        confidence_threshold=confidence_threshold,
        processing_time_seconds=processing_time_seconds,
        total_frames_processed=frames_processed,
        average_processing_fps=average_processing_fps,
    )

    return {
        "session_id": session_id,
        "video_info": info,
        "statistics": stats,
        "occupancy_history": occupancy_history,
        "crowd_alerts": all_alerts,
        "events": recorded_events,
        "output_video_path": str(Path(output_video_path)),
    }
