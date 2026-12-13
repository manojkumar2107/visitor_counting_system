"""Virtual counting line and basic rule-based crowd movement monitoring module."""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def format_video_timestamp(seconds: float) -> str:
    """Format elapsed video seconds as MM:SS (or HH:MM:SS for videos >= 1 hour)."""
    total_secs = max(0, int(round(seconds)))
    hours, remainder = divmod(total_secs, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class LineCounter:
    """Detects when tracked people cross a virtual line and computes occupancy analytics."""

    def __init__(
        self,
        line_start: Tuple[int, int],
        line_end: Tuple[int, int],
        entry_direction: str = "down",
        deadzone_px: float = 4.0,
        cooldown_frames: int = 5,
        initial_occupancy: int = 0,
    ) -> None:
        """Configure the virtual counting line, entry direction, and initial occupancy.

        Args:
            line_start: (x, y) starting pixel coordinate of the virtual line.
            line_end: (x, y) ending pixel coordinate of the virtual line.
            entry_direction: Which crossing direction counts as 'entry':
                'down', 'up', 'right', or 'left'. The opposite direction counts as 'exit'.
            deadzone_px: Minimum perpendicular distance (pixels) from the line before
                a person's side is confirmed, preventing jitter double-counts.
            cooldown_frames: Minimum frames between consecutive crossing events for the same ID.
            initial_occupancy: Number of people already inside the area at video start (t=0).
        """
        self.line_start = (int(line_start[0]), int(line_start[1]))
        self.line_end = (int(line_end[0]), int(line_end[1]))

        normalized_dir = entry_direction.strip().lower()
        if normalized_dir not in ("down", "up", "right", "left"):
            raise ValueError(
                f"Invalid entry_direction '{entry_direction}'. Choose from: down, up, right, left."
            )
        if int(initial_occupancy) < 0:
            raise ValueError("initial_occupancy must be 0 or greater.")

        self.entry_direction = normalized_dir
        self.deadzone_px = float(deadzone_px)
        self.cooldown_frames = int(cooldown_frames)
        self.initial_occupancy = int(initial_occupancy)

        # Unit vector and perpendicular length for signed distance calculation
        dx = float(self.line_end[0] - self.line_start[0])
        dy = float(self.line_end[1] - self.line_start[1])
        self._line_length = float(np.hypot(dx, dy))
        if self._line_length == 0.0:
            raise ValueError("line_start and line_end must be distinct points.")

        # Determine which sign change corresponds to 'entry'
        self._entry_sign_transition = self._compute_entry_sign_transition()

        # Counts and occupancy analytics state
        self.total_entries: int = 0
        self.total_exits: int = 0
        self._current_occupancy: int = self.initial_occupancy
        self.peak_occupancy: int = self.initial_occupancy
        self.peak_occupancy_timestamp: str = "00:00"
        self.peak_occupancy_seconds: float = 0.0
        self.lowest_occupancy: int = self.initial_occupancy
        self.inconsistency_count: int = 0
        self.inconsistency_events: List[Dict] = []
        self.occupancy_history: List[Dict] = [
            {
                "video_seconds": 0.0,
                "video_timestamp": "00:00",
                "occupancy": self.initial_occupancy,
                "event_type": "initial",
            }
        ]

        # Per-ID crossing state
        self._last_confirmed_side: Dict[int, int] = {}
        self._last_event_frame: Dict[int, int] = {}
        self._track_positions: Dict[int, List[Tuple[int, int]]] = {}
        self._frame_counter: int = 0

    def _compute_entry_sign_transition(self) -> Tuple[int, int]:
        """Return (from_side, to_side) signed-distance transition that represents an entry."""
        mid_x = (self.line_start[0] + self.line_end[0]) / 2.0
        mid_y = (self.line_start[1] + self.line_end[1]) / 2.0

        step = {
            "down": (0.0, 10.0),
            "up": (0.0, -10.0),
            "right": (10.0, 0.0),
            "left": (-10.0, 0.0),
        }[self.entry_direction]

        after_dist = self._signed_distance((mid_x + step[0], mid_y + step[1]))
        if after_dist == 0.0:
            return (-1, 1)
        to_side = 1 if after_dist > 0 else -1
        from_side = -to_side
        return (from_side, to_side)

    def _signed_distance(self, point: Tuple[float, float]) -> float:
        """Compute signed perpendicular distance from point to the virtual line."""
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        px, py = point
        return ((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)) / self._line_length

    def _is_within_segment_span(self, point: Tuple[float, float], pad_px: float = 30.0) -> bool:
        """Check whether the point projects onto the finite line segment (with padding)."""
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        px, py = point
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        proj = ((px - x1) * dx + (py - y1) * dy) / (self._line_length ** 2)
        pad_ratio = pad_px / self._line_length
        return -pad_ratio <= proj <= (1.0 + pad_ratio)

    @property
    def current_occupancy(self) -> int:
        """Return Current Occupancy (never negative; exits at zero are flagged)."""
        return self._current_occupancy

    @property
    def net_footfall(self) -> int:
        """Return Net Footfall = Total Entries - Total Exits."""
        return self.total_entries - self.total_exits

    @property
    def total_movements(self) -> int:
        """Return Total People Movements = Total Entries + Total Exits."""
        return self.total_entries + self.total_exits

    @property
    def entry_exit_ratio(self) -> Optional[float]:
        """Return Total Entries / Total Exits, or None when Total Exits is 0."""
        if self.total_exits == 0:
            return None
        return round(self.total_entries / self.total_exits, 2)

    def get_statistics(self) -> Dict:
        """Return complete visitor counting and occupancy analytics."""
        return {
            "initial_occupancy": self.initial_occupancy,
            "total_entries": self.total_entries,
            "total_exits": self.total_exits,
            "current_occupancy": self.current_occupancy,
            "peak_occupancy": self.peak_occupancy,
            "peak_occupancy_timestamp": self.peak_occupancy_timestamp,
            "peak_occupancy_seconds": round(self.peak_occupancy_seconds, 2),
            "lowest_occupancy": self.lowest_occupancy,
            "net_footfall": self.net_footfall,
            "total_movements": self.total_movements,
            "entry_exit_ratio": self.entry_exit_ratio,
            "inconsistency_count": self.inconsistency_count,
            "inconsistency_events": list(self.inconsistency_events),
        }

    def update(
        self,
        tracked_people: List[Dict],
        timestamp_str: Optional[str] = None,
        video_seconds: float = 0.0,
    ) -> List[Dict]:
        """Update line-crossing state for all tracked people in the current frame.

        Updates occupancy, peak occupancy (with video timestamp), lowest occupancy,
        and occupancy history immediately after every valid entry or exit event.
        """
        self._frame_counter += 1
        new_events: List[Dict] = []

        for person in tracked_people:
            track_id = int(person["tracking_id"])
            center = person["center"]

            trail = self._track_positions.setdefault(track_id, [])
            trail.append(center)
            if len(trail) > 20:
                trail.pop(0)

            dist = self._signed_distance(center)
            if abs(dist) <= self.deadzone_px:
                continue

            current_side = 1 if dist > 0 else -1

            if track_id not in self._last_confirmed_side:
                self._last_confirmed_side[track_id] = current_side
                continue

            previous_side = self._last_confirmed_side[track_id]
            if current_side == previous_side:
                continue

            self._last_confirmed_side[track_id] = current_side

            if not self._is_within_segment_span(center):
                continue

            last_frame = self._last_event_frame.get(track_id, -self.cooldown_frames - 1)
            if (self._frame_counter - last_frame) < self.cooldown_frames:
                continue

            video_ts = format_video_timestamp(video_seconds)
            if (previous_side, current_side) == self._entry_sign_transition:
                event_type = "entry"
                self.total_entries += 1
                self._current_occupancy += 1
            else:
                event_type = "exit"
                self.total_exits += 1
                if self._current_occupancy <= 0:
                    self.inconsistency_count += 1
                    self.inconsistency_events.append(
                        {
                            "tracking_id": track_id,
                            "video_timestamp": video_ts,
                            "video_seconds": round(float(video_seconds), 2),
                            "message": (
                                f"Exit detected for ID #{track_id} at {video_ts} while occupancy was 0. "
                                "Check initial occupancy or counting line direction."
                            ),
                        }
                    )
                    self._current_occupancy = 0
                else:
                    self._current_occupancy -= 1

            self._last_event_frame[track_id] = self._frame_counter

            # Update occupancy analytics immediately after this valid event
            occ_now = self._current_occupancy
            if occ_now > self.peak_occupancy:
                self.peak_occupancy = occ_now
                self.peak_occupancy_timestamp = video_ts
                self.peak_occupancy_seconds = float(video_seconds)
            if occ_now < self.lowest_occupancy:
                self.lowest_occupancy = occ_now

            self.occupancy_history.append(
                {
                    "video_seconds": round(float(video_seconds), 2),
                    "video_timestamp": video_ts,
                    "occupancy": occ_now,
                    "event_type": event_type,
                }
            )

            new_events.append(
                {
                    "tracking_id": track_id,
                    "event": event_type,
                    "timestamp": timestamp_str,
                    "video_timestamp": video_ts,
                    "video_seconds": round(float(video_seconds), 2),
                    "occupancy_after": occ_now,
                }
            )

        return new_events

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw the virtual counting line, motion trails, and live counter HUD."""
        annotated = frame.copy()

        for trail in self._track_positions.values():
            if len(trail) >= 2:
                pts = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts], isClosed=False, color=(255, 180, 0), thickness=2)

        cv2.line(annotated, self.line_start, self.line_end, (0, 0, 255), 3)
        cv2.circle(annotated, self.line_start, 6, (255, 255, 255), -1)
        cv2.circle(annotated, self.line_end, 6, (255, 255, 255), -1)

        mid_x = int((self.line_start[0] + self.line_end[0]) / 2)
        mid_y = int((self.line_start[1] + self.line_end[1]) / 2)
        cv2.putText(
            annotated,
            f"Counting Line (Entry: {self.entry_direction.upper()})",
            (max(10, mid_x - 140), max(25, mid_y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        overlay = annotated.copy()
        cv2.rectangle(overlay, (10, 10), (310, 132), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.7, annotated, 0.3, 0, annotated)

        cv2.putText(
            annotated,
            f"Entries: {self.total_entries}",
            (22, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 230, 118),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            f"Exits:   {self.total_exits}",
            (22, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (82, 82, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            f"Occupancy: {self.current_occupancy}",
            (22, 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 215, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            f"Peak: {self.peak_occupancy} (@ {self.peak_occupancy_timestamp})",
            (22, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        return annotated


class CrowdMovementMonitor:
    """Rule-based crowd density and movement threshold monitor using tracked positions.

    Note: This uses explicit speed, linger-duration, and simultaneous-headcount thresholds
    rather than machine-learning abnormal behavior classification.
    """

    def __init__(
        self,
        high_density_threshold: int = 5,
        speed_threshold_px_per_sec: float = 250.0,
        linger_seconds_threshold: float = 8.0,
        linger_radius_px: float = 18.0,
    ) -> None:
        self.high_density_threshold = int(high_density_threshold)
        self.speed_threshold_px_per_sec = float(speed_threshold_px_per_sec)
        self.linger_seconds_threshold = float(linger_seconds_threshold)
        self.linger_radius_px = float(linger_radius_px)

        self.max_detected_density: int = 0
        self.alerts: List[Dict] = []

        self._prev_positions: Dict[int, Tuple[Tuple[int, int], float]] = {}
        self._anchor_positions: Dict[int, Tuple[Tuple[int, int], float]] = {}
        self._last_speed_alert_sec: Dict[int, float] = {}
        self._linger_alerted_ids: set = set()
        self._density_alert_active: bool = False

    def update(self, tracked_people: List[Dict], video_seconds: float) -> List[Dict]:
        """Evaluate tracked people positions in the current frame against configured thresholds."""
        new_alerts: List[Dict] = []
        people_count = len(tracked_people)
        if people_count > self.max_detected_density:
            self.max_detected_density = people_count

        video_ts = format_video_timestamp(video_seconds)

        # 1. Simultaneous crowd density threshold check
        if people_count >= self.high_density_threshold:
            if not self._density_alert_active:
                alert = {
                    "alert_type": "high_density",
                    "video_timestamp": video_ts,
                    "video_seconds": round(float(video_seconds), 2),
                    "tracking_id": None,
                    "details": (
                        f"Detected {people_count} people simultaneously "
                        f"(threshold: {self.high_density_threshold})."
                    ),
                }
                self.alerts.append(alert)
                new_alerts.append(alert)
                self._density_alert_active = True
        else:
            self._density_alert_active = False

        # 2. Basic tracked-position movement checks (rapid displacement & stationary linger)
        for person in tracked_people:
            track_id = int(person["tracking_id"])
            center = person["center"]

            if track_id in self._prev_positions:
                prev_center, prev_sec = self._prev_positions[track_id]
                dt = float(video_seconds) - prev_sec
                if dt > 0.0:
                    dist = float(np.hypot(center[0] - prev_center[0], center[1] - prev_center[1]))
                    speed = dist / dt
                    last_alert = self._last_speed_alert_sec.get(track_id, -999.0)
                    if speed >= self.speed_threshold_px_per_sec and (video_seconds - last_alert) >= 3.0:
                        alert = {
                            "alert_type": "rapid_movement",
                            "video_timestamp": video_ts,
                            "video_seconds": round(float(video_seconds), 2),
                            "tracking_id": track_id,
                            "details": (
                                f"ID #{track_id} exceeded speed threshold "
                                f"({speed:.0f} px/s >= {self.speed_threshold_px_per_sec:.0f} px/s)."
                            ),
                        }
                        self.alerts.append(alert)
                        new_alerts.append(alert)
                        self._last_speed_alert_sec[track_id] = float(video_seconds)

            self._prev_positions[track_id] = (center, float(video_seconds))

            if track_id not in self._anchor_positions:
                self._anchor_positions[track_id] = (center, float(video_seconds))
            else:
                anchor_center, anchor_sec = self._anchor_positions[track_id]
                anchor_dist = float(
                    np.hypot(center[0] - anchor_center[0], center[1] - anchor_center[1])
                )
                if anchor_dist > self.linger_radius_px:
                    self._anchor_positions[track_id] = (center, float(video_seconds))
                elif (
                    track_id not in self._linger_alerted_ids
                    and (float(video_seconds) - anchor_sec) >= self.linger_seconds_threshold
                ):
                    alert = {
                        "alert_type": "stationary_linger",
                        "video_timestamp": video_ts,
                        "video_seconds": round(float(video_seconds), 2),
                        "tracking_id": track_id,
                        "details": (
                            f"ID #{track_id} remained within {self.linger_radius_px:.0f}px "
                            f"for {self.linger_seconds_threshold:.1f}s."
                        ),
                    }
                    self.alerts.append(alert)
                    new_alerts.append(alert)
                    self._linger_alerted_ids.add(track_id)

        return new_alerts
