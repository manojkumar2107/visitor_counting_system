"""JSONL event logger module for recording visitor entry and exit events."""

from datetime import datetime
import json
from pathlib import Path
from typing import Dict, List, Optional


DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "events.jsonl"


class EventLogger:
    """Appends and reads visitor entry/exit events in JSON Lines (.jsonl) format."""

    def __init__(self, log_path: Optional[str] = None) -> None:
        """Initialize the JSONL log file path and ensure its directory exists."""
        self.log_path = Path(log_path) if log_path else DEFAULT_LOG_PATH
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            self.log_path.touch()

    def log_event(
        self,
        tracking_id: int,
        event_type: str,
        timestamp: Optional[str] = None,
        video_name: Optional[str] = None,
        video_timestamp: Optional[str] = None,
        occupancy: Optional[int] = None,
        session_id: Optional[int] = None,
    ) -> Dict:
        """Write a single entry/exit event as one JSON object line."""
        normalized_event = event_type.strip().lower()
        if normalized_event not in ("entry", "exit"):
            raise ValueError(
                f"Invalid event_type '{event_type}'. Expected 'entry' or 'exit'."
            )

        record: Dict = {
            "tracking_id": int(tracking_id),
            "event": normalized_event,
            "timestamp": timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        if session_id is not None:
            record["session_id"] = int(session_id)
        if video_timestamp is not None:
            record["video_timestamp"] = video_timestamp
        if occupancy is not None:
            record["occupancy"] = int(occupancy)
        if video_name:
            record["video_name"] = video_name

        with self.log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record) + "\n")

        return record

    def read_events(self, limit: Optional[int] = None) -> List[Dict]:
        """Read logged events from the JSONL file (most recent first if limited)."""
        if not self.log_path.exists():
            return []

        events: List[Dict] = []
        with self.log_path.open("r", encoding="utf-8") as log_file:
            for line in log_file:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    events.append(json.loads(stripped))
                except json.JSONDecodeError:
                    continue

        if limit is not None and limit > 0:
            return list(reversed(events[-limit:]))
        return events

    def clear_logs(self) -> None:
        """Clear all recorded lines from the JSONL log file."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")
