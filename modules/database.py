"""SQLite database helper module for storing visitor sessions, events, and occupancy analytics."""

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Dict, Iterator, List, Optional


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "database" / "visitors.db"


class VisitorDatabase:
    """Manages SQLite persistence for visitor counting sessions, events, and analytics."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        """Initialize the database connection path and ensure tables/columns exist."""
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection and always close it after the transaction."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _ensure_columns(
        conn: sqlite3.Connection,
        table_name: str,
        columns_sql: Dict[str, str],
    ) -> None:
        """Safely add missing columns to existing SQLite tables without losing data."""
        existing = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table_name});").fetchall()
        }
        for col_name, col_def in columns_sql.items():
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def};")

    def initialize_database(self) -> None:
        """Create required database tables and migrate older schemas if needed."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_name TEXT NOT NULL,
                    fps REAL DEFAULT 0.0,
                    resolution TEXT DEFAULT '',
                    duration_seconds REAL DEFAULT 0.0,
                    initial_occupancy INTEGER DEFAULT 0,
                    total_entries INTEGER DEFAULT 0,
                    total_exits INTEGER DEFAULT 0,
                    current_occupancy INTEGER DEFAULT 0,
                    peak_occupancy INTEGER DEFAULT 0,
                    peak_occupancy_time TEXT DEFAULT '00:00',
                    lowest_occupancy INTEGER DEFAULT 0,
                    net_footfall INTEGER DEFAULT 0,
                    total_movements INTEGER DEFAULT 0,
                    entry_exit_ratio REAL,
                    max_detected_density INTEGER DEFAULT 0,
                    inconsistency_count INTEGER DEFAULT 0,
                    confidence_threshold REAL DEFAULT 0.4,
                    processing_time_seconds REAL DEFAULT 0.0,
                    total_frames_processed INTEGER DEFAULT 0,
                    average_processing_fps REAL DEFAULT 0.0,
                    processed_video_path TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS visitor_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    tracking_id INTEGER NOT NULL,
                    event_type TEXT NOT NULL CHECK (event_type IN ('entry', 'exit')),
                    timestamp TEXT NOT NULL,
                    video_timestamp TEXT DEFAULT '00:00',
                    video_seconds REAL DEFAULT 0.0,
                    occupancy_after INTEGER DEFAULT 0,
                    video_name TEXT DEFAULT '',
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS occupancy_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    video_seconds REAL NOT NULL,
                    video_timestamp TEXT NOT NULL,
                    occupancy INTEGER NOT NULL,
                    event_type TEXT DEFAULT 'initial',
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS crowd_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    alert_type TEXT NOT NULL,
                    video_timestamp TEXT NOT NULL,
                    video_seconds REAL DEFAULT 0.0,
                    tracking_id INTEGER,
                    details TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                """
            )

            # Backward-compatible migrations for existing databases
            self._ensure_columns(
                conn,
                "sessions",
                {
                    "initial_occupancy": "INTEGER DEFAULT 0",
                    "peak_occupancy": "INTEGER DEFAULT 0",
                    "peak_occupancy_time": "TEXT DEFAULT '00:00'",
                    "lowest_occupancy": "INTEGER DEFAULT 0",
                    "net_footfall": "INTEGER DEFAULT 0",
                    "total_movements": "INTEGER DEFAULT 0",
                    "entry_exit_ratio": "REAL",
                    "max_detected_density": "INTEGER DEFAULT 0",
                    "inconsistency_count": "INTEGER DEFAULT 0",
                    "confidence_threshold": "REAL DEFAULT 0.4",
                    "processing_time_seconds": "REAL DEFAULT 0.0",
                    "total_frames_processed": "INTEGER DEFAULT 0",
                    "average_processing_fps": "REAL DEFAULT 0.0",
                },
            )
            self._ensure_columns(
                conn,
                "visitor_events",
                {
                    "video_timestamp": "TEXT DEFAULT '00:00'",
                    "video_seconds": "REAL DEFAULT 0.0",
                    "occupancy_after": "INTEGER DEFAULT 0",
                },
            )

    def create_session(
        self,
        video_name: str,
        fps: float = 0.0,
        resolution: str = "",
        duration_seconds: float = 0.0,
        processed_video_path: str = "",
        initial_occupancy: int = 0,
        confidence_threshold: float = 0.4,
    ) -> int:
        """Create a new video processing session and return its ID."""
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        init_occ = int(initial_occupancy)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO sessions (
                    video_name, fps, resolution, duration_seconds,
                    initial_occupancy, current_occupancy, peak_occupancy,
                    lowest_occupancy, confidence_threshold, processed_video_path, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    video_name,
                    float(fps),
                    resolution,
                    float(duration_seconds),
                    init_occ,
                    init_occ,
                    init_occ,
                    init_occ,
                    float(confidence_threshold),
                    processed_video_path,
                    created_at,
                ),
            )
            return int(cursor.lastrowid)

    def update_session_stats(
        self,
        session_id: int,
        total_entries: int,
        total_exits: int,
        current_occupancy: int,
        processed_video_path: Optional[str] = None,
        initial_occupancy: Optional[int] = None,
        peak_occupancy: Optional[int] = None,
        peak_occupancy_time: Optional[str] = None,
        lowest_occupancy: Optional[int] = None,
        net_footfall: Optional[int] = None,
        total_movements: Optional[int] = None,
        entry_exit_ratio: Optional[float] = None,
        max_detected_density: Optional[int] = None,
        inconsistency_count: Optional[int] = None,
        confidence_threshold: Optional[float] = None,
        processing_time_seconds: Optional[float] = None,
        total_frames_processed: Optional[int] = None,
        average_processing_fps: Optional[float] = None,
    ) -> None:
        """Update summary counts, analytics, and processing info for an existing session."""
        fields: Dict[str, object] = {
            "total_entries": int(total_entries),
            "total_exits": int(total_exits),
            "current_occupancy": int(current_occupancy),
        }
        optional_map = {
            "processed_video_path": processed_video_path,
            "initial_occupancy": int(initial_occupancy) if initial_occupancy is not None else None,
            "peak_occupancy": int(peak_occupancy) if peak_occupancy is not None else None,
            "peak_occupancy_time": peak_occupancy_time,
            "lowest_occupancy": int(lowest_occupancy) if lowest_occupancy is not None else None,
            "net_footfall": int(net_footfall) if net_footfall is not None else None,
            "total_movements": int(total_movements) if total_movements is not None else None,
            "entry_exit_ratio": float(entry_exit_ratio) if entry_exit_ratio is not None else None,
            "max_detected_density": (
                int(max_detected_density) if max_detected_density is not None else None
            ),
            "inconsistency_count": (
                int(inconsistency_count) if inconsistency_count is not None else None
            ),
            "confidence_threshold": (
                round(float(confidence_threshold), 2)
                if confidence_threshold is not None
                else None
            ),
            "processing_time_seconds": (
                round(float(processing_time_seconds), 3)
                if processing_time_seconds is not None
                else None
            ),
            "total_frames_processed": (
                int(total_frames_processed) if total_frames_processed is not None else None
            ),
            "average_processing_fps": (
                round(float(average_processing_fps), 2)
                if average_processing_fps is not None
                else None
            ),
        }
        for key, value in optional_map.items():
            if value is not None:
                fields[key] = value
        if entry_exit_ratio is None:
            fields["entry_exit_ratio"] = None

        assignments = ", ".join(f"{col} = ?" for col in fields.keys())
        values = list(fields.values()) + [int(session_id)]

        with self._connect() as conn:
            conn.execute(f"UPDATE sessions SET {assignments} WHERE id = ?;", values)

    def insert_event(
        self,
        tracking_id: int,
        event_type: str,
        timestamp: Optional[str] = None,
        video_name: str = "",
        session_id: Optional[int] = None,
        video_timestamp: str = "00:00",
        video_seconds: float = 0.0,
        occupancy_after: int = 0,
    ) -> int:
        """Insert an entry or exit event and return the new row ID."""
        normalized_event = event_type.strip().lower()
        if normalized_event not in ("entry", "exit"):
            raise ValueError(
                f"Invalid event_type '{event_type}'. Expected 'entry' or 'exit'."
            )

        event_timestamp = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO visitor_events (
                    session_id, tracking_id, event_type, timestamp,
                    video_timestamp, video_seconds, occupancy_after, video_name
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    session_id,
                    int(tracking_id),
                    normalized_event,
                    event_timestamp,
                    video_timestamp,
                    float(video_seconds),
                    int(occupancy_after),
                    video_name,
                ),
            )
            return int(cursor.lastrowid)

    def insert_occupancy_points(self, session_id: int, points: List[Dict]) -> None:
        """Bulk insert occupancy history snapshots for a processed session."""
        if not points:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO occupancy_history (
                    session_id, video_seconds, video_timestamp, occupancy, event_type
                )
                VALUES (?, ?, ?, ?, ?);
                """,
                [
                    (
                        int(session_id),
                        float(p.get("video_seconds", 0.0)),
                        str(p.get("video_timestamp", "00:00")),
                        int(p.get("occupancy", 0)),
                        str(p.get("event_type", "initial")),
                    )
                    for p in points
                ],
            )

    def insert_crowd_alerts(self, session_id: int, alerts: List[Dict]) -> None:
        """Bulk insert rule-based crowd monitoring alerts for a session."""
        if not alerts:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO crowd_alerts (
                    session_id, alert_type, video_timestamp, video_seconds, tracking_id, details
                )
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        int(session_id),
                        str(a["alert_type"]),
                        str(a["video_timestamp"]),
                        float(a.get("video_seconds", 0.0)),
                        int(a["tracking_id"]) if a.get("tracking_id") is not None else None,
                        str(a["details"]),
                    )
                    for a in alerts
                ],
            )

    def get_all_events(
        self,
        limit: Optional[int] = None,
        session_id: Optional[int] = None,
    ) -> List[Dict]:
        """Fetch recorded visitor events ordered from newest to oldest."""
        query = """
            SELECT id, session_id, tracking_id, event_type, timestamp,
                   video_timestamp, video_seconds, occupancy_after, video_name
            FROM visitor_events
        """
        params: List = []

        if session_id is not None:
            query += " WHERE session_id = ?"
            params.append(int(session_id))

        query += " ORDER BY id DESC"

        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def get_occupancy_history(self, session_id: Optional[int] = None) -> List[Dict]:
        """Fetch stored occupancy history points ordered chronologically."""
        query = """
            SELECT id, session_id, video_seconds, video_timestamp, occupancy, event_type
            FROM occupancy_history
        """
        params: List = []
        if session_id is not None:
            query += " WHERE session_id = ?"
            params.append(int(session_id))
        query += " ORDER BY session_id ASC, video_seconds ASC, id ASC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def get_crowd_alerts(self, session_id: Optional[int] = None) -> List[Dict]:
        """Fetch rule-based crowd movement/density alerts."""
        query = """
            SELECT id, session_id, alert_type, video_timestamp, video_seconds, tracking_id, details
            FROM crowd_alerts
        """
        params: List = []
        if session_id is not None:
            query += " WHERE session_id = ?"
            params.append(int(session_id))
        query += " ORDER BY id DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def get_all_sessions(self) -> List[Dict]:
        """Fetch all processed video sessions ordered from newest to oldest."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, video_name, fps, resolution, duration_seconds,
                       initial_occupancy, total_entries, total_exits, current_occupancy,
                       peak_occupancy, peak_occupancy_time, lowest_occupancy,
                       net_footfall, total_movements, entry_exit_ratio,
                       max_detected_density, inconsistency_count, confidence_threshold, processing_time_seconds,
                       total_frames_processed, average_processing_fps,
                       processed_video_path, created_at
                FROM sessions
                ORDER BY id DESC;
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def get_session(self, session_id: int) -> Optional[Dict]:
        """Fetch a single session record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, video_name, fps, resolution, duration_seconds,
                       initial_occupancy, total_entries, total_exits, current_occupancy,
                       peak_occupancy, peak_occupancy_time, lowest_occupancy,
                       net_footfall, total_movements, entry_exit_ratio,
                       max_detected_density, inconsistency_count, confidence_threshold, processing_time_seconds,
                       total_frames_processed, average_processing_fps,
                       processed_video_path, created_at
                FROM sessions
                WHERE id = ?;
                """,
                (int(session_id),),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def _compute_single_session_metrics(session: Optional[Dict], events_asc: List[Dict]) -> Dict:
        """Compute chronological occupancy, peak/lowest, and inconsistency warnings for one session."""
        initial_occ = int(session.get("initial_occupancy", 0) or 0) if session else 0
        running_occ = initial_occ
        peak_occ = initial_occ
        lowest_occ = initial_occ
        peak_time = "00:00"
        total_entries = 0
        total_exits = 0
        inconsistency_events: List[Dict] = []

        for ev in events_asc:
            if ev["event_type"] == "entry":
                total_entries += 1
                running_occ += 1
            else:
                total_exits += 1
                if running_occ <= 0:
                    v_ts = str(ev.get("video_timestamp") or "00:00")
                    inconsistency_events.append(
                        {
                            "session_id": ev.get("session_id"),
                            "tracking_id": ev.get("tracking_id"),
                            "video_timestamp": v_ts,
                            "timestamp": ev.get("timestamp"),
                            "video_name": ev.get("video_name", ""),
                            "message": (
                                f"Exit detected for ID #{ev.get('tracking_id')} at {v_ts} "
                                "while occupancy was 0."
                            ),
                        }
                    )
                    running_occ = 0
                else:
                    running_occ -= 1

            if running_occ > peak_occ:
                peak_occ = running_occ
                peak_time = str(ev.get("video_timestamp") or ev.get("timestamp") or "00:00")
            if running_occ < lowest_occ:
                lowest_occ = running_occ

        return {
            "initial_occupancy": initial_occ,
            "total_entries": total_entries,
            "total_exits": total_exits,
            "current_occupancy": running_occ,
            "peak_occupancy": peak_occ,
            "peak_occupancy_timestamp": peak_time,
            "lowest_occupancy": lowest_occ,
            "inconsistency_count": len(inconsistency_events),
            "inconsistency_events": inconsistency_events,
        }

    def get_statistics(self, session_id: Optional[int] = None) -> Dict:
        """Return complete visitor analytics computed per session (never mixing sessions)."""
        if session_id is not None:
            session = self.get_session(session_id)
            events_asc = list(reversed(self.get_all_events(session_id=session_id)))
            computed = self._compute_single_session_metrics(session, events_asc)
            initial_occ = computed["initial_occupancy"]
            total_entries = computed["total_entries"]
            total_exits = computed["total_exits"]
            current_occupancy = computed["current_occupancy"]
            peak_occ = computed["peak_occupancy"]
            peak_time = computed["peak_occupancy_timestamp"]
            lowest_occ = computed["lowest_occupancy"]
            inconsistency_count = computed["inconsistency_count"]
            inconsistency_events = computed["inconsistency_events"]

            max_density = int(session.get("max_detected_density", 0) or 0) if session else 0
            conf_thresh = float(session.get("confidence_threshold", 0.4) or 0.4) if session else 0.4
            proc_time = float(session.get("processing_time_seconds", 0.0) or 0.0) if session else 0.0
            frames_proc = int(session.get("total_frames_processed", 0) or 0) if session else 0
            avg_fps = float(session.get("average_processing_fps", 0.0) or 0.0) if session else 0.0
            duration_sec = float(session.get("duration_seconds", 0.0) or 0.0) if session else 0.0
        else:
            sessions_list = self.get_all_sessions()
            per_session_results: List[Dict] = []
            for sess in sessions_list:
                sess_events = list(reversed(self.get_all_events(session_id=int(sess["id"]))))
                per_session_results.append(self._compute_single_session_metrics(sess, sess_events))

            # Also include any orphan events without session_id safely if present
            initial_occ = sum(r["initial_occupancy"] for r in per_session_results)
            total_entries = sum(r["total_entries"] for r in per_session_results)
            total_exits = sum(r["total_exits"] for r in per_session_results)
            current_occupancy = sum(r["current_occupancy"] for r in per_session_results)
            inconsistency_events = [
                inc for r in per_session_results for inc in r["inconsistency_events"]
            ]
            inconsistency_count = len(inconsistency_events)

            if per_session_results:
                peak_session = max(per_session_results, key=lambda r: r["peak_occupancy"])
                peak_occ = peak_session["peak_occupancy"]
                peak_time = peak_session["peak_occupancy_timestamp"]
                lowest_occ = min(r["lowest_occupancy"] for r in per_session_results)
            else:
                peak_occ = 0
                peak_time = "00:00"
                lowest_occ = 0

            max_density = max(
                (int(s.get("max_detected_density", 0) or 0) for s in sessions_list),
                default=0,
            )
            conf_thresh = (
                float(sessions_list[0].get("confidence_threshold", 0.4) or 0.4)
                if sessions_list
                else 0.4
            )
            proc_time = round(
                sum(float(s.get("processing_time_seconds", 0.0) or 0.0) for s in sessions_list),
                2,
            )
            frames_proc = sum(
                int(s.get("total_frames_processed", 0) or 0) for s in sessions_list
            )
            avg_fps = round(frames_proc / proc_time, 2) if proc_time > 0 else 0.0
            duration_sec = round(
                sum(float(s.get("duration_seconds", 0.0) or 0.0) for s in sessions_list),
                2,
            )

        net_footfall = total_entries - total_exits
        total_movements = total_entries + total_exits
        entry_exit_ratio = (
            round(total_entries / total_exits, 2) if total_exits > 0 else None
        )

        return {
            "initial_occupancy": initial_occ,
            "total_entries": total_entries,
            "total_exits": total_exits,
            "current_occupancy": current_occupancy,
            "peak_occupancy": peak_occ,
            "peak_occupancy_timestamp": peak_time,
            "lowest_occupancy": lowest_occ,
            "net_footfall": net_footfall,
            "total_movements": total_movements,
            "entry_exit_ratio": entry_exit_ratio,
            "max_detected_density": max_density,
            "inconsistency_count": inconsistency_count,
            "inconsistency_events": inconsistency_events,
            "confidence_threshold": conf_thresh,
            "processing_time_seconds": proc_time,
            "total_frames_processed": frames_proc,
            "average_processing_fps": avg_fps,
            "duration_seconds": duration_sec,
            "is_cumulative": session_id is None,
        }

    def clear_all_data(self) -> None:
        """Delete all recorded events, history, alerts, and sessions from the database."""
        with self._connect() as conn:
            conn.execute("DELETE FROM crowd_alerts;")
            conn.execute("DELETE FROM occupancy_history;")
            conn.execute("DELETE FROM visitor_events;")
            conn.execute("DELETE FROM sessions;")
