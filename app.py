"""Streamlit web dashboard for the AI-Based People Detection and Visitor Counting System."""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import altair as alt
import cv2
import pandas as pd
import streamlit as st

from modules import compute_counting_line, process_video
from modules.database import VisitorDatabase
from modules.event_logger import EventLogger
from modules.line_counter import LineCounter, format_video_timestamp
from modules.video_processor import VideoProcessor


BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output" / "processed_videos"
MODEL_PATH = BASE_DIR / "models" / "yolov8n.pt"
DB_PATH = BASE_DIR / "database" / "visitors.db"
LOG_PATH = BASE_DIR / "logs" / "events.jsonl"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_storage():
    """Initialize SQLite database and JSONL event logger instances."""
    db = VisitorDatabase(str(DB_PATH))
    logger = EventLogger(str(LOG_PATH))
    return db, logger


def format_ratio(ratio: Optional[float], total_entries: int, total_exits: int) -> str:
    """Format Entry/Exit Ratio safely without division-by-zero errors."""
    if total_exits == 0:
        return "N/A (0 exits)" if total_entries == 0 else f"{total_entries}:0 (No exits)"
    return f"{ratio:.2f}" if ratio is not None else "0.00"


def render_live_metric_cards(stats: Dict) -> None:
    """Display compact live metric cards during frame-by-frame video processing."""
    cols = st.columns(4)
    cols[0].metric("Total Entries", stats.get("total_entries", 0))
    cols[1].metric("Total Exits", stats.get("total_exits", 0))
    cols[2].metric(
        "Current Occupancy",
        stats.get("current_occupancy", 0),
        help="Formula: Initial Occupancy + Total Entries - Total Exits",
    )
    cols[3].metric(
        "Peak Occupancy",
        stats.get("peak_occupancy", 0),
        delta=f"@ {stats.get('peak_occupancy_timestamp', '00:00')}",
        delta_color="off",
    )


def render_analytics_sections(
    stats: Dict,
    events: List[Dict],
    occupancy_history: List[Dict],
    alerts: List[Dict],
    max_occupancy_limit: int,
    congestion_density_limit: int,
    key_prefix: str = "main",
) -> None:
    """Render the 5 organized Visitor Analytics & Crowd Monitoring dashboard sections."""
    # Section 1: Overview
    st.subheader("Section 1: Overview")
    s1 = st.columns(4)
    s1[0].metric("Total Entries", stats.get("total_entries", 0))
    s1[1].metric("Total Exits", stats.get("total_exits", 0))
    s1[2].metric(
        "Current Occupancy",
        stats.get("current_occupancy", 0),
        help=(
            f"Initial ({stats.get('initial_occupancy', 0)}) + "
            f"Entries ({stats.get('total_entries', 0)}) - "
            f"Exits ({stats.get('total_exits', 0)})"
        ),
    )
    s1[3].metric(
        "Peak Occupancy",
        stats.get("peak_occupancy", 0),
        delta=f"At {stats.get('peak_occupancy_timestamp', '00:00')}",
        delta_color="off",
    )

    # Section 2: Visitor Analytics
    st.divider()
    st.subheader("Section 2: Visitor Analytics")
    ratio_str = format_ratio(
        stats.get("entry_exit_ratio"),
        stats.get("total_entries", 0),
        stats.get("total_exits", 0),
    )
    s2 = st.columns(4)
    s2[0].metric("Lowest Occupancy", stats.get("lowest_occupancy", 0))
    s2[1].metric(
        "Net Footfall",
        stats.get("net_footfall", 0),
        help="Formula: Total Entries - Total Exits",
    )
    s2[2].metric(
        "Total People Movements",
        stats.get("total_movements", 0),
        help="Formula: Total Entries + Total Exits",
    )
    s2[3].metric(
        "Entry / Exit Ratio",
        ratio_str,
        help="Formula: Total Entries / Total Exits (safe when exits = 0)",
    )

    # Section 3: Charts
    st.divider()
    st.subheader("Section 3: Charts")
    c_col1, c_col2 = st.columns([1.4, 1])

    with c_col1:
        st.markdown("**A. Occupancy Over Time**")
        if occupancy_history:
            occ_df = pd.DataFrame(occupancy_history)
            occ_df["step_label"] = [
                f"{row['video_timestamp']} (#{idx})"
                if occ_df["video_timestamp"].duplicated().any()
                else str(row["video_timestamp"])
                for idx, row in occ_df.iterrows()
            ]
            occ_chart = (
                alt.Chart(occ_df)
                .mark_line(point=True, interpolate="step-after", color="#00d4ff")
                .encode(
                    x=alt.X(
                        "step_label:N",
                        sort=None,
                        title="Video Timestamp",
                    ),
                    y=alt.Y("occupancy:Q", title="People Inside"),
                    tooltip=[
                        alt.Tooltip("video_timestamp:N", title="Video Timestamp"),
                        alt.Tooltip("occupancy:Q", title="Occupancy"),
                        alt.Tooltip("event_type:N", title="Event"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(occ_chart, use_container_width=True)
        else:
            st.info("No occupancy history available yet.")

    with c_col2:
        st.markdown("**B. Entry vs Exit**")
        ee_df = pd.DataFrame(
            {
                "Type": ["Total Entries", "Total Exits"],
                "Count": [stats.get("total_entries", 0), stats.get("total_exits", 0)],
            }
        )
        ee_chart = (
            alt.Chart(ee_df)
            .mark_bar()
            .encode(
                x=alt.X("Type:N", title="Movement Type"),
                y=alt.Y("Count:Q", title="People Count"),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(
                        domain=["Total Entries", "Total Exits"],
                        range=["#00e676", "#ff5252"],
                    ),
                    legend=None,
                ),
                tooltip=["Type", "Count"],
            )
            .properties(height=280)
        )
        st.altair_chart(ee_chart, use_container_width=True)

    st.markdown("**C. Visitor Movement Over Video Intervals**")
    if events:
        ev_df = pd.DataFrame(events)
        duration = float(stats.get("duration_seconds", 0.0) or 0.0)
        bin_size = 5 if duration <= 60 else (15 if duration <= 300 else 60)
        ev_df["video_seconds"] = pd.to_numeric(ev_df.get("video_seconds", 0.0), errors="coerce").fillna(0.0)
        ev_df["interval_start"] = (ev_df["video_seconds"] // bin_size).astype(int) * bin_size
        ev_df["interval_label"] = ev_df["interval_start"].apply(
            lambda sec: f"{format_video_timestamp(sec)}-{format_video_timestamp(sec + bin_size)}"
        )
        grouped = (
            ev_df.groupby(["interval_start", "interval_label", "event_type"])
            .size()
            .reset_index(name="Count")
            .sort_values("interval_start")
        )
        move_chart = (
            alt.Chart(grouped)
            .mark_bar()
            .encode(
                x=alt.X("interval_label:N", sort=None, title="Video Time Interval"),
                y=alt.Y("Count:Q", title="Crossings"),
                xOffset="event_type:N",
                color=alt.Color(
                    "event_type:N",
                    title="Event",
                    scale=alt.Scale(domain=["entry", "exit"], range=["#00e676", "#ff5252"]),
                ),
                tooltip=[
                    alt.Tooltip("interval_label:N", title="Interval"),
                    alt.Tooltip("event_type:N", title="Event"),
                    alt.Tooltip("Count:Q", title="Count"),
                ],
            )
            .properties(height=260)
        )
        st.altair_chart(move_chart, use_container_width=True)
    else:
        st.info("No line-crossing movement events occurred during this video.")

    # Section 4: Crowd Monitoring
    st.divider()
    st.subheader("Section 4: Crowd Monitoring")
    peak_occ = int(stats.get("peak_occupancy", 0) or 0)
    curr_occ = int(stats.get("current_occupancy", 0) or 0)
    peak_time = stats.get("peak_occupancy_timestamp", "00:00")
    max_density = int(stats.get("max_detected_density", 0) or 0)

    cm1, cm2, cm3 = st.columns(3)
    cm1.metric("Peak Crowd Occupancy", f"{peak_occ} people", delta=f"Occurred at {peak_time}", delta_color="off")
    cm2.metric("Configured Occupancy Limit", f"{max_occupancy_limit} people")
    cm3.metric("Max Simultaneous People in Frame", f"{max_density} people")

    if curr_occ > max_occupancy_limit:
        st.error(
            f"Occupancy Limit Exceeded: Current occupancy ({curr_occ}) is above the configured "
            f"limit of {max_occupancy_limit}."
        )
    elif peak_occ > max_occupancy_limit:
        st.warning(
            f"Peak Occupancy Warning: Peak occupancy reached {peak_occ} at {peak_time}, "
            f"exceeding the configured limit of {max_occupancy_limit}."
        )
    else:
        st.success(
            f"Occupancy Status Normal: Peak ({peak_occ}) and current ({curr_occ}) occupancy "
            f"stayed within the limit of {max_occupancy_limit}."
        )

    # Congestion assessment combining occupancy ratio and detected crowd density
    occ_ratio = max(curr_occ, peak_occ) / max(1, max_occupancy_limit)
    density_ratio = max_density / max(1, congestion_density_limit)
    if occ_ratio >= 1.0 or density_ratio >= 1.0:
        st.warning(
            f"**Congestion Status: HIGH CONGESTION** — Peak occupancy ({peak_occ}) or peak frame "
            f"density ({max_density} people) reached/exceeded threshold."
        )
    elif occ_ratio >= 0.7 or density_ratio >= 0.7:
        st.info(
            f"**Congestion Status: MODERATE** — Approaching configured capacity or density threshold."
        )
    else:
        st.success("**Congestion Status: LOW** — Smooth visitor flow with no congestion detected.")

    st.markdown("**Basic Unusual Movement Alerts (Rule-Based Position Thresholds)**")
    st.caption(
        "Uses simple speed, stationary linger duration, and simultaneous frame-count thresholds "
        "on ByteTrack coordinates (not an ML abnormal-behavior classifier)."
    )
    if alerts:
        alerts_df = pd.DataFrame(alerts)[
            ["video_timestamp", "alert_type", "tracking_id", "details"]
        ]
        alerts_df.columns = ["Video Timestamp", "Alert Type", "Tracking ID", "Details"]
        st.dataframe(alerts_df, use_container_width=True, hide_index=True, key=f"{key_prefix}_alerts")
    else:
        st.info("No threshold-based unusual movement alerts triggered.")

    # Section 5: Processing Information
    st.divider()
    st.subheader("Section 5: Processing Information")
    p_cols = st.columns(4)
    p_cols[0].metric("Total Processing Time", f"{float(stats.get('processing_time_seconds', 0.0)):.2f} s")
    p_cols[1].metric("Total Frames Processed", f"{int(stats.get('total_frames_processed', 0))}")
    p_cols[2].metric("Average Processing FPS", f"{float(stats.get('average_processing_fps', 0.0)):.2f}")
    p_cols[3].metric("Video Duration", f"{float(stats.get('duration_seconds', 0.0)):.2f} s")


def render_line_preview(
    video_path: str,
    orientation: str,
    position_ratio: float,
    entry_direction: str,
    initial_occupancy: int,
) -> None:
    """Render the first video frame with the configured virtual counting line overlay."""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return

    height, width = frame.shape[:2]
    line_start, line_end = compute_counting_line(
        width,
        height,
        orientation=orientation,
        position_ratio=position_ratio,
    )
    preview_counter = LineCounter(
        line_start=line_start,
        line_end=line_end,
        entry_direction=entry_direction,
        initial_occupancy=initial_occupancy,
    )
    preview_frame = preview_counter.draw(frame)
    preview_rgb = cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB)
    st.image(preview_rgb, caption="Counting Line Preview (First Frame)", use_container_width=True)


def page_home(db: VisitorDatabase, max_occ_limit: int, density_limit: int) -> None:
    """Render the Home / Dashboard page with all 5 analytics sections."""
    st.title("AI-Based People Detection and Visitor Counting System")
    st.markdown(
        "Monitor visitor flow, occupancy dynamics, and crowd conditions from CCTV footage using "
        "**YOLOv8n**, **ByteTrack**, and a configurable **virtual counting line** — with **no face recognition**."
    )

    sessions = db.get_all_sessions()
    if not sessions:
        st.info("No videos processed yet. Go to **Video Processing** to upload and analyze a video.")

    stats = db.get_statistics()
    events = db.get_all_events()
    occupancy_history = db.get_occupancy_history()
    alerts = db.get_crowd_alerts()

    render_analytics_sections(
        stats=stats,
        events=events,
        occupancy_history=occupancy_history,
        alerts=alerts,
        max_occupancy_limit=max_occ_limit,
        congestion_density_limit=density_limit,
        key_prefix="home",
    )

    if sessions:
        latest_session = sessions[0]
        latest_video_path = Path(latest_session.get("processed_video_path", ""))
        if latest_video_path.exists():
            st.divider()
            st.subheader(f"Latest Processed Video: {latest_session['video_name']}")
            st.video(str(latest_video_path))


def page_video_processing(
    db: VisitorDatabase,
    logger: EventLogger,
    max_occ_limit: int,
    density_limit: int,
) -> None:
    """Render the Video Upload and Processing page."""
    st.title("Video Processing")
    st.write("Upload a prerecorded CCTV video (`.mp4` or `.avi`), configure counting parameters, and run analysis.")

    uploaded_file = st.file_uploader(
        "Upload CCTV Video",
        type=["mp4", "avi"],
        help="Supported formats: MP4 and AVI",
    )

    if uploaded_file is None:
        st.info("Upload an MP4 or AVI video file above to inspect metadata and start processing.")
        return

    safe_name = Path(uploaded_file.name).name
    upload_path = UPLOADS_DIR / safe_name
    if st.session_state.get("last_uploaded_name") != safe_name or not upload_path.exists():
        upload_path.write_bytes(uploaded_file.getbuffer())
        st.session_state["last_uploaded_name"] = safe_name

    try:
        info = VideoProcessor.get_video_info(str(upload_path))
    except Exception as exc:
        st.error(f"Invalid video file: {exc}")
        return

    st.subheader("Video Information")
    meta_cols = st.columns(4)
    meta_cols[0].metric("FPS", f"{info.fps}")
    meta_cols[1].metric("Resolution", info.resolution)
    meta_cols[2].metric("Duration", f"{info.duration_seconds} s")
    meta_cols[3].metric("Total Frames", f"{info.frame_count}")

    st.divider()
    st.subheader("Counting Line, Initial Occupancy & Crowd Alert Settings")
    cfg_col, preview_col = st.columns([1, 1.3])

    with cfg_col:
        orientation = st.radio(
            "Counting Line Orientation",
            options=["horizontal", "vertical"],
            format_func=lambda val: val.capitalize(),
            horizontal=True,
        )
        position_ratio = st.slider(
            "Line Position (% across frame)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        direction_options = ["down", "up"] if orientation == "horizontal" else ["right", "left"]
        entry_direction = st.selectbox(
            "Direction That Counts as ENTRY",
            options=direction_options,
            format_func=lambda d: f"{d.capitalize()} (Opposite = Exit)",
        )
        initial_occupancy = int(
            st.number_input(
                "Initial Occupancy (people already inside at start)",
                min_value=0,
                max_value=1000,
                value=0,
                step=1,
            )
        )
        confidence = st.slider(
            "YOLO Person Confidence Threshold",
            min_value=0.20,
            max_value=0.80,
            value=0.40,
            step=0.05,
        )
        with st.expander("Unusual Movement Thresholds"):
            speed_thresh = st.slider(
                "Rapid Movement Speed Threshold (px/sec)",
                min_value=50.0,
                max_value=800.0,
                value=250.0,
                step=25.0,
            )
            linger_secs = st.slider(
                "Stationary Linger Threshold (seconds)",
                min_value=2.0,
                max_value=30.0,
                value=8.0,
                step=1.0,
            )
        process_clicked = st.button("Process Video", type="primary", use_container_width=True)

    with preview_col:
        render_line_preview(
            str(upload_path),
            orientation,
            position_ratio,
            entry_direction,
            initial_occupancy,
        )

    if process_clicked:
        timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"processed_{Path(safe_name).stem}_{timestamp_tag}.mp4"
        output_path = OUTPUT_DIR / output_filename

        progress_bar = st.progress(0, text="Initializing YOLOv8n model and ByteTrack...")
        live_metrics_placeholder = st.empty()
        live_frame_placeholder = st.empty()

        frame_step = max(1, info.frame_count // 25)

        def on_progress(current_frame: int, total_frames: int, annotated_bgr, current_stats: Dict) -> None:
            pct = min(100, int((current_frame / max(1, total_frames)) * 100))
            progress_bar.progress(pct, text=f"Processing frame {current_frame}/{total_frames}...")
            if current_frame == 1 or current_frame % frame_step == 0 or current_frame == total_frames:
                with live_metrics_placeholder.container():
                    render_live_metric_cards(current_stats)
                frame_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                live_frame_placeholder.image(
                    frame_rgb,
                    caption=f"Live Processing Preview (Frame {current_frame}/{total_frames})",
                    use_container_width=True,
                )

        try:
            result = process_video(
                video_path=str(upload_path),
                output_video_path=str(output_path),
                line_orientation=orientation,
                line_position_ratio=position_ratio,
                entry_direction=entry_direction,
                confidence_threshold=confidence,
                initial_occupancy=initial_occupancy,
                high_density_threshold=density_limit,
                speed_threshold_px_per_sec=speed_thresh,
                linger_seconds_threshold=linger_secs,
                model_path=str(MODEL_PATH),
                db=db,
                logger=logger,
                progress_callback=on_progress,
            )
        except FileNotFoundError as exc:
            progress_bar.empty()
            st.error(f"Model or file error: {exc}")
            return
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Video processing failed: {exc}")
            return

        progress_bar.progress(100, text="Processing complete!")
        st.success(
            f"Completed Session #{result['session_id']}! Recorded {len(result['events'])} crossing event(s) "
            f"and saved analytics to SQLite and JSONL."
        )
        st.session_state["last_processed_session_id"] = result["session_id"]
        st.session_state["last_processed_video_path"] = result["output_video_path"]

    last_sid = st.session_state.get("last_processed_session_id")
    last_vid = st.session_state.get("last_processed_video_path")
    if last_sid is not None and last_vid and Path(last_vid).exists():
        st.divider()
        st.subheader("Processed Video & Analytics Results")
        out_file = Path(last_vid)
        st.video(str(out_file))
        st.download_button(
            label="Download Processed Video",
            data=out_file.read_bytes(),
            file_name=out_file.name,
            mime="video/mp4",
        )
        st.divider()
        render_analytics_sections(
            stats=db.get_statistics(session_id=last_sid),
            events=db.get_all_events(session_id=last_sid),
            occupancy_history=db.get_occupancy_history(session_id=last_sid),
            alerts=db.get_crowd_alerts(session_id=last_sid),
            max_occupancy_limit=max_occ_limit,
            congestion_density_limit=density_limit,
            key_prefix="video_proc",
        )


def page_visitor_statistics(db: VisitorDatabase, max_occ_limit: int, density_limit: int) -> None:
    """Render the detailed Visitor Statistics & Crowd Monitoring page."""
    st.title("Visitor Statistics & Analytics")

    sessions = db.get_all_sessions()
    if not sessions:
        st.info("No processed sessions found yet. Process a video first to see analytics.")
        return

    session_options: Dict[str, Optional[int]] = {"All Sessions (Combined)": None}
    for s in sessions:
        label = f"Session #{s['id']} — {s['video_name']} ({s['created_at']})"
        session_options[label] = int(s["id"])

    selected_label = st.selectbox("Filter by Session", options=list(session_options.keys()))
    selected_session_id = session_options[selected_label]

    stats = db.get_statistics(session_id=selected_session_id)
    events = db.get_all_events(session_id=selected_session_id)
    occupancy_history = db.get_occupancy_history(session_id=selected_session_id)
    alerts = db.get_crowd_alerts(session_id=selected_session_id)

    render_analytics_sections(
        stats=stats,
        events=events,
        occupancy_history=occupancy_history,
        alerts=alerts,
        max_occupancy_limit=max_occ_limit,
        congestion_density_limit=density_limit,
        key_prefix="stats_page",
    )

    st.divider()
    st.subheader("Processed Video Sessions Summary")
    sessions_df = pd.DataFrame(sessions)[
        [
            "id",
            "video_name",
            "initial_occupancy",
            "total_entries",
            "total_exits",
            "current_occupancy",
            "peak_occupancy",
            "peak_occupancy_time",
            "lowest_occupancy",
            "processing_time_seconds",
            "average_processing_fps",
            "created_at",
        ]
    ]
    sessions_df.columns = [
        "Session ID",
        "Video Name",
        "Initial Occ.",
        "Entries",
        "Exits",
        "Final Occ.",
        "Peak Occ.",
        "Peak Time",
        "Lowest Occ.",
        "Proc. Time (s)",
        "Avg Proc. FPS",
        "Processed At",
    ]
    st.dataframe(sessions_df, use_container_width=True, hide_index=True)


def page_event_history(db: VisitorDatabase, logger: EventLogger) -> None:
    """Render the Event History and JSONL Log Viewer page."""
    st.title("Event History")

    events = db.get_all_events()
    if not events:
        st.info("No entry or exit events have been recorded yet.")
        return

    df = pd.DataFrame(events)

    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        event_filter = st.selectbox("Filter by Event Type", options=["All", "entry", "exit"])
    with filter_col2:
        video_names = ["All"] + sorted({str(v) for v in df["video_name"].dropna().unique() if v})
        video_filter = st.selectbox("Filter by Video", options=video_names)

    filtered_df = df.copy()
    if event_filter != "All":
        filtered_df = filtered_df[filtered_df["event_type"] == event_filter]
    if video_filter != "All":
        filtered_df = filtered_df[filtered_df["video_name"] == video_filter]

    display_df = filtered_df[
        [
            "id",
            "session_id",
            "tracking_id",
            "event_type",
            "video_timestamp",
            "occupancy_after",
            "timestamp",
            "video_name",
        ]
    ]
    display_df.columns = [
        "Event ID",
        "Session ID",
        "Tracking ID",
        "Event Type",
        "Video Time",
        "Occupancy After",
        "Recorded At",
        "Video",
    ]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        csv_bytes = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Events as CSV",
            data=csv_bytes,
            file_name="visitor_events.csv",
            mime="text/csv",
        )
    with dl_col2:
        jsonl_text = LOG_PATH.read_text(encoding="utf-8") if LOG_PATH.exists() else ""
        st.download_button(
            label="Download JSONL Log",
            data=jsonl_text.encode("utf-8"),
            file_name="events.jsonl",
            mime="application/json",
        )

    st.divider()
    st.subheader("JSONL Event Log Preview (`logs/events.jsonl`)")
    recent_jsonl = logger.read_events(limit=25)
    if recent_jsonl:
        st.json(recent_jsonl)
    else:
        st.info("JSONL log file is currently empty.")


def main() -> None:
    """Configure Streamlit page layout, sidebar navigation, crowd limits, and active page."""
    st.set_page_config(
        page_title="AI Visitor Counting System",
        page_icon="🚶",
        layout="wide",
    )

    db, logger = get_storage()

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Go to",
            options=[
                "Home / Dashboard",
                "Video Processing",
                "Visitor Statistics",
                "Event History",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.subheader("Crowd Monitoring Limits")
        max_occ_limit = int(
            st.number_input(
                "Max Occupancy Limit",
                min_value=1,
                max_value=500,
                value=5,
                step=1,
                help="Triggers a warning in Crowd Monitoring when occupancy exceeds this value.",
            )
        )
        density_limit = int(
            st.number_input(
                "High Crowd Density Threshold (people/frame)",
                min_value=1,
                max_value=200,
                value=5,
                step=1,
                help="Used to flag high simultaneous crowd density.",
            )
        )

        st.divider()
        st.caption(
            "Privacy Guarantee: Detects people only (COCO class 0) using temporary ByteTrack IDs. "
            "No face recognition or identity tracking is used."
        )

        st.divider()
        if st.button("Reset All Stored Data", use_container_width=True):
            db.clear_all_data()
            logger.clear_logs()
            st.session_state.pop("last_processed_session_id", None)
            st.session_state.pop("last_processed_video_path", None)
            st.success("Cleared SQLite database and JSONL logs.")
            st.rerun()

    if page == "Home / Dashboard":
        page_home(db, max_occ_limit, density_limit)
    elif page == "Video Processing":
        page_video_processing(db, logger, max_occ_limit, density_limit)
    elif page == "Visitor Statistics":
        page_visitor_statistics(db, max_occ_limit, density_limit)
    elif page == "Event History":
        page_event_history(db, logger)


if __name__ == "__main__":
    main()
