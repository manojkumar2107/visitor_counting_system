"""Streamlit web dashboard for the AI-Based People Detection & Visitor Counting System."""

from datetime import datetime, timedelta
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import pandas as pd
import plotly.graph_objects as go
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
DB_PATH = Path(os.environ.get("VISITOR_DB_PATH") or (BASE_DIR / "database" / "visitors.db"))
LOG_PATH = Path(os.environ.get("VISITOR_LOG_PATH") or (BASE_DIR / "logs" / "events.jsonl"))

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NAV_ITEMS = [
    "Dashboard",
    "Video Upload",
    "Analytics",
    "Event History",
    "Settings",
    "About",
]

NAV_LABELS = {
    "Dashboard": "🏠  Dashboard",
    "Video Upload": "🎬  Video Upload",
    "Analytics": "📊  Analytics",
    "Event History": "📅  Event History",
    "Settings": "⚙️  Settings",
    "About": "ℹ️  About",
}

DEFAULT_SETTINGS = {
    "confidence_threshold": 0.40,
    "occupancy_limit": 5,
    "line_orientation": "horizontal",
    "line_position_ratio": 0.50,
    "entry_direction": "down",
    "high_density_threshold": 5,
    "speed_threshold_px_per_sec": 250.0,
    "linger_seconds_threshold": 8.0,
}


def init_settings() -> Dict:
    """Initialize user-configurable settings in session state with existing defaults."""
    if "app_settings" not in st.session_state:
        st.session_state["app_settings"] = dict(DEFAULT_SETTINGS)
    return st.session_state["app_settings"]


def get_storage() -> Tuple[VisitorDatabase, EventLogger]:
    """Initialize SQLite database and JSONL event logger instances."""
    db = VisitorDatabase(str(DB_PATH))
    logger = EventLogger(str(LOG_PATH))
    return db, logger


def format_ratio(ratio: Optional[float], total_entries: int, total_exits: int) -> str:
    """Format Entry / Exit Ratio safely without division-by-zero errors."""
    if total_exits == 0:
        return "0.00" if total_entries == 0 else f"{total_entries}:0"
    return f"{ratio:.2f}" if ratio is not None else "0.00"


def format_signed_int(value: int) -> str:
    """Format an integer with an explicit + prefix when positive."""
    return f"+{value}" if value > 0 else str(value)


def parse_event_datetime(ts_str: str) -> Optional[datetime]:
    """Parse stored event timestamp string into a datetime object."""
    if not ts_str:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(ts_str.strip(), fmt)
        except ValueError:
            continue
    return None


def filter_events_by_timeframe(events: List[Dict], window_key: str) -> List[Dict]:
    """Filter chronological events by Last 1 hour ('1h'), 6 hours ('6h'), or 24 hours ('1D')."""
    hours_map = {"1h": 1, "6h": 6, "1D": 24}
    hours = hours_map.get(window_key, 24)
    cutoff = datetime.now() - timedelta(hours=hours)

    filtered: List[Dict] = []
    for ev in events:
        dt = parse_event_datetime(str(ev.get("timestamp", "")))
        if dt is not None and dt >= cutoff:
            filtered.append(ev)
    return filtered


def inject_custom_css() -> None:
    """Apply light-theme styling, dark navy sidebar, rounded cards, and clean typography."""
    st.markdown(
        """
        <style>
        /* Main canvas */
        .stApp {
            background-color: #F3F7FD;
            color: #0F172A;
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 1.75rem;
            padding-left: 1.75rem;
            padding-right: 1.75rem;
            max-width: 1440px;
        }
        /* Hide default Streamlit header bar clutter cleanly */
        header[data-testid="stHeader"] {
            background: transparent;
        }

        /* Dark Navy Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #102447 0%, #0A1831 100%);
            border-right: 1px solid #1E3A66;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
            gap: 0.35rem;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label {
            background: transparent;
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            margin: 0;
            transition: background 0.15s ease;
            border: 1px solid transparent;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: rgba(59, 130, 246, 0.16);
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            background: linear-gradient(90deg, #2563EB 0%, #1D4ED8 100%);
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35);
            color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] input {
            display: none;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
            display: none;
        }

        /* Sidebar brand & footer */
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.35rem 0.25rem 1rem 0.25rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.2);
            margin-bottom: 1rem;
        }
        .sidebar-brand-icon {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: rgba(37, 99, 235, 0.22);
            border: 1px solid rgba(96, 165, 250, 0.4);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .sidebar-brand-title {
            font-size: 1.02rem;
            font-weight: 700;
            line-height: 1.2;
            color: #FFFFFF !important;
        }
        .sidebar-brand-sub {
            font-size: 0.76rem;
            color: #94A3B8 !important;
            margin-top: 2px;
        }
        .sidebar-footer-card {
            margin-top: 1.5rem;
            padding: 0.9rem 0.85rem;
            border-radius: 14px;
            background: rgba(30, 58, 102, 0.38);
            border: 1px solid rgba(96, 165, 250, 0.25);
            text-align: center;
        }
        .sidebar-footer-title {
            font-size: 0.82rem;
            font-weight: 600;
            color: #E2E8F0 !important;
            margin-top: 0.45rem;
            line-height: 1.35;
        }

        /* Top Dashboard Header */
        .dash-header-title {
            font-size: 1.55rem;
            font-weight: 750;
            color: #0F172A;
            margin: 0;
            line-height: 1.25;
        }
        .dash-header-sub {
            font-size: 0.92rem;
            color: #64748B;
            margin-top: 0.2rem;
        }
        .header-badges {
            display: flex;
            justify-content: flex-end;
            align-items: center;
            gap: 0.65rem;
            flex-wrap: wrap;
            padding-top: 0.35rem;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.38rem 0.85rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            border: 1px solid transparent;
        }
        .status-pill-online {
            background: #DCFCE7;
            color: #15803D;
            border-color: #BBF7D0;
        }
        .status-pill-processing {
            background: #FEF3C7;
            color: #B45309;
            border-color: #FDE68A;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }
        .time-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.38rem 0.85rem;
            border-radius: 999px;
            background: #FFFFFF;
            color: #334155;
            font-size: 0.82rem;
            font-weight: 500;
            border: 1px solid #E2E8F0;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        /* Top 4 Hero Metric Cards */
        .hero-card {
            border-radius: 16px;
            padding: 1.05rem 1.1rem;
            display: flex;
            align-items: center;
            gap: 0.95rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.85);
            min-height: 108px;
        }
        .hero-blue { background: linear-gradient(135deg, #DBEAFE 0%, #EFF6FF 100%); border-color: #BFDBFE; }
        .hero-orange { background: linear-gradient(135deg, #FFEDD5 0%, #FFF7ED 100%); border-color: #FED7AA; }
        .hero-green { background: linear-gradient(135deg, #D1FAE5 0%, #ECFDF5 100%); border-color: #A7F3D0; }
        .hero-purple { background: linear-gradient(135deg, #EDE9FE 0%, #F5F3FF 100%); border-color: #DDD6FE; }

        .hero-icon-box {
            width: 52px;
            height: 52px;
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 4px 10px rgba(15, 23, 42, 0.12);
        }
        .icon-blue { background: #2563EB; }
        .icon-orange { background: #F97316; }
        .icon-green { background: #10B981; }
        .icon-purple { background: #8B5CF6; }

        .hero-label {
            font-size: 0.86rem;
            font-weight: 600;
            color: #334155;
            margin-bottom: 0.15rem;
        }
        .hero-value {
            font-size: 1.85rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.1;
        }
        .hero-sub {
            font-size: 0.78rem;
            font-weight: 500;
            color: #475569;
            margin-top: 0.25rem;
        }
        .hero-sub-green { color: #15803D; font-weight: 600; }

        /* White Panel Cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-radius: 16px !important;
            border: 1px solid #E2E8F0 !important;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
            padding: 0.25rem 0.4rem;
        }
        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.6rem;
        }
        .panel-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }

        /* Processing Status Panel */
        .proc-ring-wrap {
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
            padding: 0.6rem 0 0.75rem 0;
        }
        .proc-ring-outer {
            width: 82px;
            height: 82px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.6rem;
        }
        .proc-ring-ok { background: #DCFCE7; border: 4px solid #BBF7D0; }
        .proc-ring-idle { background: #DBEAFE; border: 4px solid #BFDBFE; }
        .proc-ring-inner {
            width: 54px;
            height: 54px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
            font-size: 1.5rem;
            font-weight: 700;
        }
        .proc-inner-ok { background: #10B981; }
        .proc-inner-idle { background: #2563EB; }
        .proc-status-title-ok { font-size: 1.02rem; font-weight: 700; color: #15803D; }
        .proc-status-title-idle { font-size: 1.02rem; font-weight: 700; color: #1D4ED8; }
        .proc-status-sub { font-size: 0.8rem; color: #64748B; margin-top: 2px; }
        .proc-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.48rem 0;
            border-top: 1px solid #F1F5F9;
            font-size: 0.85rem;
        }
        .proc-row-label { color: #475569; font-weight: 500; }
        .proc-row-val { color: #0F172A; font-weight: 700; }

        /* Key Insights rows */
        .insight-item {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.58rem 0.75rem;
            border-radius: 12px;
            margin-bottom: 0.5rem;
            font-size: 0.83rem;
            color: #1E293B;
            font-weight: 500;
            line-height: 1.3;
        }
        .insight-green { background: #F0FDF4; border: 1px solid #DCFCE7; }
        .insight-orange { background: #FFF7ED; border: 1px solid #FFEDD5; }
        .insight-blue { background: #EFF6FF; border: 1px solid #DBEAFE; }
        .insight-purple { background: #F5F3FF; border: 1px solid #EDE9FE; }
        .insight-icon {
            width: 28px;
            height: 28px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            font-size: 0.85rem;
        }
        .ii-green { background: #DCFCE7; color: #15803D; }
        .ii-orange { background: #FFEDD5; color: #C2410C; }
        .ii-blue { background: #DBEAFE; color: #1D4ED8; }
        .ii-purple { background: #EDE9FE; color: #6D28D9; }

        /* Additional Statistics 2x2 Mini Cards */
        .mini-stat-card {
            border-radius: 12px;
            padding: 0.75rem 0.65rem;
            text-align: center;
            border: 1px solid transparent;
            margin-bottom: 0.55rem;
        }
        .mini-blue { background: #EFF6FF; border-color: #DBEAFE; }
        .mini-green { background: #ECFDF5; border-color: #D1FAE5; }
        .mini-purple { background: #F5F3FF; border-color: #EDE9FE; }
        .mini-orange { background: #FFF7ED; border-color: #FFEDD5; }
        .mini-title { font-size: 0.78rem; font-weight: 600; color: #475569; margin-top: 0.15rem; }
        .mini-val { font-size: 1.35rem; font-weight: 800; color: #0F172A; margin-top: 0.1rem; }

        /* Live feed badge bar */
        .feed-footer {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-top: 0.55rem;
            padding: 0.45rem 0.65rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            font-size: 0.8rem;
            color: #334155;
        }
        .detected-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: #1E293B;
            color: #FFFFFF;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
        }
        .empty-feed-box {
            background: #F8FAFC;
            border: 1px dashed #CBD5E1;
            border-radius: 12px;
            padding: 2.2rem 1rem;
            text-align: center;
            color: #64748B;
            font-size: 0.88rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    """Render the dark-navy fixed-style left sidebar and return selected page name."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-icon">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#60A5FA" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path>
                        <circle cx="9" cy="7" r="4"></circle>
                        <path d="M23 21v-2a4 4 0 0 0-3-3.87"></path>
                        <path d="M16 3.13a4 4 0 0 1 0 7.75"></path>
                    </svg>
                </div>
                <div>
                    <div class="sidebar-brand-title">Visitor Counting<br>System</div>
                    <div class="sidebar-brand-sub">AI-Powered Analytics</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            format_func=lambda item: NAV_LABELS[item],
            label_visibility="collapsed",
        )

        st.markdown(
            """
            <div class="sidebar-footer-card">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="3"></circle>
                    <path d="M12 2v4"></path><path d="M12 18v4"></path>
                    <path d="M4.93 4.93l2.83 2.83"></path><path d="M16.24 16.24l2.83 2.83"></path>
                    <path d="M2 12h4"></path><path d="M18 12h4"></path>
                    <path d="M4.93 19.07l2.83-2.83"></path><path d="M16.24 7.76l2.83-2.83"></path>
                </svg>
                <div class="sidebar-footer-title">Smart Monitoring<br>Smarter Decisions</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected


def render_top_header(status_label: str = "System Online", is_processing: bool = False) -> None:
    """Render the dashboard title, subtitle, system status pill, and live timestamp."""
    now_str = datetime.now().strftime("%b %d, %Y • %I:%M:%S %p")
    pill_cls = "status-pill-processing" if is_processing else "status-pill-online"
    dot_color = "#D97706" if is_processing else "#16A34A"

    h_left, h_right = st.columns([2.2, 1.3])
    with h_left:
        st.markdown(
            """
            <div class="dash-header-title">AI-Based People Detection &amp; Visitor Counting System</div>
            <div class="dash-header-sub">Real-Time Visitor Analytics Dashboard</div>
            """,
            unsafe_allow_html=True,
        )
    with h_right:
        st.markdown(
            f"""
            <div class="header-badges">
                <span class="status-pill {pill_cls}">
                    <span class="status-dot" style="background:{dot_color};"></span>
                    {status_label}
                </span>
                <span class="time-pill">🕒 {now_str}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)


def render_top_metric_cards(
    stats: Dict,
    sessions: List[Dict],
    selected_session_id: Optional[int] = None,
) -> None:
    """Render the four large rounded top metric cards using real database statistics."""
    total_entries = int(stats.get("total_entries", 0) or 0)
    total_exits = int(stats.get("total_exits", 0) or 0)
    current_occ = max(0, int(stats.get("current_occupancy", 0) or 0))
    peak_occ = max(0, int(stats.get("peak_occupancy", 0) or 0))
    peak_time = str(stats.get("peak_occupancy_timestamp", "00:00"))

    if selected_session_id is not None:
        scope_label = f"Session #{selected_session_id}"
        entries_sub = f"Entries in {scope_label}"
        exits_sub = f"Exits in {scope_label}"
    elif sessions:
        entries_sub = f"Cumulative ({len(sessions)} sessions)"
        exits_sub = f"Cumulative ({len(sessions)} sessions)"
    else:
        entries_sub = "Awaiting processed video"
        exits_sub = "Awaiting processed video"

    peak_sub = f"Highest Recorded (@ {peak_time})" if sessions else "Highest Recorded"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="hero-card hero-blue">
                <div class="hero-icon-box icon-blue">
                    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M15 3h4a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-4"></path>
                        <polyline points="10 17 15 12 10 7"></polyline>
                        <line x1="15" y1="12" x2="3" y2="12"></line>
                    </svg>
                </div>
                <div>
                    <div class="hero-label">Total Entries</div>
                    <div class="hero-value">{total_entries:,}</div>
                    <div class="hero-sub hero-sub-green">{entries_sub}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="hero-card hero-orange">
                <div class="hero-icon-box icon-orange">
                    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"></path>
                        <polyline points="16 17 21 12 16 7"></polyline>
                        <line x1="21" y1="12" x2="9" y2="12"></line>
                    </svg>
                </div>
                <div>
                    <div class="hero-label">Total Exits</div>
                    <div class="hero-value">{total_exits:,}</div>
                    <div class="hero-sub hero-sub-green">{exits_sub}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="hero-card hero-green">
                <div class="hero-icon-box icon-green">
                    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path>
                        <circle cx="9" cy="7" r="4"></circle>
                        <path d="M23 21v-2a4 4 0 0 0-3-3.87"></path>
                        <path d="M16 3.13a4 4 0 0 1 0 7.75"></path>
                    </svg>
                </div>
                <div>
                    <div class="hero-label">Current Occupancy</div>
                    <div class="hero-value">{current_occ:,}</div>
                    <div class="hero-sub">People Inside</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="hero-card hero-purple">
                <div class="hero-icon-box icon-purple">
                    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"></path>
                        <path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"></path>
                        <path d="M4 22h16"></path>
                        <path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"></path>
                        <path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"></path>
                        <path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"></path>
                    </svg>
                </div>
                <div>
                    <div class="hero-label">Peak Occupancy</div>
                    <div class="hero-value">{peak_occ:,}</div>
                    <div class="hero-sub">{peak_sub}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)


def build_movement_bar_figure(events: List[Dict]) -> Optional[go.Figure]:
    """Build a Plotly grouped bar chart comparing Entries vs Exits from actual timestamped events."""
    if not events:
        return None

    rows = []
    for ev in reversed(events):
        dt = parse_event_datetime(str(ev.get("timestamp", "")))
        if dt is None:
            continue
        # Group into 30-minute clock buckets when spanning hours, or exact minute when short
        rows.append({"dt": dt, "event_type": ev["event_type"]})

    if not rows:
        return None

    df = pd.DataFrame(rows)
    span_seconds = (df["dt"].max() - df["dt"].min()).total_seconds()
    if span_seconds <= 1800:
        df["bucket_dt"] = df["dt"].dt.floor("1min")
        df["bucket_label"] = df["bucket_dt"].dt.strftime("%I:%M %p")
    elif span_seconds <= 21600:
        df["bucket_dt"] = df["dt"].dt.floor("30min")
        df["bucket_label"] = df["bucket_dt"].dt.strftime("%I:%M %p")
    else:
        df["bucket_dt"] = df["dt"].dt.floor("1h")
        df["bucket_label"] = df["bucket_dt"].dt.strftime("%I %p")

    grouped = (
        df.groupby(["bucket_dt", "bucket_label", "event_type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .sort_values("bucket_dt")
    )
    entries_vals = grouped["entry"].tolist() if "entry" in grouped.columns else [0] * len(grouped)
    exits_vals = grouped["exit"].tolist() if "exit" in grouped.columns else [0] * len(grouped)
    labels = grouped["bucket_label"].tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Entries",
            x=labels,
            y=entries_vals,
            marker_color="#2563EB",
            text=entries_vals,
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Exits",
            x=labels,
            y=exits_vals,
            marker_color="#F97316",
            text=exits_vals,
            textposition="outside",
            cliponaxis=False,
        )
    )
    max_y = max(entries_vals + exits_vals + [1])
    fig.update_layout(
        barmode="group",
        bargap=0.28,
        bargroupgap=0.12,
        height=245,
        margin=dict(l=10, r=10, t=28, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        yaxis=dict(
            gridcolor="#E2E8F0",
            zerolinecolor="#E2E8F0",
            range=[0, max_y * 1.25],
            dtick=max(1, int(round(max_y / 4))),
        ),
        xaxis=dict(showgrid=False, tickfont=dict(color="#475569", size=11)),
        font=dict(color="#0F172A", size=12),
    )
    return fig


def build_occupancy_line_figure(
    events: List[Dict],
    occupancy_history: List[Dict],
    initial_occupancy: int,
) -> Optional[go.Figure]:
    """Build a Plotly occupancy-over-time line chart with highlighted peak occupancy."""
    points_x: List[str] = []
    points_y: List[int] = []
    hover_labels: List[str] = []

    if events:
        ordered = list(reversed(events))
        running = int(initial_occupancy)
        # Anchor initial point slightly before first event if needed
        first_dt = parse_event_datetime(str(ordered[0].get("timestamp", "")))
        if first_dt is not None:
            points_x.append(f"Start ({ordered[0].get('video_timestamp', '00:00')})")
            points_y.append(running)
            hover_labels.append(f"Initial Occupancy: {running}")

        for idx, ev in enumerate(ordered, start=1):
            if ev["event_type"] == "entry":
                running += 1
            else:
                running = max(0, running - 1)
            dt = parse_event_datetime(str(ev.get("timestamp", "")))
            clock_label = dt.strftime("%I:%M:%S %p") if dt else str(ev.get("timestamp", ""))
            v_ts = str(ev.get("video_timestamp") or "00:00")
            points_x.append(f"{v_ts} · #{idx}")
            points_y.append(running)
            hover_labels.append(
                f"Event #{idx}: {ev['event_type'].title()} (ID #{ev['tracking_id']})<br>"
                f"Video Time: {v_ts} | Clock: {clock_label}<br>"
                f"Occupancy: {running}"
            )
    elif occupancy_history:
        for idx, pt in enumerate(occupancy_history):
            points_x.append(str(pt.get("video_timestamp", f"#{idx}")))
            points_y.append(int(pt.get("occupancy", 0)))
            hover_labels.append(
                f"Video Time: {pt.get('video_timestamp', '00:00')}<br>"
                f"Occupancy: {int(pt.get('occupancy', 0))}"
            )

    if not points_y:
        return None

    max_occ = max(points_y)
    peak_idx = points_y.index(max_occ)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=points_x,
            y=points_y,
            mode="lines+markers+text",
            line=dict(color="#2563EB", width=3, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.12)",
            marker=dict(
                size=[12 if i == peak_idx else 8 for i in range(len(points_y))],
                color=["#8B5CF6" if i == peak_idx else "#2563EB" for i in range(len(points_y))],
                line=dict(color="#FFFFFF", width=2),
            ),
            text=[str(v) for v in points_y],
            textposition="top center",
            textfont=dict(size=11, color="#1E3A8A"),
            hovertext=hover_labels,
            hoverinfo="text",
            name="Occupancy",
        )
    )

    fig.add_annotation(
        x=points_x[peak_idx],
        y=max_occ,
        text=f"Peak: {max_occ}",
        showarrow=True,
        arrowhead=2,
        arrowcolor="#8B5CF6",
        bgcolor="#8B5CF6",
        font=dict(color="#FFFFFF", size=11),
        borderpad=4,
        ay=-32,
    )

    min_y = min(0, min(points_y))
    fig.update_layout(
        height=245,
        margin=dict(l=10, r=10, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        showlegend=False,
        yaxis=dict(
            title="Occupancy",
            gridcolor="#E2E8F0",
            zerolinecolor="#CBD5E1",
            range=[min_y, max(max_occ + 2, 3)],
            dtick=max(1, int(round(max(max_occ, 1) / 4))),
        ),
        xaxis=dict(
            title="Time",
            showgrid=False,
            tickfont=dict(color="#475569", size=11),
        ),
        font=dict(color="#0F172A", size=12),
    )
    return fig


def generate_key_insights(stats: Dict, events: List[Dict], occupancy_limit: int) -> List[Tuple[str, str, str]]:
    """Generate factual, data-driven insights without inventing congestion or numbers."""
    total_entries = int(stats.get("total_entries", 0) or 0)
    total_exits = int(stats.get("total_exits", 0) or 0)
    current_occ = int(stats.get("current_occupancy", 0) or 0)
    peak_occ = int(stats.get("peak_occupancy", 0) or 0)
    peak_time = str(stats.get("peak_occupancy_timestamp", "00:00"))
    frames = int(stats.get("total_frames_processed", 0) or 0)
    avg_fps = float(stats.get("average_processing_fps", 0.0) or 0.0)

    inconsistency_count = int(stats.get("inconsistency_count", 0) or 0)

    insights: List[Tuple[str, str, str]] = []

    if inconsistency_count > 0:
        insights.append(
            (
                "orange",
                "⚠️",
                f"Counting inconsistency: {inconsistency_count} exit(s) detected while occupancy was 0.",
            )
        )
    elif current_occ > occupancy_limit:
        insights.append(
            (
                "orange",
                "⚠️",
                f"Current occupancy ({current_occ}) exceeds the configured limit of {occupancy_limit}.",
            )
        )
    else:
        insights.append(
            (
                "green",
                "📈",
                f"Current occupancy ({current_occ}) is within the configured limit of {occupancy_limit}.",
            )
        )

    if frames > 0:
        insights.append(
            (
                "orange",
                "🕒",
                f"Peak occupancy of {peak_occ} was reached at video time {peak_time}.",
            )
        )
    else:
        insights.append(
            (
                "orange",
                "🕒",
                "No video has been processed yet to determine peak occupancy time.",
            )
        )

    if not events:
        insights.append(
            (
                "blue",
                "👥",
                "No visitor movement was recorded during the selected period.",
            )
        )
    elif total_entries > total_exits:
        insights.append(
            (
                "blue",
                "👥",
                f"Entry rate is higher than exit rate ({total_entries} entries vs {total_exits} exits).",
            )
        )
    elif total_exits > total_entries:
        insights.append(
            (
                "blue",
                "👥",
                f"Exit rate is higher than entry rate ({total_exits} exits vs {total_entries} entries).",
            )
        )
    else:
        insights.append(
            (
                "blue",
                "👥",
                f"Entry and exit rates are balanced ({total_entries} entries and {total_exits} exits).",
            )
        )

    if frames > 0:
        insights.append(
            (
                "purple",
                "✔️",
                f"Processed {frames:,} frames at {avg_fps:.2f} FPS using YOLOv8n + ByteTrack.",
            )
        )
    else:
        insights.append(
            (
                "purple",
                "✔️",
                "System ready for video upload and visitor counting.",
            )
        )

    return insights


def page_dashboard(db: VisitorDatabase, settings: Dict) -> None:
    """Render the main Dashboard matching the reference visual layout with live DB values."""
    sessions = db.get_all_sessions()
    occupancy_limit = int(settings.get("occupancy_limit", 5))

    status_text = "System Online"
    render_top_header(status_label=status_text, is_processing=False)

    # Session selector: defaults to Latest Video Session so cards & live feed always match
    selected_session_id: Optional[int] = None
    if sessions:
        session_options: Dict[str, Optional[int]] = {}
        for idx, s in enumerate(sessions):
            tag = " (Latest)" if idx == 0 else ""
            label = f"Session #{s['id']} — {s['video_name']}{tag} [{s['created_at']}]"
            session_options[label] = int(s["id"])
        session_options["All Sessions (Cumulative)"] = None

        sel_col, _ = st.columns([1.8, 2.2])
        with sel_col:
            selected_label = st.selectbox(
                "Active Video Session",
                options=list(session_options.keys()),
                index=0,
                key="dashboard_session_selector",
                help="View metrics for an individual video session or cumulative totals across all sessions.",
            )
        selected_session_id = session_options[selected_label]

    stats = db.get_statistics(session_id=selected_session_id)
    session_events = db.get_all_events(session_id=selected_session_id)
    occupancy_history = db.get_occupancy_history(session_id=selected_session_id)

    render_top_metric_cards(stats, sessions, selected_session_id=selected_session_id)

    if int(stats.get("inconsistency_count", 0) or 0) > 0:
        st.warning(
            f"Counting Inconsistency Flagged: {stats['inconsistency_count']} exit event(s) occurred "
            "while occupancy was 0. Occupancy was clamped at 0 instead of displaying a negative count — "
            "verify Initial Occupancy or the counting line's entry/exit direction."
        )

    # Middle 3-column layout: Live Video Feed | Visitor Movement Analytics | Processing Status
    col_feed, col_move, col_status = st.columns([1.15, 1.35, 0.95], gap="medium")

    with col_feed:
        with st.container(border=True):
            active_session = (
                db.get_session(selected_session_id)
                if selected_session_id is not None
                else (sessions[0] if sessions else None)
            )
            raw_video_path = (
                str(active_session.get("processed_video_path") or "").strip()
                if active_session
                else ""
            )
            latest_video = Path(raw_video_path) if raw_video_path else None
            has_video = bool(latest_video and latest_video.is_file())

            badge_text = "● Completed" if has_video else "● Ready"
            badge_bg = "#DCFCE7" if has_video else "#EFF6FF"
            badge_fg = "#15803D" if has_video else "#1D4ED8"
            feed_title = (
                f"🎥 Live Video Feed (Session #{active_session['id']})"
                if active_session
                else "🎥 Live Video Feed"
            )
            st.markdown(
                f"""
                <div class="panel-header">
                    <div class="panel-title">{feed_title}</div>
                    <span style="background:{badge_bg};color:{badge_fg};padding:0.2rem 0.65rem;border-radius:999px;font-size:0.75rem;font-weight:700;">{badge_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if active_session is not None:
                if has_video:
                    st.video(str(latest_video))
                else:
                    st.markdown(
                        f"""
                        <div class="empty-feed-box">
                            <b>Processed video file unavailable for Session #{active_session['id']}.</b><br>
                            Showing recorded session counts below.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                # Use consistent metrics for the displayed session
                feed_stats = (
                    stats
                    if selected_session_id is not None
                    else db.get_statistics(session_id=int(active_session["id"]))
                )
                sess_entries = int(feed_stats.get("total_entries", 0) or 0)
                sess_exits = int(feed_stats.get("total_exits", 0) or 0)
                sess_occ = max(0, int(feed_stats.get("current_occupancy", 0) or 0))
                max_den = int(feed_stats.get("max_detected_density", 0) or 0)
                det_status = (
                    "✔ Person Detected"
                    if (max_den > 0 or sess_entries > 0 or sess_exits > 0)
                    else "● No People Detected"
                )
                st.markdown(
                    f"""
                    <div class="feed-footer">
                        <span class="detected-badge">{det_status}</span>
                        <span><b>In:</b> {sess_entries} &nbsp;|&nbsp; <b>Out:</b> {sess_exits} &nbsp;|&nbsp; <b>Inside:</b> {sess_occ}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="empty-feed-box">
                        <b>No processed video feed yet.</b><br>
                        Open <b>Video Upload</b> in the sidebar to upload CCTV footage and view bounding boxes &amp; temporary tracking IDs.
                    </div>
                    <div class="feed-footer">
                        <span class="detected-badge">● Awaiting Feed</span>
                        <span><b>In:</b> 0 &nbsp;|&nbsp; <b>Out:</b> 0 &nbsp;|&nbsp; <b>Inside:</b> 0</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_move:
        with st.container(border=True):
            m_head, m_filt = st.columns([1.4, 1.0])
            with m_head:
                st.markdown(
                    '<div class="panel-title">📊 Visitor Movement Analytics</div>',
                    unsafe_allow_html=True,
                )
            with m_filt:
                move_window = st.radio(
                    "Movement Window",
                    options=["1h", "6h", "1D"],
                    index=2,
                    horizontal=True,
                    label_visibility="collapsed",
                    key="dash_move_window",
                )

            filtered_move_events = filter_events_by_timeframe(session_events, move_window)
            bar_fig = build_movement_bar_figure(filtered_move_events)
            if bar_fig is not None:
                st.plotly_chart(bar_fig, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info(f"No entry or exit events recorded in the selected {move_window} window.")

    with col_status:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-title">⚙️ Processing Status</div>',
                unsafe_allow_html=True,
            )
            has_sessions = len(sessions) > 0
            if has_sessions:
                ring_html = """
                <div class="proc-ring-wrap">
                    <div class="proc-ring-outer proc-ring-ok">
                        <div class="proc-ring-inner proc-inner-ok">✓</div>
                    </div>
                    <div class="proc-status-title-ok">Processing Complete</div>
                    <div class="proc-status-sub">All systems are running smoothly</div>
                </div>
                """
                video_state = "Completed"
                peak_disp = str(stats.get("peak_occupancy_timestamp", "00:00"))
            else:
                ring_html = """
                <div class="proc-ring-wrap">
                    <div class="proc-ring-outer proc-ring-idle">
                        <div class="proc-ring-inner proc-inner-idle">●</div>
                    </div>
                    <div class="proc-status-title-idle">System Ready</div>
                    <div class="proc-status-sub">Upload a video to start counting</div>
                </div>
                """
                video_state = "Idle"
                peak_disp = "N/A"

            frames_proc = int(stats.get("total_frames_processed", 0) or 0)
            conf_val = float(stats.get("confidence_threshold", settings["confidence_threshold"]))
            st.markdown(
                ring_html
                + f"""
                <div class="proc-row">
                    <span class="proc-row-label">🎥 Frames Processed</span>
                    <span class="proc-row-val">{frames_proc:,}</span>
                </div>
                <div class="proc-row">
                    <span class="proc-row-label">🎯 Detection Confidence</span>
                    <span class="proc-row-val">{conf_val:.2f}</span>
                </div>
                <div class="proc-row">
                    <span class="proc-row-label">🕒 Peak Occupancy Time</span>
                    <span class="proc-row-val">{peak_disp}</span>
                </div>
                <div class="proc-row">
                    <span class="proc-row-label">📌 Video Status</span>
                    <span class="proc-row-val">{video_state}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Bottom 3-panel layout: Occupancy Trend | Key Insights | Additional Statistics
    col_trend, col_insights, col_extra = st.columns([1.45, 1.0, 0.95], gap="medium")

    with col_trend:
        with st.container(border=True):
            t_head, t_filt = st.columns([1.4, 1.0])
            with t_head:
                st.markdown(
                    '<div class="panel-title">📈 Occupancy Trend</div>',
                    unsafe_allow_html=True,
                )
            with t_filt:
                trend_window = st.radio(
                    "Trend Window",
                    options=["1h", "6h", "1D"],
                    index=2,
                    horizontal=True,
                    label_visibility="collapsed",
                    key="dash_trend_window",
                )

            trend_events = filter_events_by_timeframe(session_events, trend_window)
            trend_fig = build_occupancy_line_figure(
                events=trend_events,
                occupancy_history=occupancy_history,
                initial_occupancy=int(stats.get("initial_occupancy", 0) or 0),
            )
            if trend_fig is not None:
                st.plotly_chart(trend_fig, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("No occupancy trend data available yet. Process a video to plot occupancy over time.")

    with col_insights:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-title">⭐ Key Insights</div>',
                unsafe_allow_html=True,
            )
            insight_list = generate_key_insights(stats, session_events, occupancy_limit)
            for tone, icon, text in insight_list:
                st.markdown(
                    f"""
                    <div class="insight-item insight-{tone}">
                        <div class="insight-icon ii-{tone}">{icon}</div>
                        <div>{text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_extra:
        with st.container(border=True):
            st.markdown(
                '<div class="panel-title">📊 Additional Statistics</div>',
                unsafe_allow_html=True,
            )
            ratio_str = format_ratio(
                stats.get("entry_exit_ratio"),
                int(stats.get("total_entries", 0) or 0),
                int(stats.get("total_exits", 0) or 0),
            )
            net_footfall = int(stats.get("net_footfall", 0) or 0)
            total_movements = int(stats.get("total_movements", 0) or 0)
            lowest_occ = int(stats.get("lowest_occupancy", 0) or 0)

            r1_c1, r1_c2 = st.columns(2)
            with r1_c1:
                st.markdown(
                    f"""
                    <div class="mini-stat-card mini-blue">
                        <div>🚪</div>
                        <div class="mini-title">Entry / Exit Ratio</div>
                        <div class="mini-val">{ratio_str}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r1_c2:
                st.markdown(
                    f"""
                    <div class="mini-stat-card mini-green">
                        <div>⇄</div>
                        <div class="mini-title">Net Footfall</div>
                        <div class="mini-val">{format_signed_int(net_footfall)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            r2_c1, r2_c2 = st.columns(2)
            with r2_c1:
                st.markdown(
                    f"""
                    <div class="mini-stat-card mini-purple">
                        <div>👥</div>
                        <div class="mini-title">Total Movements</div>
                        <div class="mini-val">{total_movements:,}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r2_c2:
                st.markdown(
                    f"""
                    <div class="mini-stat-card mini-orange">
                        <div>⬇️</div>
                        <div class="mini-title">Lowest Occupancy</div>
                        <div class="mini-val">{lowest_occ:,}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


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
    st.image(preview_rgb, caption="Virtual Counting Line Preview (First Frame)", use_container_width=True)


def page_video_upload(db: VisitorDatabase, logger: EventLogger, settings: Dict) -> None:
    """Render the Video Upload and Processing page reusing the existing CV pipeline."""
    render_top_header(status_label="System Online", is_processing=False)
    st.subheader("Video Upload & Processing")

    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Drag and drop a CCTV video file here",
            type=["mp4", "avi"],
            help="Supported formats: MP4 and AVI",
        )
        st.caption("Supported formats: `.mp4`, `.avi` • Detects people only (no face recognition).")

    if uploaded_file is None:
        st.info("Upload an MP4 or AVI video above to view video metadata and start counting.")
        return

    safe_name = Path(uploaded_file.name).name
    upload_path = UPLOADS_DIR / safe_name
    if st.session_state.get("last_uploaded_name") != safe_name or not upload_path.exists():
        upload_path.write_bytes(uploaded_file.getbuffer())
        st.session_state["last_uploaded_name"] = safe_name

    try:
        info = VideoProcessor.get_video_info(str(upload_path))
    except Exception as exc:
        st.error(f"Unable to read uploaded video: {exc}")
        return

    with st.container(border=True):
        st.markdown("**Selected Video Information**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Video File", info.filename)
        m2.metric("Resolution", info.resolution)
        m3.metric("FPS", f"{info.fps}")
        m4.metric("Duration", f"{info.duration_seconds} s ({info.frame_count} frames)")

    cfg_col, prev_col = st.columns([1, 1.3], gap="medium")
    with cfg_col:
        with st.container(border=True):
            st.markdown("**Processing Configuration**")
            orientation = st.radio(
                "Counting Line Orientation",
                options=["horizontal", "vertical"],
                index=0 if settings["line_orientation"] == "horizontal" else 1,
                format_func=lambda v: v.capitalize(),
                horizontal=True,
            )
            position_ratio = st.slider(
                "Counting Line Position",
                min_value=0.10,
                max_value=0.90,
                value=float(settings["line_position_ratio"]),
                step=0.05,
            )
            dir_options = ["down", "up"] if orientation == "horizontal" else ["right", "left"]
            default_dir_idx = (
                dir_options.index(settings["entry_direction"])
                if settings["entry_direction"] in dir_options
                else 0
            )
            entry_direction = st.selectbox(
                "Direction Counting as Entry",
                options=dir_options,
                index=default_dir_idx,
                format_func=lambda d: f"{d.capitalize()} (Opposite = Exit)",
            )
            initial_occupancy = int(
                st.number_input(
                    "Initial Occupancy (already inside at start)",
                    min_value=0,
                    max_value=1000,
                    value=0,
                    step=1,
                )
            )
            confidence = st.slider(
                "Detection Confidence Threshold",
                min_value=0.20,
                max_value=0.80,
                value=float(settings["confidence_threshold"]),
                step=0.05,
            )
            start_btn = st.button("Start Processing", type="primary", use_container_width=True)

    with prev_col:
        with st.container(border=True):
            render_line_preview(
                str(upload_path),
                orientation,
                position_ratio,
                entry_direction,
                initial_occupancy,
            )

    if start_btn:
        timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"processed_{Path(safe_name).stem}_{timestamp_tag}.mp4"
        output_path = OUTPUT_DIR / output_filename

        progress_bar = st.progress(0, text="Initializing YOLOv8n and ByteTrack...")
        live_metrics_box = st.empty()
        live_preview_box = st.empty()
        frame_step = max(1, info.frame_count // 20)

        def on_progress(curr_frame: int, total_frames: int, annotated_bgr, live_stats: Dict) -> None:
            pct = min(100, int((curr_frame / max(1, total_frames)) * 100))
            progress_bar.progress(pct, text=f"Processing frame {curr_frame} of {total_frames}...")
            if curr_frame == 1 or curr_frame % frame_step == 0 or curr_frame == total_frames:
                with live_metrics_box.container():
                    lc1, lc2, lc3, lc4 = st.columns(4)
                    lc1.metric("Entries", live_stats.get("total_entries", 0))
                    lc2.metric("Exits", live_stats.get("total_exits", 0))
                    lc3.metric("Current Occupancy", live_stats.get("current_occupancy", 0))
                    lc4.metric("Peak Occupancy", live_stats.get("peak_occupancy", 0))
                frame_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                live_preview_box.image(
                    frame_rgb,
                    caption=f"Live Processing Preview (Frame {curr_frame}/{total_frames})",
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
                high_density_threshold=int(settings["high_density_threshold"]),
                speed_threshold_px_per_sec=float(settings["speed_threshold_px_per_sec"]),
                linger_seconds_threshold=float(settings["linger_seconds_threshold"]),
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

        progress_bar.progress(100, text="Processing Complete!")
        st.success(
            f"Processing completed for Session #{result['session_id']}! "
            f"Recorded {len(result['events'])} crossing event(s) in SQLite and JSONL."
        )
        st.session_state["last_processed_session_id"] = result["session_id"]
        st.session_state["last_processed_video_path"] = result["output_video_path"]

    last_sid = st.session_state.get("last_processed_session_id")
    last_vid = str(st.session_state.get("last_processed_video_path") or "").strip()
    if last_sid is not None and last_vid and Path(last_vid).is_file():
        with st.container(border=True):
            st.markdown("**Processed Video Preview**")
            s_stats = db.get_statistics(session_id=last_sid)
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Total Entries", s_stats["total_entries"])
            r2.metric("Total Exits", s_stats["total_exits"])
            r3.metric("Current Occupancy", s_stats["current_occupancy"])
            r4.metric("Peak Occupancy", s_stats["peak_occupancy"])
            out_file = Path(last_vid)
            st.video(str(out_file))
            st.download_button(
                label="Download Processed Video",
                data=out_file.read_bytes(),
                file_name=out_file.name,
                mime="video/mp4",
            )


def page_analytics(db: VisitorDatabase, settings: Dict) -> None:
    """Render the detailed Analytics page with daily, hourly, occupancy, and date filtering."""
    render_top_header(status_label="System Online", is_processing=False)
    st.subheader("Visitor Analytics & Trends")

    sessions = db.get_all_sessions()
    all_events = db.get_all_events()
    if not sessions:
        st.info("No processed videos found yet. Upload and process a video first to explore analytics.")
        return

    # Date & Session Filters
    f_col1, f_col2 = st.columns(2)
    event_dates = sorted(
        {
            dt.date()
            for ev in all_events
            for dt in [parse_event_datetime(str(ev.get("timestamp", "")))]
            if dt is not None
        }
    )
    with f_col1:
        date_options = ["All Dates"] + [d.strftime("%Y-%m-%d") for d in event_dates]
        selected_date = st.selectbox("Filter by Date", options=date_options)
    with f_col2:
        sess_options: Dict[str, Optional[int]] = {}
        for idx, s in enumerate(sessions):
            tag = " (Latest)" if idx == 0 else ""
            sess_options[f"Session #{s['id']} — {s['video_name']}{tag} ({s['created_at']})"] = int(s["id"])
        sess_options["All Sessions (Cumulative)"] = None
        selected_sess_label = st.selectbox("Filter by Session", options=list(sess_options.keys()))
        selected_sess_id = sess_options[selected_sess_label]

    events = db.get_all_events(session_id=selected_sess_id)
    if selected_date != "All Dates":
        events = [
            ev
            for ev in events
            if str(ev.get("timestamp", "")).startswith(selected_date)
        ]

    base_stats = db.get_statistics(session_id=selected_sess_id)
    initial_occ = int(base_stats.get("initial_occupancy", 0) or 0)
    entries = sum(1 for e in events if e["event_type"] == "entry")
    exits = sum(1 for e in events if e["event_type"] == "exit")

    if selected_date == "All Dates":
        peak_occ = int(base_stats.get("peak_occupancy", initial_occ) or 0)
        lowest_occ = int(base_stats.get("lowest_occupancy", initial_occ) or 0)
        inconsistency_cnt = int(base_stats.get("inconsistency_count", 0) or 0)
    else:
        running = initial_occ
        peak_occ = initial_occ
        lowest_occ = initial_occ
        inconsistency_cnt = 0
        for ev in reversed(events):
            if ev["event_type"] == "entry":
                running += 1
            else:
                if running <= 0:
                    inconsistency_cnt += 1
                    running = 0
                else:
                    running -= 1
            peak_occ = max(peak_occ, running)
            lowest_occ = min(lowest_occ, running)

    if inconsistency_cnt > 0:
        st.warning(
            f"Counting Inconsistency Flagged: {inconsistency_cnt} exit event(s) occurred while occupancy was 0."
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Entries (Filtered)", entries)
    m2.metric("Exits (Filtered)", exits)
    m3.metric("Peak Occupancy", peak_occ)
    m4.metric("Lowest Occupancy", lowest_occ)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**Daily Visitor Entries vs Exits**")
            if events:
                daily_rows = []
                for ev in events:
                    dt = parse_event_datetime(str(ev.get("timestamp", "")))
                    if dt:
                        daily_rows.append({"Date": dt.strftime("%Y-%m-%d"), "event_type": ev["event_type"]})
                ddf = pd.DataFrame(daily_rows)
                daily_grouped = (
                    ddf.groupby(["Date", "event_type"]).size().unstack(fill_value=0).reset_index().sort_values("Date")
                )
                d_entries = daily_grouped["entry"].tolist() if "entry" in daily_grouped.columns else [0] * len(daily_grouped)
                d_exits = daily_grouped["exit"].tolist() if "exit" in daily_grouped.columns else [0] * len(daily_grouped)
                daily_fig = go.Figure(
                    data=[
                        go.Bar(name="Entries", x=daily_grouped["Date"], y=d_entries, marker_color="#2563EB"),
                        go.Bar(name="Exits", x=daily_grouped["Date"], y=d_exits, marker_color="#F97316"),
                    ]
                )
                daily_fig.update_layout(
                    barmode="group",
                    height=260,
                    margin=dict(l=10, r=10, t=25, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#FFFFFF",
                    yaxis=dict(gridcolor="#E2E8F0"),
                )
                st.plotly_chart(daily_fig, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("No crossing events match the selected filter.")

    with c2:
        with st.container(border=True):
            st.markdown("**Hourly Visitor Movement**")
            if events:
                hourly_rows = []
                for ev in events:
                    dt = parse_event_datetime(str(ev.get("timestamp", "")))
                    if dt:
                        hourly_rows.append(
                            {
                                "hour_dt": dt.replace(minute=0, second=0, microsecond=0),
                                "Hour": dt.strftime("%I %p"),
                                "event_type": ev["event_type"],
                            }
                        )
                hdf = pd.DataFrame(hourly_rows)
                h_grouped = (
                    hdf.groupby(["hour_dt", "Hour", "event_type"])
                    .size()
                    .unstack(fill_value=0)
                    .reset_index()
                    .sort_values("hour_dt")
                )
                h_entries = h_grouped["entry"].tolist() if "entry" in h_grouped.columns else [0] * len(h_grouped)
                h_exits = h_grouped["exit"].tolist() if "exit" in h_grouped.columns else [0] * len(h_grouped)
                hourly_fig = go.Figure(
                    data=[
                        go.Bar(name="Entries", x=h_grouped["Hour"], y=h_entries, marker_color="#2563EB"),
                        go.Bar(name="Exits", x=h_grouped["Hour"], y=h_exits, marker_color="#F97316"),
                    ]
                )
                hourly_fig.update_layout(
                    barmode="group",
                    height=260,
                    margin=dict(l=10, r=10, t=25, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="#FFFFFF",
                    yaxis=dict(gridcolor="#E2E8F0"),
                )
                st.plotly_chart(hourly_fig, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("No hourly movement data for the selected filter.")

    with st.container(border=True):
        st.markdown("**Occupancy Trend**")
        occ_history = db.get_occupancy_history(session_id=selected_sess_id)
        occ_fig = build_occupancy_line_figure(events=events, occupancy_history=occ_history, initial_occupancy=initial_occ)
        if occ_fig is not None:
            st.plotly_chart(occ_fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("No occupancy points recorded for this selection.")

    with st.container(border=True):
        st.markdown("**Processed Sessions Summary**")
        sess_df = pd.DataFrame(sessions)[
            [
                "id",
                "video_name",
                "initial_occupancy",
                "total_entries",
                "total_exits",
                "current_occupancy",
                "peak_occupancy",
                "lowest_occupancy",
                "confidence_threshold",
                "total_frames_processed",
                "average_processing_fps",
                "created_at",
            ]
        ]
        sess_df.columns = [
            "Session ID",
            "Video",
            "Initial Occ.",
            "Entries",
            "Exits",
            "Current Occ.",
            "Peak Occ.",
            "Lowest Occ.",
            "Confidence",
            "Frames",
            "Avg FPS",
            "Processed At",
        ]
        st.dataframe(sess_df, use_container_width=True, hide_index=True)


def page_event_history(db: VisitorDatabase, logger: EventLogger) -> None:
    """Render the Event History table with date and event-type filters."""
    render_top_header(status_label="System Online", is_processing=False)
    st.subheader("Visitor Event History")

    events = db.get_all_events()
    if not events:
        st.info("No entry or exit events have been recorded yet.")
        return

    df = pd.DataFrame(events)
    df["event_date"] = df["timestamp"].astype(str).str.slice(0, 10)

    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        dates = ["All Dates"] + sorted(df["event_date"].dropna().unique().tolist(), reverse=True)
        date_filter = st.selectbox("Filter by Date", options=dates)
    with fc2:
        event_filter = st.selectbox("Filter by Event Type", options=["All", "entry", "exit"])
    with fc3:
        videos = ["All Videos"] + sorted({str(v) for v in df["video_name"].dropna().unique() if v})
        video_filter = st.selectbox("Filter by Video", options=videos)
    with fc4:
        session_ids = ["All Sessions"] + sorted(
            {int(s) for s in df["session_id"].dropna().unique()},
            reverse=True,
        )
        session_filter = st.selectbox("Filter by Session ID", options=session_ids)

    filtered = df.copy()
    if date_filter != "All Dates":
        filtered = filtered[filtered["event_date"] == date_filter]
    if event_filter != "All":
        filtered = filtered[filtered["event_type"] == event_filter]
    if video_filter != "All Videos":
        filtered = filtered[filtered["video_name"] == video_filter]
    if session_filter != "All Sessions":
        filtered = filtered[filtered["session_id"] == int(session_filter)]

    display_df = filtered[
        ["timestamp", "tracking_id", "event_type", "video_timestamp", "occupancy_after", "video_name", "session_id"]
    ].copy()
    display_df["occupancy_after"] = display_df["occupancy_after"].apply(
        lambda val: f"0 (exit at 0 ⚠️)" if int(val) < 0 else str(int(val))
    )
    display_df["event_type"] = display_df["event_type"].str.title()
    display_df.columns = [
        "Event Timestamp",
        "Temporary Tracking ID",
        "Event Type",
        "Video Time",
        "Occupancy After Event",
        "Video File",
        "Session ID",
    ]

    with st.container(border=True):
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                label="Download Events (CSV)",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name="visitor_events.csv",
                mime="text/csv",
            )
        with d2:
            jsonl_text = LOG_PATH.read_text(encoding="utf-8") if LOG_PATH.exists() else ""
            st.download_button(
                label="Download Events (JSONL)",
                data=jsonl_text.encode("utf-8"),
                file_name="events.jsonl",
                mime="application/json",
            )

    with st.expander("View Raw JSONL Log (`logs/events.jsonl`)"):
        recent_jsonl = logger.read_events(limit=25)
        if recent_jsonl:
            st.json(recent_jsonl)
        else:
            st.info("JSONL log file is empty.")


def page_settings(db: VisitorDatabase, logger: EventLogger, settings: Dict) -> None:
    """Render the Settings page preserving defaults unless updated by the user."""
    render_top_header(status_label="System Online", is_processing=False)
    st.subheader("System & Detection Settings")

    with st.container(border=True):
        with st.form("settings_form"):
            c1, c2 = st.columns(2)
            with c1:
                conf = st.slider(
                    "Detection Confidence Threshold",
                    min_value=0.20,
                    max_value=0.85,
                    value=float(settings["confidence_threshold"]),
                    step=0.05,
                )
                occ_limit = st.number_input(
                    "Occupancy Limit",
                    min_value=1,
                    max_value=500,
                    value=int(settings["occupancy_limit"]),
                    step=1,
                )
                density_thresh = st.number_input(
                    "High Crowd Density Threshold (people/frame)",
                    min_value=1,
                    max_value=200,
                    value=int(settings["high_density_threshold"]),
                    step=1,
                )
            with c2:
                orientation = st.radio(
                    "Default Virtual Counting Line Orientation",
                    options=["horizontal", "vertical"],
                    index=0 if settings["line_orientation"] == "horizontal" else 1,
                    format_func=lambda v: v.capitalize(),
                    horizontal=True,
                )
                line_ratio = st.slider(
                    "Default Counting Line Position",
                    min_value=0.10,
                    max_value=0.90,
                    value=float(settings["line_position_ratio"]),
                    step=0.05,
                )
                dir_opts = ["down", "up"] if orientation == "horizontal" else ["right", "left"]
                dir_idx = dir_opts.index(settings["entry_direction"]) if settings["entry_direction"] in dir_opts else 0
                entry_dir = st.selectbox(
                    "Default Entry Direction",
                    options=dir_opts,
                    index=dir_idx,
                    format_func=lambda d: d.capitalize(),
                )
                speed_thresh = st.number_input(
                    "Rapid Movement Alert Threshold (px/sec)",
                    min_value=50.0,
                    max_value=1000.0,
                    value=float(settings["speed_threshold_px_per_sec"]),
                    step=25.0,
                )
                linger_secs = st.number_input(
                    "Stationary Linger Alert Threshold (seconds)",
                    min_value=2.0,
                    max_value=60.0,
                    value=float(settings["linger_seconds_threshold"]),
                    step=1.0,
                )

            saved = st.form_submit_button("Save Settings", type="primary")
            if saved:
                settings.update(
                    {
                        "confidence_threshold": float(conf),
                        "occupancy_limit": int(occ_limit),
                        "line_orientation": orientation,
                        "line_position_ratio": float(line_ratio),
                        "entry_direction": entry_dir,
                        "high_density_threshold": int(density_thresh),
                        "speed_threshold_px_per_sec": float(speed_thresh),
                        "linger_seconds_threshold": float(linger_secs),
                    }
                )
                st.success("Settings saved and applied as defaults.")

    with st.container(border=True):
        st.markdown("**Database & Log Maintenance**")
        st.caption("Clear stored SQLite sessions/events and JSONL event logs if you want a fresh start.")
        if st.button("Reset Stored Database & Logs"):
            db.clear_all_data()
            logger.clear_logs()
            st.session_state.pop("last_processed_session_id", None)
            st.session_state.pop("last_processed_video_path", None)
            st.success("Cleared SQLite database and JSONL logs.")
            st.rerun()


def page_about() -> None:
    """Render the About page explaining architecture, formulas, and privacy guarantees."""
    render_top_header(status_label="System Online", is_processing=False)
    st.subheader("About Visitor Counting System")

    with st.container(border=True):
        st.markdown(
            """
            The **AI-Based People Detection & Visitor Counting System** helps monitor visitor flow and
            room occupancy in spaces such as malls, hospitals, colleges, railway stations, and offices
            using prerecorded CCTV video footage.

            ### Privacy-First Design
            - **Detects people only** (COCO class `0` via pretrained **YOLOv8n**).
            - **Temporary tracking IDs only** via **ByteTrack** to prevent counting the same person twice.
            - **No face recognition**, no facial embeddings, and no personal identities are ever stored.

            ### Key Formulas
            - **Current Occupancy** = `Initial Occupancy + Total Entries - Total Exits`
            - **Net Footfall** = `Total Entries - Total Exits`
            - **Total Movements** = `Total Entries + Total Exits`
            - **Entry / Exit Ratio** = `Total Entries / Total Exits`

            ### Technology Stack
            - **Computer Vision**: Python, OpenCV, Ultralytics YOLOv8n, ByteTrack, NumPy
            - **Storage**: SQLite (`database/visitors.db`) & JSONL (`logs/events.jsonl`)
            - **Dashboard**: Streamlit & Plotly
            """
        )


def main() -> None:
    """Configure Streamlit page, inject light-theme styling, and route sidebar pages."""
    st.set_page_config(
        page_title="AI-Based People Detection & Visitor Counting System",
        page_icon="🚶",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    settings = init_settings()
    db, logger = get_storage()
    selected_page = render_sidebar()

    if selected_page == "Dashboard":
        page_dashboard(db, settings)
    elif selected_page == "Video Upload":
        page_video_upload(db, logger, settings)
    elif selected_page == "Analytics":
        page_analytics(db, settings)
    elif selected_page == "Event History":
        page_event_history(db, logger)
    elif selected_page == "Settings":
        page_settings(db, logger, settings)
    elif selected_page == "About":
        page_about()


if __name__ == "__main__":
    main()
