# AI-Based People Detection and Visitor Counting System

A beginner-friendly Deep Learning and Computer Vision application that detects people in prerecorded CCTV footage, tracks them with temporary IDs, counts entries and exits across a configurable virtual counting line, calculates current occupancy, and presents live analytics in a Streamlit web dashboard.

> **Privacy Notice:** This system only detects the `person` class (COCO class `0`) and uses temporary ByteTrack IDs to avoid duplicate counting. It does **not** perform face recognition, store facial embeddings, or identify individuals.

---

## Features

- **Video Upload & Metadata Inspection**: Upload `.mp4` or `.avi` CCTV videos and view FPS, resolution, duration, and total frame count.
- **Pretrained YOLO Person Detection**: Uses Ultralytics YOLOv8 (`yolov8n.pt`) filtered strictly to the `person` class.
- **ByteTrack Object Tracking**: Maintains consistent temporary tracking IDs across consecutive frames without training from scratch.
- **Configurable Virtual Counting Line**: Choose horizontal or vertical orientation, line position, and entry direction; prevents duplicate counts from bounding-box jitter.
- **Visitor Statistics**: Computes `Current Occupancy = Total Entries - Total Exits`.
- **Dual Persistence**: Stores sessions and events in **SQLite** (`database/visitors.db`) and appends one JSON object per line to **JSONL** (`logs/events.jsonl`).
- **4-Page Streamlit Dashboard**:
  1. **Home / Dashboard** — Live metric cards, summary chart, recent events, and latest processed video.
  2. **Video Processing** — Video upload, counting-line preview, live processing progress, and downloadable annotated MP4.
  3. **Visitor Statistics** — Session filtering, entry/exit charts, occupancy trend, and session history table.
  4. **Event History** — Filterable event table, CSV/JSONL downloads, and raw JSONL preview.

---

## Project Structure

```text
visitor_counting_system/
│
├── app.py                     # Streamlit 4-page dashboard
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation
│
├── models/
│   └── yolov8n.pt             # Pretrained YOLO model weights
│
├── modules/
│   ├── __init__.py            # End-to-end processing pipeline orchestrator
│   ├── video_processor.py     # OpenCV video validation, metadata, frame I/O
│   ├── person_detector.py     # Pretrained YOLO person-only detector
│   ├── object_tracker.py      # ByteTrack wrapper for temporary IDs
│   ├── line_counter.py        # Virtual line crossing & occupancy logic
│   ├── database.py            # SQLite session & event storage
│   └── event_logger.py        # JSONL event logger
│
├── database/
│   └── visitors.db            # SQLite database (auto-created)
│
├── logs/
│   └── events.jsonl           # JSON Lines event log (auto-created)
│
├── uploads/                   # Uploaded CCTV videos
│
└── output/
    └── processed_videos/      # Annotated output videos
```

---

## Setup & Installation

1. Navigate to the project folder:
   ```bash
   cd visitor_counting_system
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Optional)* Pre-downloaded weights are stored in `models/yolov8n.pt`. If missing, Ultralytics will download `yolov8n.pt` automatically on first run when online.

---

## Running the Application

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

Then open the local URL printed in your terminal (typically `http://localhost:8501`), go to **Video Processing**, upload an `.mp4` or `.avi` video, adjust the virtual counting line if needed, and click **Process Video**.
