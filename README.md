# RTSP Video Chunking POC

A standalone proof-of-concept service that connects to live CCTV cameras over RTSP, re-encodes incoming video using FFmpeg (`libx264`), splits it into approximately **5-second MP4 chunks**, validates each chunk with FFprobe, stores metadata in SQLite, and exposes Swagger UI endpoints to start, monitor, and stop recordings.

---

## 1. Project Overview

The goal is to keep **one active RTSP connection per camera** instead of opening the camera URL repeatedly from different services.

```text
RTSP Camera → FFmpeg (libx264) → .staging/*.part → FFprobe Validation → completed/*.mp4 + SQLite
```

---

## 2. Technologies Used

- **Python 3.12.3**
- **FastAPI** + **Uvicorn** (async REST API & Swagger UI)
- **Pydantic v2** + **Pydantic Settings** (`.env` configuration)
- **SQLite** (WAL mode, embedded — no external database needed)
- **FFmpeg 6.1.1** (`libx264` software re-encoding & segment muxer)
- **FFprobe 6.1.1** (JSON validation of MP4 container, codec, pixel format, resolution, FPS, duration, and keyframes)
- **psutil** (host & FFmpeg process CPU/RAM monitoring)
- **pytest** + **httpx** (automated tests)

*(Note: `opencv-python-headless` is included in `requirements.txt` for the planned Step 4 frame-extraction module, which is **not implemented yet**.)*

---

## 3. Project Architecture & Folder Structure

```text
rtsp-video-chunking-poc/
├── app/
│   ├── main.py                      # FastAPI app, lifespan startup/shutdown, routers
│   ├── api/
│   │   ├── dependencies.py          # Shared app.state dependency getters
│   │   └── routes/
│   │       ├── health.py            # GET /api/health
│   │       ├── streams.py           # POST /start, POST /stop, GET /{camera_id}/status
│   │       └── chunks.py            # Planned (not implemented yet)
│   ├── config/
│   │   └── settings.py              # Pydantic Settings loader & validation
│   ├── models/
│   │   ├── enums.py                 # StreamStatus, ChunkStatus, ProcessingStatus, FrameStatus
│   │   └── domain.py                # Dataclasses & UTC helpers
│   ├── schemas/
│   │   ├── stream.py                # Request/response schemas for stream APIs
│   │   └── chunk.py                 # Planned (not implemented yet)
│   ├── services/
│   │   ├── chunk_storage.py         # Isolated recordings/ & temp_frames/ manager
│   │   ├── metadata_store.py        # Async SQLite (WAL) repository
│   │   ├── ffmpeg_recorder.py       # Async FFmpeg libx264 subprocess wrapper
│   │   ├── chunk_finalizer.py       # Live CSV tailer, FFprobe check, atomic promote/quarantine
│   │   ├── stream_manager.py        # Multi-camera lifecycle, locking, reconnect, recovery
│   │   └── chunk_reader.py          # Planned Step 4 (not implemented yet)
│   └── utils/
│       ├── ffprobe.py               # Async FFprobe metadata & keyframe helpers
│       ├── locking.py               # Cross-process advisory file lock (fcntl.flock)
│       ├── logging.py               # Logging setup with automatic RTSP redaction
│       ├── redaction.py             # Masks usernames, passwords, and secret query tokens
│       └── system_metrics.py        # Host & FFmpeg CPU/RAM snapshots
├── data/                            # SQLite DB location (gitignored)
├── recordings/                      # Per-camera MP4 chunks (gitignored, .gitkeep tracked)
├── tests/                           # Automated unit & synthetic integration tests
├── .env.example                     # Safe configuration template (no credentials)
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

Runtime output layout per camera (gitignored):

```text
recordings/<camera_id>/
├── .staging/        # Unfinished .part files actively written by FFmpeg
├── completed/       # Verified, atomically renamed chunk_000001.mp4 files
├── quarantined/     # Corrupt or incomplete chunks
└── state/           # Per-run segments_<run_id>.csv & camera.lock
```

---

## 4. Setup & Installation

### Prerequisites
- Python **3.12.3**
- FFmpeg & FFprobe **6.1.1** with `libx264` support

### Steps
```bash
cd rtsp-video-chunking-poc
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install pip==25.1.1
pip install -r requirements.txt
cp .env.example .env
```

Verify FFmpeg and `libx264`:
```bash
ffmpeg -version | head -n 1
ffprobe -version | head -n 1
ffmpeg -hide_banner -encoders | grep libx264
```

Run tests:
```bash
pytest
```

---

## 5. Configuring the RTSP URL Securely

- **Do not** hardcode RTSP URLs, usernames, or passwords in Python files, `.env.example`, or README.
- Supply the `rtsp://` (or `rtsps://`) URL at runtime through Swagger UI or an HTTP client calling `POST /api/streams/start`.
- URL-encode special characters in passwords (for example, encode `@` as `%40`).
- All logs, database records (`redacted_rtsp_url`, `last_error`), and API responses automatically mask credentials.
- `.env` is excluded from Git via `.gitignore`.

---

## 6. Starting the FastAPI Application

With `.venv` activated:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

*(Run with a single worker so all API requests share the same in-process `StreamManager`.)*

---

## 7. Accessing Swagger UI

Open your browser at:

```text
http://127.0.0.1:8000/docs
```

---

## 8. Available APIs

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Basic server health and active encoding configuration summary |
| `POST` | `/api/streams/start` | Validate input and start live RTSP recording for a camera (`409` if already active) |
| `POST` | `/api/streams/stop` | Gracefully stop an active camera recording and finalize its closing chunk |
| `GET` | `/api/streams/{camera_id}/status` | Current stream status, completed chunk count, latest chunk info, FFmpeg metrics, and redacted error |

Example `POST /api/streams/start` body:
```json
{
  "camera_id": "camera_001",
  "rtsp_url": "rtsp://<USERNAME>:<URL_ENCODED_PASSWORD>@<CAMERA_HOST>:<PORT>/streaming/channels/101"
}
```

Example `POST /api/streams/stop` body:
```json
{
  "camera_id": "camera_001"
}
```

---

## 9. Current Implementation Status

**Steps 1–3 Completed (+ Swagger Stream Control APIs):**
- **Step 1:** Config loader, status enums, dataclasses, UTC helpers, RTSP credential redaction, redacted logging, file locking, and `psutil` metrics.
- **Step 2:** Isolated `ChunkStorage` (`recordings/` vs `temp_frames/`) and async SQLite WAL `MetadataStore` (`streams`, `chunks`, and `extracted_frames` schema).
- **Step 3:** Async `ffprobe` validator, `FFmpegRecorder` (`libx264`, closed GOP, ~5s forced keyframes, live progress & redacted stderr), `ChunkFinalizer` (atomic promotion & quarantine, playable partial retention), and `StreamManager` (3-layer duplicate prevention, capacity checks, stall watchdog, exponential reconnect backoff, startup recovery, graceful shutdown).
- **API Layer:** FastAPI `lifespan` integration with shared `StreamManager`, `POST /api/streams/start`, `POST /api/streams/stop`, and `GET /api/streams/{camera_id}/status`.

---

## 10. Planned Next Steps (Not Implemented Yet)

- **Step 4:** OpenCV frame extraction (`app/services/chunk_reader.py`) and restart-safe 3-minute temporary-frame auto-cleanup worker (`temp_frames/` only — permanent MP4 chunks in `recordings/` are kept).
- **Step 5:** Chunk listing, chunk details, and frame-reading REST APIs (`app/api/routes/chunks.py`, `app/schemas/chunk.py`).
