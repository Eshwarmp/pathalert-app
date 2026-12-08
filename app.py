import csv
import io
import os
import urllib.request
import json
import time
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Page Configuration & Theme Styling (Matches PATHALERT Presentation Palette)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PATHALERT | Pedestrian Hazard Detection",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #18181B;
        color: #F4F4F5;
    }
    .hero-banner {
        background: linear-gradient(135deg, #27272A 0%, #1F1218 100%);
        border-left: 5px solid #F27D9D;
        padding: 1.25rem 1.5rem;
        border-radius: 10px;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        color: #F27D9D;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: 0.5px;
    }
    .hero-subtitle {
        color: #D4D4D8;
        font-size: 1rem;
        margin-top: 0.25rem;
    }
    .metric-card {
        background-color: #27272A;
        border: 1px solid #3F3F46;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .metric-value {
        color: #F27D9D;
        font-size: 1.6rem;
        font-weight: 700;
    }
    .metric-label {
        color: #A1A1AA;
        font-size: 0.85rem;
        margin-top: 0.2rem;
    }
    .alert-danger {
        background-color: #450A0A;
        border: 1px solid #E11D48;
        border-left: 6px solid #E11D48;
        color: #FFE4E6;
        padding: 1rem 1.25rem;
        border-radius: 8px;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    .alert-safe {
        background-color: #052E16;
        border: 1px solid #22C55E;
        border-left: 6px solid #22C55E;
        color: #DCFCE7;
        padding: 1rem 1.25rem;
        border-radius: 8px;
        font-weight: 600;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Persistent Testing History Storage
# ---------------------------------------------------------------------------
HISTORY_DIR = Path("testing_history")
HISTORY_IMG_DIR = HISTORY_DIR / "images"
HISTORY_JSON = HISTORY_DIR / "history_log.json"


def ensure_history_dirs() -> None:
    HISTORY_IMG_DIR.mkdir(parents=True, exist_ok=True)


def load_history() -> list[dict]:
    if HISTORY_JSON.exists():
        try:
            with open(HISTORY_JSON, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
        except Exception:
            return []
    return []


def save_history_entry(
    filename: str,
    test_type: str,
    counts: Counter,
    latency_ms: float | None,
    conf_thresh: float,
    annotated_rgb=None,
) -> None:
    ensure_history_dirs()
    history = load_history()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    saved_img_path = ""
    if annotated_rgb is not None:
        safe_stem = Path(filename).stem.replace(" ", "_")
        img_name = f"{stamp}_{safe_stem}.jpg"
        dest = HISTORY_IMG_DIR / img_name
        Image.fromarray(annotated_rgb).save(dest, format="JPEG", quality=90)
        saved_img_path = str(dest)

    entry = {
        "timestamp": now_str,
        "filename": filename,
        "type": test_type,
        "total_hazards": int(sum(counts.values())),
        "hazards_breakdown": dict(counts),
        "hazards_summary": ", ".join(f"{v} {k}" for k, v in counts.items()) if counts else "None (Path Clear)",
        "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
        "confidence_threshold": round(conf_thresh, 2),
        "annotated_image": saved_img_path,
    }
    history.insert(0, entry)  # Most recent first
    with open(HISTORY_JSON, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def clear_history() -> None:
    if HISTORY_JSON.exists():
        HISTORY_JSON.unlink()
    if HISTORY_IMG_DIR.exists():
        for p in HISTORY_IMG_DIR.glob("*"):
            if p.is_file():
                p.unlink()


# ---------------------------------------------------------------------------
# Helpers: Model Loading & Voice Alert
# ---------------------------------------------------------------------------
def ensure_model_file(model_path: Path) -> Path:
    """Download best.pt automatically in cloud deployments if MODEL_URL is configured."""
    if model_path.exists() and model_path.is_file():
        return model_path

    model_url = os.environ.get("MODEL_URL", "")
    if not model_url:
        try:
            model_url = st.secrets.get("MODEL_URL", "")
        except Exception:
            model_url = ""

    if model_url:
        with st.spinner("Downloading YOLOv11m weights (one-time setup)..."):
            model_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(model_url, str(model_path))
    return model_path


@st.cache_resource(show_spinner="Loading YOLOv11m model weights...")
def load_yolo_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def speak_alert(message: str) -> None:
    """Trigger browser Web Speech API TTS for hands-free pedestrian alerts."""
    safe_msg = message.replace('"', '\\"').replace("'", "\\'")
    components.html(
        f"""
        <script>
        if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
            const utter = new SpeechSynthesisUtterance("{safe_msg}");
            utter.rate = 1.05;
            utter.pitch = 1.0;
            window.speechSynthesis.speak(utter);
        }}
        </script>
        """,
        height=0,
    )


def summarize_detections(result, model_names: dict):
    """Extract class counts, max confidence, and per-detection rows."""
    boxes = result.boxes
    counts = Counter()
    rows = []
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = model_names.get(cls_id, f"Class {cls_id}")
            counts[label] += 1
            x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
            rows.append(
                {
                    "Hazard Class": label,
                    "Confidence": f"{conf * 100:.1f}%",
                    "Bounding Box (px)": f"({x1}, {y1}) → ({x2}, {y2})",
                }
            )
    return counts, rows


def render_alert_banner(counts: Counter, voice_enabled: bool):
    if not counts:
        st.markdown(
            '<div class="alert-safe">✅ Path Clear — No pedestrian hazards detected above the confidence threshold.</div>',
            unsafe_allow_html=True,
        )
        return

    parts = [f"{cnt} {name}" for name, cnt in counts.items()]
    summary_text = ", ".join(parts)
    st.markdown(
        f'<div class="alert-danger">⚠️ HAZARD ALERT: Detected {summary_text}. Exercise caution!</div>',
        unsafe_allow_html=True,
    )
    if voice_enabled:
        spoken_items = ", ".join(counts.keys())
        speak_alert(f"Caution. Hazard detected ahead: {spoken_items}")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">PATHALERT</div>
        <div class="hero-subtitle">
            AI-Enabled Real-Time Hazard Identification for Safer Pedestrian Navigation &bull;
            Nitte Meenakshi Institute of Technology (ISE)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Model & Demo Settings")

    default_weights = "best.pt"
    model_path_input = st.text_input(
        "Path to YOLOv11m Weights (.pt)",
        value=default_weights,
        help="Place your >100MB best.pt file in this folder or paste its full local path.",
    )

    model_file = ensure_model_file(Path(model_path_input).expanduser())
    model = None

    if model_file.exists() and model_file.is_file():
        size_mb = model_file.stat().st_size / (1024 * 1024)
        st.success(f"Model found: `{model_file.name}` ({size_mb:.1f} MB)")
        try:
            model = load_yolo_model(str(model_file))
            st.caption(f"Classes: {', '.join(model.names.values())}")
        except Exception as exc:
            st.error(f"Failed to load model: {exc}")
    else:
        st.warning(
            f"`{model_path_input}` not found.\n\n"
            "Copy your `best.pt` file into the app directory or enter its full path above."
        )

    st.divider()
    conf_threshold = st.slider("Confidence Threshold", 0.10, 0.95, 0.35, 0.05)
    iou_threshold = st.slider("IoU (NMS) Threshold", 0.10, 0.90, 0.45, 0.05)
    voice_alerts = st.toggle("🔊 Voice Safety Alerts", value=True)

    st.divider()
    history_count = len(load_history())
    st.metric("Saved Test Records", history_count)
    st.caption("Team: Eshwar M P • Kishan G • Manvith Kumar N M • Sushmitha D S")


# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_img, tab_vid, tab_cam, tab_hist = st.tabs(
    ["🖼️ Image Detection", "🎬 Video Analysis", "📷 Live Webcam Demo", "📜 Testing History"]
)

# === TAB 1: IMAGE DETECTION ===
with tab_img:
    uploaded_img = st.file_uploader(
        "Upload a road or sidewalk image",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )

    if uploaded_img is not None:
        pil_img = Image.open(uploaded_img).convert("RGB")
        if model is None:
            st.image(pil_img, caption="Uploaded Image (load best.pt to run detection)", use_container_width=True)
        else:
            t0 = time.perf_counter()
            results = model.predict(
                source=pil_img,
                conf=conf_threshold,
                iou=iou_threshold,
                verbose=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            res = results[0]
            annotated_bgr = res.plot()
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            counts, rows = summarize_detections(res, model.names)

            # Log this test once per unique image + threshold combination
            run_key = (uploaded_img.name, uploaded_img.size, round(conf_threshold, 2), round(iou_threshold, 2))
            if st.session_state.get("last_logged_img_key") != run_key:
                save_history_entry(
                    filename=uploaded_img.name,
                    test_type="Image",
                    counts=counts,
                    latency_ms=elapsed_ms,
                    conf_thresh=conf_threshold,
                    annotated_rgb=annotated_rgb,
                )
                st.session_state["last_logged_img_key"] = run_key

            render_alert_banner(counts, voice_alerts)

            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-value">{sum(counts.values())}</div>'
                    '<div class="metric-label">Total Hazards Detected</div></div>',
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-value">{len(counts)}</div>'
                    '<div class="metric-label">Distinct Hazard Classes</div></div>',
                    unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-value">{elapsed_ms:.1f} ms</div>'
                    '<div class="metric-label">Inference Latency</div></div>',
                    unsafe_allow_html=True,
                )

            st.write("")
            col_orig, col_det = st.columns(2)
            with col_orig:
                st.subheader("Original Input")
                st.image(pil_img, use_container_width=True)
            with col_det:
                st.subheader("PATHALERT Detection")
                st.image(annotated_rgb, use_container_width=True)

            if rows:
                st.subheader("Detection Details")
                st.dataframe(rows, use_container_width=True, hide_index=True)

# === TAB 2: VIDEO ANALYSIS ===
with tab_vid:
    uploaded_vid = st.file_uploader(
        "Upload a road/walkway video for frame-by-frame hazard detection",
        type=["mp4", "avi", "mov", "mkv"],
    )

    if uploaded_vid is not None:
        if model is None:
            st.warning("Load `best.pt` in the sidebar first to process videos.")
        else:
            if st.button("▶ Run Video Detection", type="primary"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_in:
                    tmp_in.write(uploaded_vid.read())
                    in_path = tmp_in.name

                out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
                cap = cv2.VideoCapture(in_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

                progress = st.progress(0, text="Analyzing video frames...")
                frame_preview = st.empty()
                total_counts = Counter()
                frame_idx = 0
                sample_rgb = None

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_idx += 1
                    res = model.predict(
                        source=frame,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        verbose=False,
                    )[0]
                    annotated = res.plot()
                    writer.write(annotated)

                    c, _ = summarize_detections(res, model.names)
                    total_counts.update(c)
                    if sample_rgb is None and c:
                        sample_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                    if frame_idx % 5 == 0 or frame_idx == total_frames:
                        progress.progress(
                            min(frame_idx / total_frames, 1.0),
                            text=f"Processed frame {frame_idx}/{total_frames}",
                        )
                        frame_preview.image(
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                            use_container_width=True,
                        )

                cap.release()
                writer.release()
                progress.empty()

                save_history_entry(
                    filename=uploaded_vid.name,
                    test_type="Video",
                    counts=total_counts,
                    latency_ms=None,
                    conf_thresh=conf_threshold,
                    annotated_rgb=sample_rgb,
                )

                render_alert_banner(total_counts, voice_alerts)
                with open(out_path, "rb") as f:
                    st.download_button(
                        "⬇ Download Annotated Video",
                        data=f.read(),
                        file_name="pathalert_detected.mp4",
                        mime="video/mp4",
                    )

# === TAB 3: LIVE WEBCAM / MOBILE CAMERA ===
with tab_cam:
    cam_mode = st.radio(
        "Camera Mode",
        ["📱 Browser / Phone Camera Snapshot", "💻 Local Laptop Webcam (OpenCV)"],
        horizontal=True,
    )

    if cam_mode == "📱 Browser / Phone Camera Snapshot":
        st.info("Works on both **phones and laptops** in the cloud—snap a photo to detect hazards immediately.")
        cam_photo = st.camera_input("Take a road or sidewalk photo")
        if cam_photo is not None:
            pil_cam = Image.open(cam_photo).convert("RGB")
            if model is None:
                st.warning("Load `best.pt` in the sidebar first.")
            else:
                t0 = time.perf_counter()
                res = model.predict(source=pil_cam, conf=conf_threshold, iou=iou_threshold, verbose=False)[0]
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                annotated_rgb = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
                counts, rows = summarize_detections(res, model.names)

                run_key = (cam_photo.name, cam_photo.size, round(conf_threshold, 2), round(iou_threshold, 2))
                if st.session_state.get("last_logged_cam_key") != run_key:
                    save_history_entry(
                        filename=f"camera_{datetime.now().strftime('%H%M%S')}.jpg",
                        test_type="Camera",
                        counts=counts,
                        latency_ms=elapsed_ms,
                        conf_thresh=conf_threshold,
                        annotated_rgb=annotated_rgb,
                    )
                    st.session_state["last_logged_cam_key"] = run_key

                render_alert_banner(counts, voice_alerts)
                st.image(annotated_rgb, caption=f"Inference Latency: {elapsed_ms:.1f} ms", use_container_width=True)
                if rows:
                    st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Click **Start Webcam** below when running locally on your laptop for real-time YOLOv11m video inference."
        )
        cam_index = st.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)
        run_cam = st.toggle("Start Webcam", value=False)
        cam_alert_box = st.empty()
        cam_frame_box = st.empty()
        cam_fps_box = st.empty()

        if run_cam:
            if model is None:
                st.error("Load `best.pt` in the sidebar before starting the webcam.")
            else:
                cap = cv2.VideoCapture(int(cam_index))
                if not cap.isOpened():
                    st.error(f"Unable to access camera index {cam_index}.")
                else:
                    last_voice_time = 0.0
                    while run_cam and cap.isOpened():
                        t0 = time.perf_counter()
                        ret, frame = cap.read()
                        if not ret:
                            st.warning("Camera feed ended.")
                            break

                        res = model.predict(
                            source=frame,
                            conf=conf_threshold,
                            iou=iou_threshold,
                            verbose=False,
                        )[0]
                        annotated = res.plot()
                        fps_val = 1.0 / max(time.perf_counter() - t0, 1e-6)
                        counts, _ = summarize_detections(res, model.names)

                        if counts:
                            summary_str = ", ".join(f"{v} {k}" for k, v in counts.items())
                            cam_alert_box.markdown(
                                f'<div class="alert-danger">⚠️ LIVE ALERT: {summary_str}</div>',
                                unsafe_allow_html=True,
                            )
                            if voice_alerts and (time.time() - last_voice_time > 4.0):
                                speak_alert(f"Caution. {', '.join(counts.keys())} detected")
                                last_voice_time = time.time()
                        else:
                            cam_alert_box.markdown(
                                '<div class="alert-safe">✅ Path Clear</div>',
                                unsafe_allow_html=True,
                            )

                        cam_frame_box.image(
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                            use_container_width=True,
                        )
                        cam_fps_box.caption(f"Live Inference Speed: {fps_val:.1f} FPS")

                    cap.release()
# === TAB 4: TESTING HISTORY ===
with tab_hist:
    history = load_history()

    if not history:
        st.info(
            "No tests recorded yet. Upload an image in **Image Detection** or a video in **Video Analysis** "
            "and it will automatically appear here."
        )
    else:
        total_runs = len(history)
        total_hazards_all = sum(item.get("total_hazards", 0) for item in history)
        latencies = [item["latency_ms"] for item in history if item.get("latency_ms") is not None]
        avg_latency = f"{sum(latencies) / len(latencies):.1f} ms" if latencies else "N/A"

        h1, h2, h3 = st.columns(3)
        with h1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{total_runs}</div>'
                '<div class="metric-label">Total Files Tested</div></div>',
                unsafe_allow_html=True,
            )
        with h2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{total_hazards_all}</div>'
                '<div class="metric-label">Cumulative Hazards Found</div></div>',
                unsafe_allow_html=True,
            )
        with h3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{avg_latency}</div>'
                '<div class="metric-label">Average Image Latency</div></div>',
                unsafe_allow_html=True,
            )

        st.write("")
        btn_col1, btn_col2 = st.columns([1, 5])
        with btn_col1:
            csv_buf = io.StringIO()
            writer = csv.DictWriter(
                csv_buf,
                fieldnames=[
                    "timestamp",
                    "filename",
                    "type",
                    "total_hazards",
                    "hazards_summary",
                    "latency_ms",
                    "confidence_threshold",
                ],
            )
            writer.writeheader()
            for item in history:
                writer.writerow({k: item.get(k, "") for k in writer.fieldnames})

            st.download_button(
                "⬇ Export CSV",
                data=csv_buf.getvalue(),
                file_name="pathalert_testing_history.csv",
                mime="text/csv",
            )
        with btn_col2:
            if st.button("🗑️ Clear History"):
                clear_history()
                st.session_state.pop("last_logged_img_key", None)
                st.rerun()

        st.subheader("Test Log")
        table_rows = [
            {
                "Timestamp": item["timestamp"],
                "File Name": item["filename"],
                "Type": item["type"],
                "Total Hazards": item["total_hazards"],
                "Hazards Detected": item["hazards_summary"],
                "Latency (ms)": item["latency_ms"] if item["latency_ms"] is not None else "-",
                "Conf Threshold": item["confidence_threshold"],
            }
            for item in history
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        st.subheader("Annotated Output Gallery")
        img_entries = [
            item for item in history if item.get("annotated_image") and Path(item["annotated_image"]).exists()
        ]
        if img_entries:
            cols = st.columns(3)
            for idx, item in enumerate(img_entries):
                with cols[idx % 3]:
                    st.image(
                        item["annotated_image"],
                        caption=f"{item['filename']} • {item['hazards_summary']} ({item['timestamp']})",
                        use_container_width=True,
                    )
        else:
            st.caption("No saved annotated snapshots available.")
