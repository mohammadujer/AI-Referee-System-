"""
app.py
------
Streamlit Web Interface for the AI Referee Decision System.

Run with:  streamlit run app.py

This provides a friendly browser-based UI where users can:
1. Upload a football video
2. Configure field boundaries
3. Run AI analysis
4. Watch the annotated output video
5. See a summary of all decisions made
"""

import streamlit as st
import cv2
import os
import sys
import tempfile
import time
import numpy as np
from pathlib import Path

# ── Page config must be FIRST Streamlit call ───────────────────────────────
st.set_page_config(
    page_title="AI Referee System",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS for a clean dark football theme ─────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0a0e1a; }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1226 0%, #111827 100%);
        border-right: 1px solid #1f2d47;
    }
    
    /* Cards */
    .metric-card {
        background: #111827;
        border: 1px solid #1f2d47;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-value { font-size: 2.4rem; font-weight: 700; color: #4ade80; }
    .metric-label { font-size: 0.8rem; color: #6b7280; text-transform: uppercase;
                    letter-spacing: 0.05em; margin-top: 4px; }
    
    /* Event badges */
    .event-goal {
        background: #065f46; color: #4ade80;
        border: 1px solid #059669;
        border-radius: 8px; padding: 8px 14px;
        font-weight: 600; margin: 4px 0;
    }
    .event-out {
        background: #1e3a5f; color: #60a5fa;
        border: 1px solid #2563eb;
        border-radius: 8px; padding: 8px 14px;
        font-weight: 600; margin: 4px 0;
    }
    
    /* Header */
    .main-header {
        background: linear-gradient(135deg, #065f46 0%, #0a3d62 100%);
        border-radius: 16px; padding: 2rem; margin-bottom: 1.5rem;
        border: 1px solid #059669;
    }
    
    /* Progress */
    .stProgress > div > div > div { background-color: #4ade80 !important; }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #059669, #0284c7);
        color: white; border: none; border-radius: 10px;
        padding: 0.6rem 2rem; font-weight: 600; font-size: 1rem;
        transition: all 0.2s;
    }
    .stButton > button:hover { opacity: 0.9; transform: translateY(-1px); }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1 style="color:#ffffff; margin:0; font-size:2rem">⚽ AI Referee Decision System</h1>
    <p style="color:#a7f3d0; margin:0.5rem 0 0; font-size:1rem">
        YOLOv8 · ByteTrack · Rule-Based Decisions · Football Video Analysis
    </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar – Configuration
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    st.markdown("### 🤖 Model")
    model_path = st.text_input(
        "YOLOv8 Weights Path",
        value="models/best.pt",
        help="Path to your trained .pt file. Use 'yolov8n.pt' for pretrained COCO model."
    )
    conf_threshold = st.slider("Detection Confidence", 0.1, 0.9, 0.45, 0.05,
                                help="Lower = more detections but more false positives")
    iou_threshold = st.slider("NMS IOU Threshold", 0.1, 0.9, 0.45, 0.05)

    st.markdown("### 🏟️ Field Boundaries")
    st.info("Set these to match your video. Open a frame in any image viewer and note the pixel positions of goal lines.")

    frame_w = st.number_input("Frame Width (px)", 320, 3840, 1280, 64)
    frame_h = st.number_input("Frame Height (px)", 240, 2160, 720, 64)
    left_goal_x = st.slider("Left Goal Line (X)", 0, frame_w//2, 95)
    right_goal_x = st.slider("Right Goal Line (X)", frame_w//2, frame_w, 1185)
    goal_top_y = st.slider("Goal Top (Y)", 0, frame_h//2, 290)
    goal_bottom_y = st.slider("Goal Bottom (Y)", frame_h//2, frame_h, 430)

    st.markdown("### 🎯 Decision Rules")
    goal_frames = st.slider("Goal Confirmation Frames", 1, 15, 5,
                             help="Ball must cross line for this many consecutive frames")
    out_frames = st.slider("Out Confirmation Frames", 1, 10, 3)

    st.markdown("### 🎬 Output")
    max_frames = st.number_input("Max Frames (0 = all)", 0, 10000, 0,
                                  help="Limit processing for testing. 0 = process entire video.")
    draw_trails = st.checkbox("Draw Ball Trail", True)
    draw_field_lines = st.checkbox("Draw Field Lines", True)

    st.markdown("---")
    st.markdown("**💡 Quick Start Tips:**")
    st.markdown("""
    - Use `yolov8n.pt` to test without training
    - Calibrate goal lines using a screenshot
    - Start with a short 30-second clip
    """)


# ─────────────────────────────────────────────────────────────────────────────
#  Main Content
# ─────────────────────────────────────────────────────────────────────────────
tab_upload, tab_results, tab_guide = st.tabs([
    "📤 Upload & Analyze", "📊 Results", "📚 How It Works"
])

# ── Tab 1: Upload & Analyze ──────────────────────────────────────────────────
with tab_upload:
    col_upload, col_preview = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown("### 📤 Upload Football Video")
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=["mp4", "avi", "mov", "mkv"],
            help="Upload a football match video. Shorter clips (30-60s) process faster."
        )

        if uploaded_file:
            st.success(f"✅ Uploaded: **{uploaded_file.name}** "
                       f"({uploaded_file.size / 1024 / 1024:.1f} MB)")

            # Save to temp file so OpenCV can read it
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                tmp.write(uploaded_file.read())
                tmp_input_path = tmp.name

            # Show video info
            try:
                cap = cv2.VideoCapture(tmp_input_path)
                if cap.isOpened():
                    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    vfps = cap.get(cv2.CAP_PROP_FPS)
                    vframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    cap.release()

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Width", f"{vw}px")
                    m2.metric("Height", f"{vh}px")
                    m3.metric("FPS", f"{vfps:.0f}")
                    m4.metric("Frames", f"{vframes:,}")
            except:
                pass

            # Preview first frame
            with col_preview:
                st.markdown("### 🖼️ Video Preview")
                try:
                    cap = cv2.VideoCapture(tmp_input_path)
                    ret, preview_frame = cap.read()
                    cap.release()
                    if ret:
                        preview_rgb = cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB)
                        st.image(preview_rgb, caption="First frame", use_container_width=True)
                except:
                    st.info("Preview unavailable")

            # ── Analyze Button ────────────────────────────────────────────
            st.markdown("---")
            if st.button("🚀 Analyze Video", use_container_width=True):

                # Check model exists
                if not os.path.exists(model_path) and model_path not in ["yolov8n.pt", "yolov8s.pt"]:
                    st.error(f"❌ Model not found: `{model_path}`\n\n"
                             "Use `yolov8n.pt` for quick testing (downloads automatically), "
                             "or train your own model using the notebook.")
                    st.stop()

                # Create output path
                os.makedirs("outputs/videos", exist_ok=True)
                output_path = f"outputs/videos/analyzed_{uploaded_file.name}"

                # Override config with UI values
                import yaml
                cfg_override = {
                    "model": {
                        "weights": model_path,
                        "confidence_threshold": conf_threshold,
                        "iou_threshold": iou_threshold,
                        "class_ids": {"ball":0,"player":1,"referee":2,"goalkeeper":3}
                    },
                    "tracking": {
                        "tracker": "bytetrack",
                        "track_high_thresh": 0.5,
                        "track_low_thresh": 0.1,
                        "new_track_thresh": 0.6,
                        "track_buffer": 30,
                        "match_thresh": 0.8
                    },
                    "field": {
                        "width_px": frame_w,
                        "height_px": frame_h,
                        "left_goal_x": left_goal_x,
                        "right_goal_x": right_goal_x,
                        "goal_top_y": goal_top_y,
                        "goal_bottom_y": goal_bottom_y,
                        "field_margin": 30
                    },
                    "decisions": {
                        "goal_confirmation_frames": goal_frames,
                        "out_confirmation_frames": out_frames,
                        "min_ball_confidence": 0.40
                    },
                    "output": {
                        "draw_bboxes": True,
                        "draw_tracks": draw_trails,
                        "draw_field_lines": draw_field_lines,
                        "draw_decisions": True,
                        "track_trail_length": 25,
                        "save_decision_clips": False,
                        "clip_duration_secs": 3
                    },
                    "video": {"output_fps": 25, "output_codec": "mp4v"}
                }

                # Write temporary config
                tmp_cfg_path = "config/_streamlit_run.yaml"
                os.makedirs("config", exist_ok=True)
                with open(tmp_cfg_path, "w") as f:
                    yaml.dump(cfg_override, f)

                # ── Run Pipeline ──────────────────────────────────────────
                progress_bar = st.progress(0)
                status_text = st.empty()
                fps_text = st.empty()

                def progress_callback(done, total, fps):
                    pct = done / total if total > 0 else 0
                    progress_bar.progress(min(pct, 1.0))
                    status_text.markdown(f"⏳ Processing frame **{done}** / **{total}**")
                    fps_text.markdown(f"🚄 Speed: **{fps:.1f}** fps")

                try:
                    # Import here to avoid circular issues at module level
                    from src.pipeline import FootballPipeline

                    pipeline = FootballPipeline(tmp_cfg_path)

                    with st.spinner("🔍 Running AI analysis..."):
                        result = pipeline.process_video(
                            input_path=tmp_input_path,
                            output_path=output_path,
                            progress_callback=progress_callback,
                            max_frames=max_frames if max_frames > 0 else None
                        )

                    progress_bar.progress(1.0)
                    status_text.markdown("✅ **Analysis complete!**")
                    fps_text.empty()

                    # Store result in session state for Results tab
                    st.session_state["last_result"] = result
                    st.session_state["output_path"] = output_path

                    # Quick summary
                    summary = result["summary"]
                    st.success(
                        f"🎉 Done! Processed **{result['total_frames']} frames** in "
                        f"**{result['processing_time_secs']}s** "
                        f"({result['avg_fps']} fps) | "
                        f"Found **{summary['goals']} goals** and "
                        f"**{summary['out_events']} out events**"
                    )
                    st.info("📊 Go to the **Results** tab to see the annotated video and full analysis.")

                except ImportError as e:
                    st.error(f"❌ Import error: {e}\n\n"
                             "Make sure you've installed requirements: `pip install -r requirements.txt`")
                except Exception as e:
                    st.error(f"❌ Processing failed: {str(e)}")
                    raise

        else:
            # Empty state
            with col_preview:
                st.markdown("### 🖼️ Preview")
                st.markdown("""
                <div style="background:#111827; border:2px dashed #374151; border-radius:12px;
                            padding:3rem; text-align:center; color:#6b7280;">
                    <div style="font-size:3rem">⚽</div>
                    <p>Upload a video to preview</p>
                </div>
                """, unsafe_allow_html=True)

# ── Tab 2: Results ───────────────────────────────────────────────────────────
with tab_results:
    if "last_result" not in st.session_state:
        st.info("📤 Upload and analyze a video first to see results here.")
    else:
        result = st.session_state["last_result"]
        output_path = st.session_state["output_path"]
        summary = result["summary"]

        st.markdown("### 📊 Analysis Results")

        # Summary metrics
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{result['total_frames']:,}</div>
                <div class="metric-label">Frames Processed</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{summary['goals']}</div>
                <div class="metric-label">Goals Detected</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{summary['out_events']}</div>
                <div class="metric-label">Out Events</div>
            </div>""", unsafe_allow_html=True)
        with m4:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{result['avg_fps']}</div>
                <div class="metric-label">Avg FPS</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")

        col_video, col_events = st.columns([2, 1], gap="large")

        with col_video:
            st.markdown("### 🎬 Annotated Video")
            if os.path.exists(output_path):
                with open(output_path, "rb") as vf:
                    video_bytes = vf.read()
                st.video(video_bytes)

                # Download button
                st.download_button(
                    "⬇️ Download Annotated Video",
                    data=video_bytes,
                    file_name=Path(output_path).name,
                    mime="video/mp4",
                    use_container_width=True
                )
            else:
                st.warning("Output video file not found.")

        with col_events:
            st.markdown("### 🚨 Decision Log")
            events = summary.get("decision_log", [])
            if not events:
                st.success("✅ No events detected (or video was clean play!)")
            else:
                for event in events:
                    is_goal = "GOAL" in event["event"]
                    css_class = "event-goal" if is_goal else "event-out"
                    icon = "⚽" if is_goal else "🚩"
                    st.markdown(
                        f'<div class="{css_class}">'
                        f'{icon} <strong>{event["message"]}</strong><br>'
                        f'<small>Frame {event["frame"]} | '
                        f'Confidence: {event["confidence"]:.2f}</small>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

        # Processing stats
        st.markdown("---")
        st.markdown("### ⏱️ Processing Statistics")
        c1, c2, c3 = st.columns(3)
        c1.metric("Processing Time", f"{result['processing_time_secs']}s")
        c2.metric("Total Decisions", summary["total_decisions"])
        c3.metric("Avg Speed", f"{result['avg_fps']} fps")


# ── Tab 3: How It Works ──────────────────────────────────────────────────────
with tab_guide:
    st.markdown("""
    ## 📚 How the AI Referee Works

    ### 🔄 Processing Pipeline

    ```
    Video File → Extract Frame → YOLOv8 Detection → ByteTrack Tracking
                                                           ↓
    Output Video ← Draw Annotations ← Decision Engine ← Ball Position
    ```

    ---

    ### 🤖 YOLOv8 Detection
    YOLOv8 processes each frame and draws bounding boxes around:
    - 🟡 **Ball** (class 0) — critical for decision-making
    - 🟠 **Players** (class 1) — tracked with persistent IDs
    - 🟢 **Referees** (class 2)
    - 🔴 **Goalkeepers** (class 3)

    Each detection comes with a **confidence score** (0–1). We ignore anything below the threshold you set.

    ---

    ### 🔁 ByteTrack Tracking
    ByteTrack solves the **re-identification problem**: the same player in frame 100 should have the same ID as in frame 1. It works by:
    1. Matching high-confidence detections to existing tracks using IoU overlap
    2. Keeping "lost" tracks alive in a buffer zone for brief occlusions
    3. Creating new tracks when an unmatched detection appears

    This gives you stable `#ID` numbers you can follow through the video.

    ---

    ### ⚖️ Decision Engine (Rule-Based Logic)
    The decision engine watches the ball's position relative to defined field boundaries:

    | Condition | Decision |
    |-----------|---------|
    | Ball X < left_goal_x AND goal_top_y < ball Y < goal_bottom_y | ⚽ GOAL (Left) |
    | Ball X > right_goal_x AND in goal height range | ⚽ GOAL (Right) |
    | Ball X < field_margin (not near goal) | 🚩 OUT - Left |
    | Ball X > frame_width - field_margin | 🚩 OUT - Right |
    | Ball Y < field_margin | 🚩 OUT - Top |
    | Ball Y > frame_height - field_margin | 🚩 OUT - Bottom |

    **Confirmation system:** A decision is only made after the ball satisfies a condition for N consecutive frames. This prevents false positives from single noisy detections.

    ---

    ### 📦 Training Your Own Model
    See the `notebooks/train_yolov8.ipynb` notebook for a step-by-step training guide using:
    - **DFL Football Dataset** (Roboflow)
    - **SoccerNet** dataset
    - Your own annotated footage using **Roboflow** or **LabelImg**
    """)


# ─────────────────────────────────────────────────────────────────────────────
#  Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#4b5563; font-size:0.85rem'>"
    "AI Referee Decision System · Built with YOLOv8, ByteTrack & Streamlit"
    "</p>",
    unsafe_allow_html=True
)
