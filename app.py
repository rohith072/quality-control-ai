import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import pandas as pd
from detector import detect_image, detect_video
from agent import analyze_with_agent

st.set_page_config(
    page_title="🏭 AI Quality Control System",
    page_icon="🔬",
    layout="wide"
)

st.markdown("""
<style>
.main { background-color: #0e1117; }
.title {
    font-size: 2.5rem;
    font-weight: 800;
    color: #00d4ff;
    text-align: center;
}
.metric-card {
    background: linear-gradient(135deg, #1e3a5f, #0e1117);
    border: 1px solid #00d4ff33;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────
st.markdown('<p class="title">🏭 Agentic AI Quality Control System</p>', unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#888'>Powered by YOLOv8 + Claude AI Agent</p>", unsafe_allow_html=True)
st.markdown("---")

# ── Sidebar Settings ──────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    ref_pixel_per_mm = st.slider("Reference: Pixels per mm", 1.0, 10.0, 2.0, 0.5)
    st.info(f"**Scale:** {ref_pixel_per_mm} px/mm")
    st.markdown("### 📖 How it works")
    st.markdown("""
    1. 📸 Upload image or video
    2. 🤖 YOLOv8 detects pieces
    3. 📏 Dimensions calculated
    4. 🧠 Claude AI generates report
    5. 📊 Full dashboard shown
    """)

# ── Tabs ──────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📸 Image Analysis", "🎥 Video Analysis", "📷 Live Camera"])

# ════════════════════════════════════════════════════
# TAB 1: IMAGE ANALYSIS
# ════════════════════════════════════════════════════
with tab1:
    st.subheader("📸 Upload Manufacturing Image")
    uploaded_img = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], key="img")

    if uploaded_img:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            tmp.write(uploaded_img.read())
            tmp_path = tmp.name

        col1, col2 = st.columns(2)
        with col1:
            st.image(tmp_path, caption="Original Image", use_column_width=True)

        with st.spinner("🔍 Detecting pieces..."):
            detections, annotated = detect_image(tmp_path, ref_pixel_per_mm)

        with col2:
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, caption=f"Detected: {len(detections)} pieces", use_column_width=True)

        # Metrics
        st.markdown("---")
        st.subheader("📊 Detection Metrics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Pieces", len(detections))
        if detections:
            avg_conf = sum(d['confidence'] for d in detections) / len(detections)
            avg_w = sum(d['width_mm'] for d in detections) / len(detections)
            avg_h = sum(d['height_mm'] for d in detections) / len(detections)
            m2.metric("Avg Confidence", f"{avg_conf:.1f}%")
            m3.metric("Avg Width", f"{avg_w:.1f}mm")
            m4.metric("Avg Height", f"{avg_h:.1f}mm")

            # Table
            st.subheader("📋 Piece Details")
            df = pd.DataFrame(detections)
            st.dataframe(df, use_container_width=True)

            # AI Report
            st.markdown("---")
            st.subheader("🤖 AI Agent Report")
            with st.spinner("🧠 Claude AI is analyzing..."):
                try:
                    report = analyze_with_agent(tmp_path, detections)
                    st.markdown(report)
                except Exception as e:
                    st.warning(f"AI report unavailable: {e}")
        else:
            st.warning("No pieces detected. Try adjusting the image or scale.")

        os.unlink(tmp_path)

# ════════════════════════════════════════════════════
# TAB 2: VIDEO ANALYSIS
# ════════════════════════════════════════════════════
with tab2:
    st.subheader("🎥 Upload Manufacturing Video")
    uploaded_vid = st.file_uploader("Upload video", type=["mp4", "avi", "mov"], key="vid")

    if uploaded_vid:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_vid.read())
            tmp_path = tmp.name

        st.video(tmp_path)

        with st.spinner("🎬 Analyzing video..."):
            video_metrics = detect_video(tmp_path, ref_pixel_per_mm)

        st.markdown("---")
        st.subheader("⚡ Production Speed Metrics")
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Duration", f"{video_metrics['duration_sec']}s")
        v2.metric("FPS", video_metrics['fps'])
        v3.metric("Pieces/Min", f"🔥 {video_metrics['pieces_per_minute']}")
        v4.metric("Avg Pieces/Frame", video_metrics['avg_pieces_per_frame'])

        os.unlink(tmp_path)

# ════════════════════════════════════════════════════
# TAB 3: LIVE CAMERA
# ════════════════════════════════════════════════════
with tab3:
    st.subheader("📷 Live Camera Detection")
    st.info("Click 'Start Camera' to begin real-time detection")

    run = st.checkbox("▶️ Start Camera")
    FRAME_WINDOW = st.image([])

    if run:
        cap = cv2.VideoCapture(0)
        piece_count = st.empty()
        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Cannot access camera")
                break
            from ultralytics import YOLO
            yolo = YOLO("yolov8n.pt")
            results = yolo(frame, verbose=False)[0]
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            FRAME_WINDOW.image(frame_rgb)
            piece_count.metric("Pieces Detected", len(results.boxes))
        cap.release()