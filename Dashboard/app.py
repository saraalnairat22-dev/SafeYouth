"""SafeYouth AI: PPE detection and a smart safety gate (YOLOv8 + Streamlit)."""
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="SafeYouth AI", page_icon="🦺", layout="wide")

DRIVE = Path("/content/drive/MyDrive/SafeYouth-AI")
CANDIDATES = [
    os.environ.get("SAFEYOUTH_MODEL_PATH"),
    Path(__file__).parent / "best.pt",
    DRIVE / "Results_Final/improved/weights/best.pt",
    DRIVE / "Results/SafeYouth_YOLOv8n/weights/best.pt",
]
MODEL_PATH = next((Path(p) for p in CANDIDATES if p and Path(p).is_file()), None)

# status -> (icon, BGR colour)
STYLE = {
    "ALLOWED": ("✅", (0, 180, 0)),
    "DENIED": ("⛔", (0, 0, 230)),
    "RECHECK": ("🟡", (0, 190, 255)),
}


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


def require_model():
    if MODEL_PATH is None:
        st.error("Model file not found. Put `best.pt` next to `app.py`, "
                 "or set `SAFEYOUTH_MODEL_PATH` to its location.")
        st.stop()


def gate_decisions(boxes, classes, names):
    """Assign each helmet/vest detection to a person, then decide per person."""
    labels = [names[int(c)] for c in classes]
    people = [b for b, l in zip(boxes, labels) if l == "person"]
    found = [set() for _ in people]
    for (x1, y1, x2, y2), label in zip(boxes, labels):
        if label == "person":
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        inside = [i for i, p in enumerate(people)
                  if p[0] <= cx <= p[2] and p[1] <= cy <= p[3]]
        if inside:
            owner = min(inside, key=lambda i: (people[i][2] - people[i][0]) * (people[i][3] - people[i][1]))
            found[owner].add(label)
    out = []
    for person, items in zip(people, found):
        missing = [x for x in ("helmet", "vest") if "no-" + x in items]
        if missing:
            out.append((person, "DENIED", "no " + " + no ".join(missing)))
        elif {"helmet", "vest"} <= items:
            out.append((person, "ALLOWED", "helmet + vest"))
        else:
            out.append((person, "RECHECK", "not sure"))
    return out


def analyse_image(data, conf):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not read this image.")
        st.stop()
    model = load_model()
    with st.spinner("Analysing..."):
        res = model.predict(image, conf=conf, verbose=False)[0]
    decisions = gate_decisions(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), model.names)

    out = image.copy()
    t = max(2, out.shape[1] // 350)
    for n, ((x1, y1, x2, y2), status, _) in enumerate(decisions, 1):
        colour = STYLE[status][1]
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), colour, t)
        cv2.putText(out, f"#{n} {status}", (int(x1), max(int(y1) - 8, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX, t / 3, colour, t)

    left, right = st.columns([3, 2], gap="large")
    with left:
        gate_tab, raw_tab = st.tabs(["Gate decision", "All detections"])
        gate_tab.image(out, channels="BGR")
        raw_tab.image(res.plot(), channels="BGR")
    with right:
        statuses = Counter(s for _, s, _ in decisions)
        if not decisions:
            st.info("No person detected. Move closer to the camera and try again.")
        elif statuses["DENIED"]:
            st.error("## ⛔ Entry denied\nAt least one person is missing safety equipment.")
        elif statuses["RECHECK"]:
            st.warning("## 🟡 Manual check needed\nThe model is not sure about at least one person.")
        else:
            st.success("## ✅ Entry allowed\nEveryone detected is wearing a helmet and a vest.")
        for col, status in zip(st.columns(3), STYLE):
            col.metric(f"{STYLE[status][0]} {status.title()}", statuses[status])
        for n, (_, status, why) in enumerate(decisions, 1):
            st.markdown(f"{STYLE[status][0]} **Person {n}**: {why}")


def analyse_video(upload, conf):
    if not shutil.which("ffmpeg"):
        st.error("FFmpeg is not installed.")
        st.stop()
    # A fresh model per video, so ByteTrack state does not leak between videos
    model = YOLO(str(MODEL_PATH))
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "input" + Path(upload.name).suffix)
        raw, final = os.path.join(tmp, "raw.mp4"), os.path.join(tmp, "out.mp4")
        Path(src).write_bytes(upload.getvalue())
        cap = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps > 0 else 24.0
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        people, counts, frames = set(), Counter(), 0
        bar = st.progress(0.0)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, verbose=False)[0]
            writer.write(res.plot())
            names = [model.names[int(c)] for c in res.boxes.cls.tolist()]
            counts.update(names)
            if res.boxes.id is not None:
                people.update(i for i, n in zip(res.boxes.id.int().tolist(), names) if n == "person")
            frames += 1
            if total > 0:
                bar.progress(min(frames / total, 1.0), text=f"Frame {frames} of {total}")
        cap.release()
        writer.release()
        bar.empty()
        if not frames:
            st.error("Could not read any frames from this video.")
            st.stop()
        conv = subprocess.run(
            ["ffmpeg", "-y", "-i", raw, "-c:v", "libx264", "-preset", "fast", "-crf", "23",
             "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-an",
             "-movflags", "+faststart", final], capture_output=True, text=True)
        if conv.returncode != 0:
            st.error("Video conversion failed.")
            st.code(conv.stderr[-2000:])
            st.stop()
        video = Path(final).read_bytes()

    st.success("Analysis completed")
    st.video(video)
    st.download_button("⬇️ Download analysed video", video, "SafeYouth_Tracking.mp4", "video/mp4")
    a, b = st.columns(2)
    a.metric("Frames", frames)
    b.metric("Unique person IDs", len(people))
    st.subheader("Detections across all frames")
    for col, name in zip(st.columns(len(model.names)), model.names.values()):
        col.metric(name, counts[name])
    st.caption("Counts are detections summed over frames, not unique workers or confirmed violations.")


with st.sidebar:
    st.title("🦺 SafeYouth AI")
    page = st.radio("Menu", ["🏠 Home", "🚪 Safety Gate", "🎥 Video Tracking", "ℹ️ About"],
                    label_visibility="collapsed")
    st.divider()
    conf = st.slider("Detection confidence", 0.10, 0.90, 0.25, 0.05)

if page == "🏠 Home":
    st.title("🦺 SafeYouth AI")
    st.subheader("A smart safety gate for construction sites")
    st.write("Before an engineer enters the site, SafeYouth AI checks for a helmet and a safety vest.")
    a, b, c = st.columns(3)
    a.success("### ✅ Allowed\nHelmet and vest detected")
    b.error("### ⛔ Denied\nHelmet or vest is missing")
    c.warning("### 🟡 Recheck\nNot sure, a person decides")
    st.divider()
    st.subheader("Model performance on the unseen test set")
    a, b, c = st.columns(3)
    a.metric("Precision", "78.4%")
    b.metric("Recall", "71.4%")
    c.metric("mAP@0.5", "75.9%")
    st.caption("YOLOv8s, 90 test images, 5 classes.")
    st.divider()
    st.image(str(Path(__file__).parent / "banner.png"), width="stretch")

elif page == "🚪 Safety Gate":
    st.title("🚪 Safety Gate")
    require_model()
    source = st.radio("Image source", ["Upload a photo", "Use the camera"], horizontal=True)
    if source == "Upload a photo":
        photo = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])
    else:
        photo = st.camera_input("Stand in front of the camera")
    if photo is not None:
        analyse_image(photo.getvalue(), conf)

elif page == "🎥 Video Tracking":
    st.title("🎥 Video Detection & Tracking")
    require_model()
    upload = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
    if upload is not None:
        st.video(upload)
        if st.button("Start analysis", type="primary"):
            analyse_video(upload, conf)

else:
    st.title("ℹ️ About")
    st.markdown("""
SafeYouth AI is a Computer Vision course project (0135326) at Al-Zaytoonah University of Jordan,
by **Sara Alnairat**, supervised by **Dr. Akram Fatayer**.

- **Detector:** fine-tuned YOLOv8s
- **Classes:** helmet, no-helmet, vest, no-vest, person
- **Tracking:** ByteTrack
- **Dataset:** [Construction Safety v1, Roboflow Universe](https://universe.roboflow.com/my-ppe-detection/construction-safety-gsnvb-zkjfo/dataset/1) (CC BY 4.0)

This is an assistive tool. Its decisions should be reviewed by a human safety officer.
""")
