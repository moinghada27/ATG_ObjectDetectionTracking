import tempfile
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Object Detection & Tracking", layout="wide")
st.title("Real-Time Object Detection and Tracking (YOLOv8)")


@st.cache_resource
def load_model():
  return YOLO("yolov8n.pt")


model = load_model()

mode = st.sidebar.radio("Select Input Source", ["Upload Video", "Upload Image"])
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.35, 0.05)

if mode == "Upload Image":
  uploaded_img = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
  if uploaded_img is not None:
    image = Image.open(uploaded_img)
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    results = model.predict(frame, conf=conf_threshold)
    annotated_frame = results[0].plot()
    annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

    st.image(
        annotated_rgb, caption="Detected Objects", use_container_width=True
    )

elif mode == "Upload Video":
  uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
  if uploaded_video is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded_video.read())

    cap = cv2.VideoCapture(tfile.name)
    st_frame = st.empty()
    stop_button = st.button("Stop Processing")

    while cap.isOpened() and not stop_button:
      ret, frame = cap.read()
      if not ret:
        break

      # Run YOLOv8 tracking with ByteTrack
      results = model.track(frame, persist=True, conf=conf_threshold)
      annotated_frame = results[0].plot()
      annotated_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

      st_frame.image(annotated_rgb, channels="RGB", use_container_width=True)

    cap.release()
    st.success("Video processing complete.")
