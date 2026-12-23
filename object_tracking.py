import cv2
from ultralytics import YOLO

# 1. Load pre-trained YOLOv8 model (automatically downloads yolov8n.pt on first run)
model = YOLO("yolov8n.pt")

# 2. Set up video input: use 0 for webcam, or replace with a video path like "video.mp4"
VIDEO_SOURCE = 0
cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    print("Error: Could not open video source. Check your webcam or video file path.")
    exit()

print("Starting Real-Time Object Detection & Tracking... Press 'Q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video stream or failed to grab frame.")
        break

    # 3. Run object detection + tracking (persist=True keeps tracking IDs across frames)
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

    # 4. Draw bounding boxes, labels, and tracking IDs on the frame
    annotated_frame = results[0].plot()

    # Add header overlay
    cv2.putText(
        annotated_frame,
        "AI Tech Gen - Task 4: Object Detection & Tracking (Press Q to Exit)",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )

    # 5. Display output in real time
    cv2.imshow("Object Detection & Tracking", annotated_frame)

    # Press 'q' or 'Q' to exit
    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
        break

cap.release()
cv2.destroyAllWindows()
