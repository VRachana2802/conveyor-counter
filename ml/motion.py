"""Count any moving object crossing the line. No trained model; needs a fixed camera."""
import cv2
import numpy as np
import supervision as sv
from ml.counter import LineCounter

def count_moving(path, line=0.5, axis="x", min_area=0.005):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open the video")
    size = cap.get(cv2.CAP_PROP_FRAME_WIDTH if axis == "x" else cv2.CAP_PROP_FRAME_HEIGHT)
    background = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=40)
    tracker = sv.ByteTrack(frame_rate=round(cap.get(cv2.CAP_PROP_FPS) or 30))
    counter, kernel = LineCounter(size * line, axis), np.ones((5, 5), np.uint8)
    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        mask = background.apply(frame)
        mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]  # drop shadows
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)       # drop specks
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        if frames < 5:
            continue
        shapes = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        boxes = [(x, y, x + w, y + h) for x, y, w, h in map(cv2.boundingRect, shapes)
                 if w * h >= min_area * mask.size]
        det = sv.Detections.empty() if not boxes else sv.Detections(
            xyxy=np.array(boxes, float), confidence=np.ones(len(boxes)),
            class_id=np.zeros(len(boxes), int))
        det = tracker.update_with_detections(det)
        if len(det):
            for box, track_id in zip(det.xyxy, det.tracker_id):
                counter.update(int(track_id), box.tolist(), "object")
    cap.release()
    if frames == 0:
        raise ValueError("The video has no readable frames")
    return {"total": counter.total, "by_class": counter.by_class}
