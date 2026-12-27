import argparse
import cv2
import supervision as sv
from ml.counter import LineCounter
from ml.detector import load, detect

def count_video(model, path, line=0.5, axis="x", threshold=0.4, only=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open the video")
    size = cap.get(cv2.CAP_PROP_FRAME_WIDTH if axis == "x" else cv2.CAP_PROP_FRAME_HEIGHT)
    tracker = sv.ByteTrack(frame_rate=round(cap.get(cv2.CAP_PROP_FPS) or 30))
    counter, frames = LineCounter(size * line, axis), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        det, names = detect(model, frame, threshold)
        det.data["class_name"] = __import__("numpy").array(names)
        det = tracker.update_with_detections(det)
        for box, track_id, name in zip(det.xyxy, det.tracker_id, det.data.get("class_name", [])):
            if only is None or str(name) in only:
                counter.update(int(track_id), box.tolist(), str(name))
    cap.release()
    if frames == 0:
        raise ValueError("The video has no readable frames")
    return {"total": counter.total, "by_class": counter.by_class}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--weights", required=True)
    p.add_argument("--line", type=float, default=0.5)
    p.add_argument("--axis", choices=["x", "y"], default="x")
    a = p.parse_args()
    print(count_video(load(a.weights), a.video, a.line, a.axis))
