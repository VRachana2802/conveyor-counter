"""Save ~N frames per second from every video, keeping each split separate."""
import argparse
from pathlib import Path
import cv2

p = argparse.ArgumentParser()
p.add_argument("--per-second", type=float, default=2)
args = p.parse_args()

for split in ("train", "valid", "test"):
    out = Path("data/frames") / split
    out.mkdir(parents=True, exist_ok=True)
    for video in sorted(Path("data/videos", split).glob("*.*")):
        cap = cv2.VideoCapture(str(video))
        step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / args.per_second))
        i = saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                cv2.imwrite(str(out / f"{video.stem}_{i:06d}.jpg"), frame)
                saved += 1
            i += 1
        cap.release()
        print(split, video.name, saved)
