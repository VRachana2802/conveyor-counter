# Conveyor belt object counter
Counts bottles and boxes in video using RF-DETR Nano, ByteTrack and a counting line.

## Setup
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m pytest

## 1. Data
1. Fixed camera, whole belt width visible. Vary lighting, speed and spacing.
   Put different recordings in data/videos/train, valid and test.
2. `python -m ml.extract_frames`
3. In CVAT make one task per split, labels `bottle` and `box`. Label every visible object.
4. Export each as COCO 1.0 with images. Put the images in data/dataset/<split>/ and rename
   instances_default.json to _annotations.coco.json in the same folder.

## 2. Train (needs a GPU; free Colab or Kaggle works)
    python -m ml.train --name exp01 --epochs 20
    python -m ml.evaluate_detector --weights experiments/exp01/checkpoint_best_total.pth --split valid
Choose settings using valid only. Run test once, at the end. Copy the best file to models/best.pth.

## 3 and 4. Count and compare
Count test videos by hand first, then fill data/manual_counts.csv, e.g. `clip1.mp4,<your count>,dim light`.

    python -m ml.count data/videos/valid/<file> --weights models/best.pth
    python -m ml.evaluate_counts --weights models/best.pth
Use --axis y for vertical movement and --line to move the line (0 to 1). Tune these on valid videos.

## 5 and 6. Run the app
    docker compose up --build      # then open http://localhost:8080
If you change the line or axis, edit docker-compose.yml.

## Results
| Metric | Value |
|---|---|
| mAP50 / mAP50-95 | not measured yet |
| Precision / recall | not measured yet |
| Mean absolute count error | not measured yet |

Failure analysis (overlap, blur, lighting): not done yet.

## Limitations
- One straight line and a fixed camera. An object is counted once, in either direction.
- A tracker ID change can cause a missed or repeated count.
- Background tasks are lost if the server restarts; the run stays "processing".
- No login: local use only.

## Licences
RF-DETR Nano: Apache 2.0. Check each installed package before publishing. Film only what you have permission to film.
