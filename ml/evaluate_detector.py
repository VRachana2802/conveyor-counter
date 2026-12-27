"""mAP (COCO) plus precision and recall at one threshold, on valid or test."""
import argparse, json
from pathlib import Path
import cv2
import supervision as sv
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ml.detector import load, detect

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--split", default="valid")
p.add_argument("--threshold", type=float, default=0.5)
a = p.parse_args()

root = Path("data/dataset") / a.split
gt = COCO(str(root / "_annotations.coco.json"))
gt.dataset.setdefault("info", {})
ids = {c["name"]: c["id"] for c in gt.dataset["categories"]}
model, preds = load(a.weights), []
for img in gt.dataset["images"]:
    det, names = detect(model, cv2.imread(str(root / img["file_name"])), 0.001)
    for (x1, y1, x2, y2), score, name in zip(det.xyxy.tolist(), det.confidence.tolist(), names):
        if name not in ids:
            raise SystemExit(f"Model class {name!r} is not in the labels {list(ids)}")
        preds.append({"image_id": img["id"], "category_id": ids[name],
                      "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
if not preds:
    raise SystemExit("The model made no predictions.")

ev = COCOeval(gt, gt.loadRes(preds), "bbox")
ev.evaluate(); ev.accumulate(); ev.summarize()

def xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]

tp = fp = total = 0
for img in gt.dataset["images"]:
    truth = [t for t in gt.imgToAnns[img["id"]] if not t.get("iscrowd")]
    total += len(truth)
    used = set()
    mine = [d for d in preds if d["image_id"] == img["id"] and d["score"] >= a.threshold]
    for d in sorted(mine, key=lambda d: -d["score"]):
        best, best_iou = None, 0.5
        for t in truth:
            if t["id"] in used or t["category_id"] != d["category_id"]:
                continue
            iou = sv.box_iou_batch(__import__("numpy").array([xyxy(t["bbox"])]),
                                   __import__("numpy").array([xyxy(d["bbox"])]))[0, 0]
            if iou >= best_iou:
                best, best_iou = t["id"], iou
        if best is None:
            fp += 1
        else:
            used.add(best); tp += 1

result = {"split": a.split, "threshold": a.threshold, "mAP50_95": ev.stats[0], "mAP50": ev.stats[1],
          "precision": tp / (tp + fp) if tp + fp else None,
          "recall": tp / total if total else None}
print(result)
Path(a.weights).with_name(f"metrics_{a.split}.json").write_text(json.dumps(result, indent=2))
