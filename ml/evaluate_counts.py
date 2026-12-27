"""Compare model counts with manual_counts.csv (video,manual_count,condition)."""
import argparse, csv
from ml.count import count_video
from ml.detector import load

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True)
p.add_argument("--line", type=float, default=0.5)
p.add_argument("--axis", choices=["x", "y"], default="x")
a = p.parse_args()
model, rows = load(a.weights), []
for r in csv.DictReader(open("data/manual_counts.csv")):
    manual = int(r["manual_count"])
    got = count_video(model, f"data/videos/test/{r['video']}", a.line, a.axis)["total"]
    error = got - manual
    rows.append({**r, "model_count": got, "error": error,
                 "abs_pct_error": round(100 * abs(error) / manual, 1) if manual else ""})
    print(rows[-1])
if not rows:
    raise SystemExit("manual_counts.csv has no rows")
with open("experiments/count_report.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(rows)
print("Mean absolute error:", sum(abs(r["error"]) for r in rows) / len(rows))
