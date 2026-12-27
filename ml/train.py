"""Fine-tune RF-DETR Nano (Apache 2.0) and log the settings of each run."""
import argparse, json, time
from pathlib import Path
from rfdetr import RFDETRNano

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--accum", type=int, default=4)
p.add_argument("--lr", type=float, default=1e-4)
a = p.parse_args()

out = Path("experiments") / a.name
out.mkdir(parents=True, exist_ok=False)  # never overwrite an experiment
(out / "settings.json").write_text(json.dumps(vars(a), indent=2))
start = time.time()
RFDETRNano().train(dataset_dir="data/dataset", epochs=a.epochs, batch_size=a.batch,
                   grad_accum_steps=a.accum, lr=a.lr, output_dir=str(out))
print(f"Done in {(time.time() - start) / 60:.1f} min. Results are in {out}")
