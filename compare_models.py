"""Compare YOLO26 OBB model sizes on the kit with identical VisDrone DET settings.

From the repository root:
  python3 compare_models.py                         # demo image, n/s/m, ROI
  python3 compare_models.py --image NAME.jpg       # one DET-val image
  python3 compare_models.py --models s m --limit 20 --mode compare
  python3 compare_models.py --limit 0              # entire validation set, ROI

Single images include visualizations. Benchmarks skip media writes. The CSV
stores ratios from 0 to 1. FPS includes application overhead and evaluation.
"""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
VAL = ROOT / "datasets" / "VisDrone2019-DET-val"
MODES = ("baseline", "grid", "roi")
FIELDS = ("model", "conf", "task", "mode", "frames", "gt", "tp", "fp", "fn",
          "precision", "recall", "f1", "roi_gt", "roi_tp", "roi_recall",
          "obb_alerts_per_frame", "engine_ms", "ms_per_frame", "app_fps")


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", choices=list("nsmlx"), default=["n", "s", "m"])
    p.add_argument("--mode", choices=(*MODES, "compare"), default="roi")
    p.add_argument("--task", choices=("intrusion", "density", "all"), default="intrusion")
    p.add_argument("--conf", type=float, default=0.05)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="DET-val image filename")
    source.add_argument("--limit", type=int, help="Benchmark first N sorted images, 0 for all")
    suite = Path(os.getenv("DX_ALL_SUITE", Path.home() / "Workspace/dx-all-suite"))
    p.add_argument("--model-dir", type=Path, default=suite / "workspace/res/models")
    p.add_argument("-o", "--out", type=Path, help="New output directory (default: timestamped)")
    a = p.parse_args()
    if not 0 < a.conf <= 1 or (a.limit is not None and a.limit < 0):
        p.error("Use 0 < conf <= 1 and limit >= 0")
    if len(set(a.models)) != len(a.models):
        p.error("Specify each size once")
    images = VAL / "images"
    if a.limit is None:
        if a.image is None:
            demo = ROOT / "datasets/demo.txt"
            if not demo.is_file():
                p.error("Run python3 data.py det or specify --image")
            a.image = Path(demo.read_text().strip())
        images = images / a.image.name
        files = [images]
    else:
        files = sorted(f for f in images.glob("*") if f.suffix.lower() in
                       {".jpg", ".jpeg", ".png", ".bmp", ".webp"})[:a.limit or None]
    if not files:
        p.error("No validation images. Run python3 data.py det")
    for f in files:
        if not f.is_file() or not (VAL / "annotations" / (f.stem + ".txt")).is_file():
            p.error(f"Missing image or annotation for {f.name}")
    a.source = images
    a.count = len(files)
    a.out = (a.out or ROOT / "outputs" / datetime.now().strftime("models_%Y%m%d_%H%M%S_%f")).resolve()
    if a.out.exists():
        p.error(f"Output already exists: {a.out}. Use a new directory")
    return a


def run_model(a, size):
    name = f"yolo26{size}-obb"
    model = (a.model_dir / (name + ".dxnn")).resolve()
    if not model.is_file():
        raise FileNotFoundError(str(model))
    output = a.out / size
    cmd = ["bash", "kit.sh", "run", "-i", str(a.source), "--det-gt", str(VAL / "annotations"),
           "--mode", a.mode, "--task", a.task, "--conf", str(a.conf), "-o", str(output)]
    if a.limit is not None:
        cmd += ["--limit", str(a.limit), "--no-media"]
    log = a.out / (size + ".log")
    print(f"Running {name} on {a.count} image(s) | log: {log}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, MODEL=str(model), PYTHONUNBUFFERED="1"),
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = log.read_text(errors="replace").strip().splitlines()[-5:]
        raise RuntimeError(f"exit {result.returncode} | {log}\n" + "\n".join(tail))
    rows = []
    for mode in MODES if a.mode == "compare" else (a.mode,):
        s = json.loads((output / mode / "summary.json").read_text())
        if s["mode"] != mode or s["frames"] != a.count:
            raise ValueError(f"Incomplete or unexpected result for {name}/{mode}")
        rows.append(dict(s, model=name, conf=a.conf, task=a.task))
    return rows


def main():
    a = options()
    a.out.mkdir(parents=True)
    table = a.out / "summary.csv"
    failed = []
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for size in a.models:
            try:
                rows = run_model(a, size)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                print(f"FAILED {size}: {exc}", flush=True)
                failed.append(size)
                continue
            writer.writerows(rows)
            stream.flush()
            for r in rows:
                roi = "N/A" if r["roi_recall"] is None else f"{r['roi_recall']:.2%}"
                print(f"{size} {r['mode']} | TP {r['tp']} FP {r['fp']} FN {r['fn']} | "
                      f"F1 {r['f1']:.2%} | ROI recall {roi} | {r['app_fps']:.2f} FPS", flush=True)
    print(f"CSV: {table}")
    if failed:
        raise SystemExit("Failed models: " + ", ".join(failed))


if __name__ == "__main__":
    main()
