"""Run YOLO26m on the six traffic sequences in VisDrone2019-MOT-val."""
import csv
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from dx_engine import InferenceEngine

from bench_coco26_merge import detect
from data import annotations, evaluate
from vision import rect

ROOT = Path("datasets/VisDrone2019-MOT-val")
OUT = Path("outputs/mot_yolo26m_grid")
MODEL = Path.home() / "Workspace/dx-all-suite/workspace/res/models/yolo26m.dxnn"
CONFIG = SimpleNamespace(mode="grid", conf=.15, merge_iou=.4, merge_ios=.85)


def summarize(rows):
    totals = {key: sum(r[key] for r in rows) for key in ("tp", "fp", "fn", "gt")}
    tp, fp, fn = (totals[k] for k in ("tp", "fp", "fn"))
    return dict(**totals, frames=len(rows), precision=tp/max(1, tp+fp),
                recall=tp/max(1, tp+fn), f1=2*tp/max(1, 2*tp+fp+fn),
                fps=len(rows)/sum(r["seconds"] for r in rows),
                engine_ms=sum(r["engine_ms"] for r in rows)/len(rows))


def run(engine, seq):
    dest = OUT / seq.name
    dest.mkdir(parents=True, exist_ok=True)
    gt = annotations(ROOT / "annotations" / (seq.name + ".txt"), mot=True)
    files = sorted(seq.glob("*.jpg"))
    rows = []
    with (dest / "frames.csv").open("w", newline="") as table, (dest / "boxes.jsonl").open("w") as boxes:
        for i, path in enumerate(files, 1):
            start = perf_counter()
            image = cv2.imread(str(path))
            if image is None or int(path.stem) != i:
                raise ValueError(path)
            h, w = image.shape[:2]
            roi = rect(.25*w, .3*h, .5*w, .4*h)
            dets, ms, _ = detect(engine, image, roi, CONFIG)
            metrics = evaluate(dets, gt.get(i, ([], [])), roi)
            predictions = [[*d.poly.min(0).tolist(), *d.poly.max(0).tolist(), d.score, d.cls] for d in dets]
            print(json.dumps(dict(frame=i, xyxy_score_class=predictions)), file=boxes)
            row = dict(frame=i, engine_ms=ms, seconds=perf_counter()-start, **metrics)
            rows.append(row)
            if i == 1:
                writer = csv.DictWriter(table, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            if i in (1, len(files)//2, len(files)):
                for x, y, X, Y, *_ in predictions:
                    cv2.rectangle(image, (int(x), int(y)), (int(X), int(Y)), (0,255,90), max(2,w//800))
                cv2.imwrite(str(dest / path.name), image)
            if i % 100 == 0:
                print(seq.name, i, len(files))
    summary = summarize(rows)
    print(seq.name, summary)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    return rows


if __name__ == "__main__":
    seqs = sorted(s for s in (ROOT / "sequences").iterdir()
                  if s.is_dir() and s.name != "uav0000086_00000_v")
    assert len(seqs) == 6
    engine = InferenceEngine(str(MODEL))
    engine.run([np.full((640, 640, 3), 114, np.uint8)])
    all_rows = [row for seq in seqs for row in run(engine, seq)]
    result = dict(model=str(MODEL), **vars(CONFIG), **summarize(all_rows))
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)
