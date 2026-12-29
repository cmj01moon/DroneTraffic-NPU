"""Final demo: YOLO26m 2x2 tiles + YOLO26n-OBB, cross-model NMS, 3x3 density.

Live mode runs both models on the NPU. --replay redraws saved boxes on the CPU
and never reports a speed. Run through: bash kit.sh final [--replay]
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from data import annotations, evaluate
from vision import Detection, aabb, decode, letterbox, load_engine, merge, rect

# Same settings as bench_mot_grid.py and bench_mot_fusion.py (full).
TILES = SimpleNamespace(mode="grid", conf=.15, merge_iou=.4, merge_ios=.85)
CONF_M, CONF_OBB, NMS = .25, .45, .4
W, H = 960, 540


def fuse(coco, obb):
    """Keep the higher score when boxes from different models overlap."""
    first = [Detection(d.poly, d.score, d.cls, 0) for d in coco if d.score >= CONF_M]
    second = [Detection(aabb(d.poly), d.score, d.cls, 1) for d in obb
              if d.score >= float(np.float32(CONF_OBB))]
    return merge(first+second, NMS)


def density(polys, w, h):
    """Vehicle centers and box-union coverage (%) in each cell of a 3x3 grid."""
    mask = np.zeros((H, W), np.uint8)
    counts = np.zeros(9, int)
    boxes = []
    for poly in polys:
        x, y = np.rint(poly.min(0)*[W/w, H/h]).astype(int)
        X, Y = np.rint(poly.max(0)*[W/w, H/h]).astype(int)
        x, X = np.clip([x, X], 0, W).tolist()
        y, Y = np.clip([y, Y], 0, H).tolist()
        if X <= x or Y <= y:
            continue
        cx, cy = min((x+X)//2, W-1), min((y+Y)//2, H-1)
        counts[cy//180*3 + cx//320] += 1
        mask[y:Y, x:X] = 1
        boxes.append((x, y, X, Y))
    cover = [100*mask[y:y+180, x:x+320].mean() for y in (0, 180, 360) for x in (0, 320, 640)]
    return counts, np.array(cover), boxes


def draw(image, pred, truth, title):
    counts, cover, boxes = pred
    out = cv2.resize(image, (W, H))
    for x, y, X, Y in boxes:
        cv2.rectangle(out, (x, y), (X, Y), (80, 235, 80), 1)
    for x in (320, 640):
        cv2.line(out, (x, 0), (x, H-1), (0, 210, 255), 1)
    for y in (180, 360):
        cv2.line(out, (0, y), (W-1, y), (0, 210, 255), 1)

    def label(text, x, y, size, width):
        cv2.rectangle(out, (x, y-15), (x+width, y+6), (20, 24, 30), -1)
        cv2.putText(out, text, (x+4, y), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 1, cv2.LINE_AA)

    label(title, 0, 15, .5, W)
    for j in range(9):
        label(f"P {counts[j]} {cover[j]:.1f}% | GT {truth[0][j]} {truth[1][j]:.1f}%",
              j % 3*320+4, j//3*180+40, .42, 215)
    return out


def summarize(rows):
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    return dict(frames=len(rows), tp=tp, fp=fp, fn=fn,
                precision=round(tp/max(1, tp+fp), 4), recall=round(tp/max(1, tp+fn), 4),
                f1=round(2*tp/max(1, 2*tp+fp+fn), 4),
                count_mae=round(float(np.mean([abs(r["pred"]-r["truth"]) for r in rows])), 4),
                cell_count_mae=round(float(np.mean([r["cell_error"] for r in rows])), 4),
                cell_coverage_mae_pp=round(float(np.mean([r["coverage_error"] for r in rows])), 4))


def score(frame, polys, dets, gt, w, h):
    """One result row plus the densities needed for drawing."""
    pred, truth = density(polys, w, h), density(gt[0], w, h)
    match = evaluate(dets, gt, rect(w*.25, h*.3, w*.5, h*.4))
    row = dict(frame=frame, pred=int(pred[0].sum()), truth=int(truth[0].sum()),
               cell_error=float(np.abs(pred[0]-truth[0]).mean()),
               coverage_error=float(np.abs(pred[1]-truth[1]).mean()),
               **{k: match[k] for k in ("tp", "fp", "fn")})
    return row, pred, truth


def live_detector(model_m, model_obb):
    from dx_engine import InferenceEngine
    from bench_coco26_merge import detect

    tiled = InferenceEngine(str(model_m))
    info = tiled.get_input_tensors_info()
    if list(info[0]["shape"]) != [1, 640, 640, 3]:
        raise SystemExit(f"YOLO26m needs a 640x640 input, found {info[0]['shape']}: {model_m}")
    whole = load_engine(model_obb)
    tiled.run([np.full((640, 640, 3), 114, np.uint8)])
    whole.run([np.full((1024, 1024, 3), 114, np.uint8)])

    def run(image):
        h, w = image.shape[:2]
        coco, engine_ms, _ = detect(tiled, image, None, TILES)
        data, transform = letterbox(image)
        start = perf_counter()
        raw = whole.run([data])
        engine_ms += (perf_counter()-start)*1000
        return fuse(coco, decode(raw, transform, (0, 0, w, h), 1, .05)), engine_ms
    return run


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-i", "--input", type=Path, default=Path("sample/0305"),
                   help="folder with images/, annotations.txt and boxes.jsonl")
    p.add_argument("-o", "--out", type=Path, default=Path("outputs/final"))
    p.add_argument("--model-m", type=Path, help="yolo26m.dxnn")
    p.add_argument("--model-obb", type=Path, help="yolo26n-obb.dxnn")
    p.add_argument("--limit", type=int, default=0, help="0 = every frame")
    p.add_argument("--replay", action="store_true", help="use saved boxes, no NPU")
    a = p.parse_args(argv)

    files = sorted((a.input/"images").glob("*.jpg"))
    files = files[:a.limit] if a.limit > 0 else files
    if not files:
        raise SystemExit(f"No images in {a.input/'images'}")
    gt = annotations(a.input/"annotations.txt", mot=True)
    saved = {}
    for line in (a.input/"boxes.jsonl").read_text().splitlines():
        r = json.loads(line)
        saved[r["frame"]] = [Detection(rect(x, y, X-x, Y-y), s, 0)
                             for x, y, X, Y, s, _ in r["xyxy_score_source"]]
    detector = None
    if not a.replay:
        for name, path in (("yolo26m.dxnn", a.model_m), ("yolo26n-obb.dxnn", a.model_obb)):
            if path is None or not path.is_file():
                raise SystemExit(f"Missing {name} ({path}). Set MODEL_M or MODEL, "
                                 "or run without the NPU: bash kit.sh final --replay")
        detector = live_detector(a.model_m, a.model_obb)
    mode = "saved boxes, not live" if a.replay else "live NPU"
    print(f"Mode: {mode} | {len(files)} frames from {a.input}", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(a.out/"result.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 12, (W, H))
    if not video.isOpened():
        raise SystemExit("OpenCV could not create result.avi")
    rows, reference, seconds, engine = [], [], 0., 0.
    try:
        for n, path in enumerate(files, 1):
            frame = int(path.stem)
            start = perf_counter()
            image = cv2.imread(str(path))
            if image is None:
                raise SystemExit(f"Cannot read {path}")
            h, w = image.shape[:2]
            if a.replay:
                dets = saved[frame]
            else:
                dets, ms = detector(image)
                seconds += perf_counter()-start
                engine += ms
            truth = gt.get(frame, ([], []))
            row, pred, target = score(frame, [d.poly for d in dets], dets, truth, w, h)
            rows.append(row)
            old = saved[frame]
            reference.append(score(frame, [d.poly for d in old], old, truth, w, h)[0])
            view = draw(image, pred, target, f"{a.input.name} frame {n}/{len(files)}  {mode}  green = prediction")
            video.write(view)
            if n == 1 and not cv2.imwrite(str(a.out/"preview.jpg"), view):
                raise SystemExit("Could not write preview.jpg")
            if n % 10 == 0:
                print(f"{n}/{len(files)}", flush=True)
    finally:
        video.release()
    with (a.out/"frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = dict(mode=mode, **summarize(rows))
    if not a.replay:
        # Reading, preprocessing, both models and fusion. Drawing and scoring excluded.
        result.update(ms_per_frame=round(1000*seconds/len(rows), 1),
                      engine_ms=round(engine/len(rows), 1), fps=round(len(rows)/seconds, 2),
                      saved_result=summarize(reference))
    (a.out/"summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"Saved: {a.out/'result.avi'}, {a.out/'preview.jpg'}, {a.out/'summary.json'}")
    return result


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
