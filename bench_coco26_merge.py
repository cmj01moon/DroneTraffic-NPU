import argparse
import json
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from dx_engine import InferenceEngine

from vision import Detection, rect, crops, merge
from data import annotations, evaluate

COCO_VEHICLES = {2, 5, 7}
SIZE = 640


def preprocess(image):
    h, w = image.shape[:2]
    scale = SIZE / max(h, w)

    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))

    px = (SIZE - nw) // 2
    py = (SIZE - nh) // 2

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (nw, nh))

    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    canvas[py:py+nh, px:px+nw] = image

    return canvas, scale, px, py



def smart_merge(detections, iou_threshold, ios_threshold):
    kept = []

    for d in sorted(detections, key=lambda d: -d.score):
        x1, y1 = d.poly.min(axis=0)
        x2, y2 = d.poly.max(axis=0)
        area1 = (x2 - x1) * (y2 - y1)

        duplicate = False

        for other in kept:
            if d.tile == other.tile:
                continue

            X1, Y1 = other.poly.min(axis=0)
            X2, Y2 = other.poly.max(axis=0)
            area2 = (X2 - X1) * (Y2 - Y1)

            inter = (
                max(0, min(x2, X2) - max(x1, X1)) *
                max(0, min(y2, Y2) - max(y1, Y1))
            )

            if inter <= 0:
                continue

            iou = inter / max(1e-6, area1 + area2 - inter)
            ios = inter / max(1e-6, min(area1, area2))

            if iou >= iou_threshold or ios >= ios_threshold:
                duplicate = True
                break

        if not duplicate:
            kept.append(d)

    return kept


def detect(engine, image, roi, args):
    h, w = image.shape[:2]
    detections = []
    engine_ms = 0.0
    raw_samples = []

    tiles = crops(args.mode, w, h, roi, 0.2)

    for tile_id, (x, y, X, Y) in enumerate(tiles):
        tile = image[y:Y, x:X]
        data, scale, px, py = preprocess(tile)

        start = perf_counter()
        outputs = engine.run([data])
        engine_ms += (perf_counter() - start) * 1000

        candidates = [
            np.asarray(value)
            for value in outputs
            if np.asarray(value).size == 1800
        ]

        if len(candidates) != 1:
            raise ValueError(
                f"Unexpected output: "
                f"{[np.asarray(t).shape for t in outputs]}"
            )

        rows = candidates[0].reshape(300, 6)

        if not np.isfinite(rows).all():
            raise ValueError("Invalid output values")

        if rows[:, 4].min() < 0 or rows[:, 4].max() > 1.001:
            raise ValueError("Unexpected confidence range")

        raw_samples.append({
            "tile": tile_id,
            "shape": list(candidates[0].shape),
            "scale": scale,
            "padding": [px, py],
            "best_row": rows[np.argmax(rows[:, 4])].tolist()
        })

        for x1, y1, x2, y2, score, cls in rows:
            if int(cls) not in COCO_VEHICLES:
                continue

            if score < args.conf:
                continue

            x1 = x + (x1 - px) / scale
            y1 = y + (y1 - py) / scale
            x2 = x + (x2 - px) / scale
            y2 = y + (y2 - py) / scale

            x1 = np.clip(x1, x, X)
            x2 = np.clip(x2, x, X)
            y1 = np.clip(y1, y, Y)
            y2 = np.clip(y2, y, Y)

            if x2 <= x1 or y2 <= y1:
                continue

            polygon = rect(x1, y1, x2-x1, y2-y1)

            detections.append(
                Detection(polygon, float(score), int(cls), tile_id)
            )

    if len(tiles) > 1:
        detections = smart_merge(detections, args.merge_iou, args.merge_ios)

    return detections, engine_ms, raw_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=["baseline", "grid", "roi"],
        default="baseline"
    )
    parser.add_argument("-o", "--out", required=True)
    parser.add_argument("--merge-iou", type=float, default=0.4)
    parser.add_argument("--merge-ios", type=float, default=0.85)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    root = Path("datasets/VisDrone2019-DET-val")

    images = sorted((root / "images").glob("*.jpg"))
    images = images[args.start:]
    if args.limit:
        images = images[:args.limit]

    if not images:
        raise RuntimeError("No evaluation images found")

    engine = InferenceEngine(args.model)

    info = engine.get_input_tensors_info()
    print("Input:", info)
    print("Output:", engine.get_output_tensors_info())

    if list(info[0]["shape"]) != [1, 640, 640, 3]:
        raise ValueError("Expected NHWC 640x640 input")

    if np.dtype(info[0]["dtype"]) != np.dtype(np.uint8):
        raise ValueError("Expected uint8 input")

    engine.run([np.full((640, 640, 3), 114, np.uint8)])

    results = []
    start = perf_counter()

    for index, path in enumerate(images):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")

        h, w = image.shape[:2]
        roi = rect(w * .25, h * .3, w * .5, h * .4)

        detections, infer_ms, raw = detect(
            engine, image, roi, args
        )

        gt = annotations(
            root / "annotations" / f"{path.stem}.txt"
        ).get(0, ([], []))

        ev = evaluate(detections, gt, roi)

        results.append({
            "frame": path.name,
            "engine_ms": infer_ms,
            **ev
        })

        if index == 0:
            (out / "raw.json").write_text(
                json.dumps(raw, indent=2)
            )

        if (index + 1) % 10 == 0:
            print(f"{index + 1}/{len(images)} completed")

    elapsed = perf_counter() - start

    tp = sum(r["tp"] for r in results)
    fp = sum(r["fp"] for r in results)
    fn = sum(r["fn"] for r in results)

    summary = {
        "model": args.model,
        "mode": args.mode,
        "confidence": args.conf,
        "frames": len(results),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "bench_fps": len(results) / elapsed,
        "engine_ms": sum(r["engine_ms"] for r in results)
                     / len(results)
    }

    with (out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
