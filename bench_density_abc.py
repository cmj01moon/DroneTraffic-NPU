"""CPU-only comparison on cached YOLO26m predictions. Run from project root."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data import annotations, evaluate
from vision import Detection, rect

CACHE = Path("outputs/mot_yolo26m_grid")
DATA = Path("datasets/VisDrone2019-MOT-val")
OUT = Path("outputs/mot_density_abc")
HIGH = .25
MATCH = .30


def streaks(boxes, previous, ages):
    """Greedy one-to-one match by descending IoU, using only the previous frame."""
    runs = np.ones(len(boxes), dtype=int)
    if not len(boxes) or not len(previous):
        return runs
    left = np.maximum(boxes[:, None, :2], previous[:, :2])
    right = np.minimum(boxes[:, None, 2:4], previous[:, 2:4])
    inter = np.maximum(right-left, 0).prod(axis=2)
    area = (boxes[:, 2:4]-boxes[:, :2]).prod(axis=1)
    old = (previous[:, 2:4]-previous[:, :2]).prod(axis=1)
    iou = inter / np.maximum(area[:, None]+old-inter, 1e-9)
    ii, jj = np.where(iou >= MATCH)
    used = set()
    for k in np.argsort(-iou[ii, jj], kind="stable"):
        i, j = ii[k], jj[k]
        if runs[i] == 1 and j not in used:
            runs[i] = ages[j]+1
            used.add(j)
    return runs


def grid(centers, size):
    xy = np.asarray(centers).reshape(-1, 2)
    x, y = np.clip(xy*3/size, 0, 2).astype(int).T
    return np.bincount(y*3+x, minlength=9)


def metrics(rows):
    tp, fp, fn = [sum(r[k] for r in rows) for k in ("tp","fp","fn")]
    errors = np.array([r["error"] for r in rows])
    return dict(frames=len(rows), grid_mae=np.abs(errors).mean(),
                grid_rmse=np.sqrt(np.mean(errors**2)),
                count_mae=np.abs(errors.sum(axis=1)).mean(),
                bias=errors.sum(axis=1).mean(), tp=tp, fp=fp, fn=fn,
                precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn))


def run(seq, writer):
    with Image.open(next(seq.glob("*.jpg"))) as image:
        w,h = image.size
    roi = rect(w*.25,h*.3,w*.5,h*.4)
    gt = annotations(DATA/"annotations"/(seq.name+".txt"), mot=True)
    previous, ages = [], []
    rows = {key: [] for key in "ABC"}
    with (seq/"boxes.jsonl").open() as f:
        for frame, line in enumerate(f,1):
            item = json.loads(line)
            assert item["frame"] == frame
            boxes = np.array(item["xyxy_score_class"]).reshape(-1,6)
            ages = streaks(boxes, previous, ages)
            previous = boxes
            truth = gt.get(frame, ([],[]))
            target = grid([p.mean(0) for p in truth[0]], (w,h))
            high = boxes[:,4] >= HIGH
            for key, group in zip("ABC", (boxes, boxes[high], boxes[high | (ages >= 3)])):
                pred = grid((group[:,:2]+group[:,2:4])/2, (w,h))
                dets = [Detection(rect(x,y,X-x,Y-y),score,int(cls))
                        for x,y,X,Y,score,cls in group]
                ev = evaluate(dets, truth, roi)
                rows[key].append(dict(error=pred-target, **ev))
                writer.writerow([seq.name,frame,key,ev["tp"],ev["fp"],ev["fn"],*target,*pred])
    ref = json.loads((seq/"summary.json").read_text())
    stats = metrics(rows["A"])
    for k in ("frames","tp","fp","fn"):
        if stats[k] != ref[k]:
            raise ValueError((seq.name,k,stats[k],ref[k]))
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    total = {key: [] for key in "ABC"}
    table = []
    with (OUT/"frames.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence","frame","method","tp","fp","fn"]+
                        [f"{k}_{i}" for k in ("gt","pred") for i in range(9)])
        for seq in sorted(CACHE.glob("uav*")):
            for key, rows in run(seq,writer).items():
                total[key].extend(rows)
                table.append(dict(sequence=seq.name,method=key,**metrics(rows)))
            print(seq.name,flush=True)
    assert len(table)==18 and len(total["A"])==2382
    for key, rows in total.items():
        table.append(dict(sequence="pooled",method=key,**metrics(rows)))
    with (OUT/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    for key in total:
        scores = [r["grid_mae"] for r in table if r["method"]==key and r["sequence"]!="pooled"]
        print(key, "equal-sequence grid MAE", np.mean(scores))


if __name__ == "__main__":
    main()
