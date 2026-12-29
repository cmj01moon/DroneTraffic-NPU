"""Compare model-specific detections with cross-model NMS on matched frames."""
import csv
import json
import sys
import numpy as np
from PIL import Image

from bench_density_abc import grid, metrics
from data import annotations, evaluate
from vision import Detection, rect, aabb, decode, merge
from mot_obb_stream import OUT, CACHE, ROOT, select


def compare(stage, sweep=False):
    thresholds = [i/100 for i in range(5,51,5)] if sweep else [.45 if stage=="full" else .05]
    name = "pilot_sweep" if sweep else stage
    totals = {k:[] for k in ("26m","obb","fusion")}
    if sweep:
        totals = {"26m": [], **{f"fusion_{t:.2f}":[] for t in thresholds}}
    report = []
    with (OUT/f"{name}_boxes.jsonl").open("w") as log:
        for folder in sorted(CACHE.glob("uav*")):
            seq = folder.name
            paths = select(seq,stage)
            if not paths:
                continue
            with Image.open(paths[0]) as img:
                w,h = img.size
            roi = rect(w*.25,h*.3,w*.5,h*.4)
            scale = 1024/max(w,h)
            transform = (scale,(1024-round(w*scale))//2,(1024-round(h*scale))//2)
            gt = annotations(ROOT/"annotations"/(seq+".txt"),mot=True)
            cache = {r["frame"]:r["xyxy_score_class"] for r in
                     map(json.loads,(folder/"boxes.jsonl").read_text().splitlines())}
            rows = {k:[] for k in totals}
            pilot = {f.stem for f in select(seq,"pilot")}
            for path in paths:
                i = int(path.stem)
                truth = gt.get(i,([],[]))
                target = grid([p.mean(0) for p in truth[0]],(w,h))
                coco = [Detection(rect(x,y,X-x,Y-y),s,int(c),0)
                        for x,y,X,Y,s,c in cache[i] if s>=.25]
                raw = np.load(OUT/seq/(path.stem+".npy"))
                obb = [Detection(aabb(d.poly),d.score,d.cls,1)
                       for d in decode([raw],transform,(0,0,w,h),1,.05)]
                variants = {"26m":coco}
                for t in thresholds:
                    selected = [d for d in obb if d.score >= float(np.float32(t))]
                    fused = merge(coco+selected,.4)
                    if sweep:
                        variants[f"fusion_{t:.2f}"] = fused
                    else:
                        variants.update(obb=selected, fusion=fused)
                record = dict(sequence=seq,frame=i,pilot=path.stem in pilot,gt=target.tolist())
                if not sweep:
                    record["obb_conf"] = thresholds[0]
                    record["xyxy_score_source"] = [
                        [*d.poly.min(0).tolist(), *d.poly.max(0).tolist(),
                         d.score, "obb" if d.tile else "26m"] for d in fused]
                for k,ds in variants.items():
                    pred = grid([d.center for d in ds],(w,h))
                    record[k] = pred.tolist()
                    rows[k].append(dict(error=pred-target,pilot=record["pilot"],
                                        unseen=not pilot,**evaluate(ds,truth,roi)))
                print(json.dumps(record),file=log)
            for k,rs in rows.items():
                totals[k].extend(rs)
                report.append(dict(sequence=seq,method=k,**metrics(rs)))
            print(seq,flush=True)
    for k,rs in totals.items():
        assert len(rs)==(90 if stage=="pilot" else 2382)
        report.append(dict(sequence="all",method=k,**metrics(rs)))
        if stage=="full":
            report.append(dict(sequence="nonpilot",method=k,**metrics([r for r in rs if not r["pilot"]])))
            report.append(dict(sequence="unseen_sequences",method=k,**metrics([r for r in rs if r["unseen"]])))
    with (OUT/f"{name}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=report[0])
        writer.writeheader()
        writer.writerows(report)
    for r in report:
        print(r["sequence"],r["method"],*[round(r[k],4) for k in
              ("grid_mae","count_mae","precision","recall","f1")])


if __name__ == "__main__":
    if sys.argv[1]=="sweep":
        compare("pilot", sweep=True)
    else:
        compare(sys.argv[1])
