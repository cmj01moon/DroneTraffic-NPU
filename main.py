"""Terminal entry point. No display or notebook required."""
import argparse
import csv
from itertools import islice
import json
import os
from pathlib import Path
from time import perf_counter as clock

import cv2
import numpy as np
from data import annotations, evaluate
from traffic import Tracker, draw
from vision import infer, load_engine

IMAGES = {".jpg",".jpeg",".png",".bmp",".webp"}
MODES = ("baseline","grid","roi")


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m","--model",type=Path,default=os.getenv("MODEL","assets/models/yolo26n-obb.dxnn"))
    p.add_argument("-i","--input",type=Path,required=True,help="Image, DET images folder, MOT sequence folder or video")
    p.add_argument("--mode",choices=(*MODES,"compare"),default="baseline")
    p.add_argument("--task",choices=["intrusion","density","tracking","all"],default="all")
    p.add_argument("--box",choices=["obb","aabb"],default="obb")
    p.add_argument("--roi",type=float,nargs=8,default=[.25,.3,.75,.3,.75,.7,.25,.7],help="4 ordered normalized corners")
    p.add_argument("--line",type=float,nargs=4,default=[.1,.5,.9,.5],help="Directed segment x1 y1 x2 y2 in [0,1]")
    p.add_argument("--conf",type=float,default=.3)
    p.add_argument("--overlap",type=float,default=.2)
    p.add_argument("--nms",type=float,default=.4)
    p.add_argument("--warn",type=float,default=.1)
    p.add_argument("--alert",type=float,default=.3)
    p.add_argument("--grid",type=int,default=4)
    p.add_argument("--det-gt",type=Path,help="VisDrone DET annotations directory (independent images)")
    p.add_argument("--mot-gt",type=Path,help="VisDrone MOT sequence txt for numbered frames")
    p.add_argument("--limit",type=int,default=0,help="0 = entire input")
    p.add_argument("--fps",type=float,default=25.,help="Playback rate for output AVI")
    p.add_argument("--warmup",type=int,default=1)
    p.add_argument("--show",action="store_true")
    p.add_argument("--no-media",action="store_true")
    p.add_argument("-o","--out",type=Path,default=Path("outputs"))
    a = p.parse_args(argv)
    if not (0<a.conf<=1 and 0<a.nms<=1 and 0<=a.overlap<.8 and 0<=a.warn<a.alert<=1
            and 1<=a.grid<=32 and min(a.limit,a.warmup)>=0 and a.fps>0):
        p.error("Invalid threshold, grid, fps, limit or warmup")
    if any(not 0<=v<=1 for v in a.roi+a.line) or a.line[:2]==a.line[2:]:
        p.error("Use normalized coordinates and a nonzero line")
    if not cv2.isContourConvex(np.float32(a.roi).reshape(-1,2)):
        p.error("ROI must be an ordered convex quadrilateral")
    if a.det_gt and a.mot_gt:
        p.error("Select only one ground truth format")
    if a.det_gt and a.task=="tracking":
        p.error("Use a MOT sequence, not independent DET images, for tracking")
    if a.mot_gt and not a.input.is_dir():
        p.error("Use one numbered sequence directory with --mot-gt")
    return a


def frames(path):
    if path.is_dir() or path.suffix.lower() in IMAGES:
        paths = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGES) if path.is_dir() else [path]
        for f in paths:
            image = cv2.imread(str(f))
            if image is None:
                raise ValueError(f"Cannot decode {f}")
            yield f.stem,image
    else:
        video = cv2.VideoCapture(str(path))
        try:
            index = 0
            while True:
                ok,image = video.read()
                if not ok:
                    break
                index += 1
                yield str(index),image
        finally:
            video.release()


def dump(path,obj):
    path.write_text(json.dumps(obj,default=str,ensure_ascii=False,indent=2),encoding="utf-8")


def run(engine,a,mode):
    out = a.out/mode
    out.mkdir(exist_ok=True,parents=True)
    dump(out/"settings.json",dict(vars(a),mode=mode))
    mot = annotations(a.mot_gt,True) if a.mot_gt else {}
    sequence = not a.det_gt and (a.input.is_dir() or a.input.suffix.lower() not in IMAGES)
    if a.det_gt and a.input.is_file() and a.input.suffix.lower() not in IMAGES:
        raise ValueError("DET annotations require images")
    if not sequence and a.task=="tracking":
        raise ValueError("Tracking requires a sequence")
    tracker = writer = None
    rows = []
    start = clock()
    read_start = start
    try:
        with (out/"objects.jsonl").open("w",encoding="utf-8") as log, (out/"frames.csv").open("w",newline="") as stream:
            for index,(name,image) in enumerate(islice(frames(a.input),a.limit or None)):
                tick = clock()
                h,w = image.shape[:2]
                roi = np.float32(a.roi).reshape(4,2)*np.float32([w,h])
                line = np.float32(a.line).reshape(2,2)*np.float32([w,h])
                if tracker is None or not sequence:
                    tracker = Tracker(line)
                    shape = image.shape
                if image.shape != shape:
                    raise ValueError("Sequence resolution changed")
                dets,times,trace = infer(engine,image,mode,roi,a,index==0)
                if trace:
                    dump(out/"raw.json",trace)
                    print(mode,"first tile",trace[0])
                analysis = clock()
                frame,counts,records = draw(image,dets,roi,line,tracker,a,mode)
                counts["large"] = sum(d.cls==9 for d in dets)
                counts["small"] = sum(d.cls==10 for d in dets)
                after = clock()
                ev = {}
                if a.det_gt:
                    gt = annotations(a.det_gt/(name+".txt")).get(0,([],[]))
                    ev = evaluate(dets,gt,roi)
                elif a.mot_gt:
                    ev = evaluate(dets,mot.get(int(name),([],[])),roi)
                io = clock()
                if not a.no_media:
                    if sequence:
                        if writer is None:
                            writer = cv2.VideoWriter(str(out/"result.avi"),cv2.VideoWriter_fourcc(*"MJPG"),a.fps,(w,h))
                            if not writer.isOpened():
                                raise RuntimeError("MJPG unavailable. Use --no-media")
                        writer.write(frame)
                    if not sequence or index==0:
                        if not cv2.imwrite(str(out/(name+".jpg")),frame):
                            raise OSError("Cannot write output image")
                if a.show:
                    cv2.imshow("DroneTraffic",frame)
                stop = a.show and (cv2.waitKey(1 if sequence else 0)&255 in (27,113))
                log.write(json.dumps(dict(frame=name,**records))+"\n")
                row = dict(frame=name,**counts,**ev,**times,read_ms=1000*(tick-read_start),
                           analysis_draw_ms=1000*(after-analysis),eval_ms=1000*(io-after),
                           output_ms=1000*(clock()-io))
                if not rows:
                    csvout = csv.DictWriter(stream,fieldnames=row.keys())
                    csvout.writeheader()
                csvout.writerow(row)
                rows.append(row)
                if stop:
                    break
                read_start = clock()
    finally:
        if writer is not None:
            writer.release()
        if a.show:
            cv2.destroyAllWindows()
    elapsed = clock()-start
    if not rows:
        raise ValueError("No frames. Check path, video codec and sequence directory.")
    total = lambda field: sum(r[field] for r in rows)
    summary = dict(mode=mode,frames=len(rows),calls=total("calls"),app_fps=len(rows)/elapsed,
                   ms_per_frame=elapsed*1000/len(rows),mean_vehicles=total("vehicles")/len(rows),
                   mean_large=total("large")/len(rows),mean_small=total("small")/len(rows),
                   obb_alerts_per_frame=total("obb_alerts")/len(rows),
                   aabb_alerts_per_frame=total("aabb_alerts")/len(rows),
                   positive=rows[-1]["positive"],negative=rows[-1]["negative"])
    summary.update({k:total(k)/len(rows) for k in rows[0] if k.endswith("_ms")})
    if a.det_gt or a.mot_gt:
        tp,fp,fn = map(total,("tp","fp","fn"))
        summary.update(gt=total("gt"),roi_gt=total("roi_gt"),roi_tp=total("roi_tp"),
                       tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                       f1=2*tp/max(1,2*tp+fp+fn),mae=total("count_error")/len(rows),
                       roi_recall=total("roi_tp")/total("roi_gt") if total("roi_gt") else None)
    dump(out/"summary.json",summary)
    print(json.dumps(summary,indent=2))
    return summary


def main(argv=None):
    a = options(argv)
    if not a.input.exists() or not a.model.is_file():
        raise SystemExit(f"Check input {a.input} and model {a.model}. Run bash kit.sh check.")
    engine = load_engine(a.model)
    for _ in range(a.warmup):
        engine.run([np.full((1024,1024,3),114,np.uint8)])
    modes = MODES if a.mode=="compare" else [a.mode]
    results = [run(engine,a,m) for m in modes]
    if len(results)>1:
        with (a.out/"comparison.csv").open("w",newline="") as f:
            table = csv.DictWriter(f,fieldnames=results[0].keys())
            table.writeheader()
            table.writerows(results)
        if not a.no_media and a.input.suffix.lower() in IMAGES:
            panels = []
            for m in MODES:
                image = cv2.imread(str(a.out/m/(a.input.stem+".jpg")))
                h,w = image.shape[:2]
                panels.append(cv2.resize(image,(640,max(1,round(640*h/w)))))
            if not cv2.imwrite(str(a.out/"comparison.jpg"),cv2.hconcat(panels)):
                raise OSError("Cannot write comparison image")


if __name__=="__main__":
    main()
