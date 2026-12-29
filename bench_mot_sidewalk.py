"""Join existing NPU box caches with frame-specific sidewalk polygons.

Does NOT rerun NPU inference or modify teammate files. Run from repository root.
  python3 -u bench_mot_sidewalk.py --source grid -o outputs/sidewalk_grid
  python3 -u bench_mot_sidewalk.py --source fusion -o outputs/sidewalk_fusion
Metrics against MOT boxes are ROI-derived proxy agreement, NOT measured violation accuracy.
"""
import argparse
import collections
import csv
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from mot_sidewalk_roi import SidewalkROIStore, SidewalkAssessment
from data import annotations

ROOT = Path("datasets/VisDrone2019-MOT-val")
GRID_CACHE = Path("outputs/mot_yolo26m_grid")
FUSION_CACHE = Path("outputs/mot_fusion/full_boxes.jsonl")


def xyxy(poly):
    return np.r_[poly.min(0),poly.max(0)].tolist()


def iou_one(box, boxes):
    b = np.asarray(box[:4], dtype=float)
    if not len(boxes):
        return np.empty(0)
    z = np.asarray(boxes, dtype=float)
    overlap = np.maximum(0,np.minimum(b[2:],z[:,2:])-np.maximum(b[:2],z[:,:2])).prod(1)
    area = np.maximum(0,z[:,2:]-z[:,:2]).prod(1)
    return overlap / np.maximum(1e-9,area+np.maximum(0,b[2:]-b[:2]).prod()-overlap)


def ignored(box, ignore):
    b = np.asarray(box[:4],float)
    if not len(ignore): return False
    z = np.asarray(ignore,float)
    overlap = np.maximum(0,np.minimum(b[2:],z[:,2:])-np.maximum(b[:2],z[:,:2])).prod(1)
    return bool(np.any(overlap / max(1e-9,np.maximum(0,b[2:]-b[:2]).prod()) > .5))


def proxy_eval(pred, gt, ignore, assess):
    # Ground-truth box overlap against the SAME provisional sidewalk masks.
    gt_positive = [b for b in gt if assess.classify(b)["state"] == "candidate"]
    candidates = sorted([v for v in pred if v["state"] == "candidate" and not ignored(v["xyxy"],ignore)],
                        key=lambda x:-x["score"])
    used=set()
    for p in candidates:
        overlaps = iou_one(p["xyxy"],gt_positive)
        if used: overlaps[list(used)] = -1
        if len(overlaps) and overlaps.max() >= .5: used.add(int(overlaps.argmax()))
    return len(used),len(candidates)-len(used),len(gt_positive)-len(used),len(gt_positive)


def summary(rows):
    d = {k:sum(r[k] for r in rows) for k in ("vehicles","candidate_boxes","review_boxes",
        "proxy_tp","proxy_fp","proxy_fn","proxy_gt")}
    tp,fp,fn=(d[k] for k in ("proxy_tp","proxy_fp","proxy_fn"))
    return dict(frames=len(rows),**d,proxy_precision=tp/max(1,tp+fp),proxy_recall=tp/max(1,tp+fn),
                proxy_f1=2*tp/max(1,2*tp+fp+fn),
                frames_with_candidates=sum(r["candidate_boxes"]>0 for r in rows))


def load_cache(args, sequences):
    data={}
    if args.source=="fusion":
        with Path(args.cache or FUSION_CACHE).open() as f:
            for line in f:
                r=json.loads(line)
                s=r["sequence"]
                if s not in sequences: continue
                key=(s,int(r["frame"]))
                if key in data: raise ValueError(f"Duplicate cache row {key}")
                data[key]=r["xyxy_score_source"]
    else:
        for s in sequences:
            p=Path(args.cache or GRID_CACHE)/s/"boxes.jsonl"
            if not p.exists() and args.allow_partial: continue
            with p.open() as f:
                for line in f:
                    r=json.loads(line)
                    key=(s,int(r["frame"]))
                    if key in data: raise ValueError(f"Duplicate cache row {key}")
                    data[key]=r["xyxy_score_class"]
    return data


def overlay(path, mask, contours, detections, dest, entry):
    image=cv2.imread(str(path))
    if image is None or image.shape[:2]!=mask.shape: raise ValueError(f"Invalid image {path}")
    tint=image.copy()
    tint[mask!=0]=(30,210,120)
    image=cv2.addWeighted(image,.77,tint,.23,0)
    cv2.polylines(image,contours,True,(40,240,160),2)
    for p in detections:
        x,y,X,Y=map(lambda v:int(round(v)),p["xyxy"])
        c={"candidate":(40,45,255),"review":(0,210,255),"clear":(100,220,80),"out_of_frame":(100,100,100)}[p["state"]]
        cv2.rectangle(image,(x,y),(X,Y),c,2)
        if p["state"] in ("candidate","review"):
            cv2.putText(image,f"{p['overlap']:.0%}",(x,max(12,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,c,1,cv2.LINE_AA)
    n=sum(p["state"]=="candidate" for p in detections)
    cv2.putText(image,f"Provisional ROI | candidates: {n} | {entry['source']}",(8,24),0,.65,(255,255,255),2)
    cv2.imwrite(str(dest),image)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",choices=("grid","fusion"),default="grid")
    ap.add_argument("--cache",type=Path)
    ap.add_argument("--rois",type=Path)
    ap.add_argument("--sequence",action="append")
    ap.add_argument("--limit",type=int,default=0,help="Maximum per sequence; 0=all")
    ap.add_argument("--allow-partial",action="store_true")
    ap.add_argument("--warn",type=float,default=.10)
    ap.add_argument("--alert",type=float,default=.25)
    ap.add_argument("--strong",type=float,default=.50)
    ap.add_argument("--conf",type=float,default=0.,help="Additional box confidence filter")
    ap.add_argument("--no-media",action="store_true")
    ap.add_argument("-o","--out",type=Path,required=True)
    args=ap.parse_args()
    if args.limit<0: ap.error("limit >= 0")
    cv2.setNumThreads(1)
    store=SidewalkROIStore(args.rois)
    sequences=args.sequence or list(store.sequences)
    for s in sequences:
        if s not in store.sequences: ap.error(f"Unknown labeled sequence {s}")
    cache=load_cache(args,sequences)
    selected={}
    for s in sequences:
        names=sorted(store.sequences[s])[:args.limit or None]
        selected[s]=[p for p in names if (s,int(Path(p).stem)) in cache]
        if len(selected[s])!=len(names) and not args.allow_partial:
            raise ValueError(f"{s}: cache covers {len(selected[s])}/{len(names)} frames; use --allow-partial for incomplete runs")
    if not sum(map(len,selected.values())):raise ValueError("No matching cached detections")
    args.out.mkdir(parents=True,exist_ok=False)
    all_rows=[]; reports=[]; start=perf_counter()
    with (args.out/"frames.csv").open("w",newline="") as csvfile,(args.out/"candidates.jsonl").open("w") as objects:
        writer=None
        for s,names in selected.items():
            if not names: continue
            seqroot=ROOT/"sequences"/s
            first=cv2.imread(str(seqroot/names[0]))
            if first is None:raise ValueError(f"Missing sequence image {s}/{names[0]}")
            h,w=first.shape[:2]; del first
            truth=annotations(ROOT/"annotations"/(s+".txt"),mot=True)
            previews={names[0],names[len(names)//2],names[-1]}
            rows=[]
            for n in names:
                frame=int(Path(n).stem)
                mask,contours,entry=store.mask(s,n,w,h)
                assess=SidewalkAssessment(mask,args.warn,args.alert,args.strong)
                detections=[]
                for b in cache[s,frame]:
                    if float(b[4])<args.conf: continue
                    box=list(map(float,b[:4]))
                    if not np.isfinite(box).all() or box[2]<=box[0] or box[3]<=box[1]: continue
                    detections.append(dict(xyxy=box,score=float(b[4]),model_class_or_source=b[5],**assess.classify(box)))
                valid,ignore=truth.get(frame,([],[]))
                tp,fp,fn,ngt=proxy_eval(detections,[xyxy(p) for p in valid],[xyxy(p) for p in ignore],assess)
                r=dict(sequence=s,frame=frame,roi_source=entry["source"],roi_review_required=entry.get("review_required",True),
                       vehicles=len(detections),candidate_boxes=sum(d["state"]=="candidate" for d in detections),
                       review_boxes=sum(d["state"]=="review" for d in detections),
                       proxy_tp=tp,proxy_fp=fp,proxy_fn=fn,proxy_gt=ngt)
                if writer is None:
                    writer=csv.DictWriter(csvfile,fieldnames=list(r));writer.writeheader()
                writer.writerow(r); rows.append(r)
                print(json.dumps(dict(sequence=s,frame=frame,roi_source=entry["source"],
                                      rois=entry["rois"],detections=[d for d in detections if d["state"] in ("candidate","review")])),file=objects)
                if not args.no_media and n in previews:
                    dest=args.out/s;dest.mkdir(exist_ok=True)
                    overlay(seqroot/n,mask,contours,detections,dest/n,entry)
            all_rows.extend(rows);sr=dict(sequence=s,**summary(rows));reports.append(sr)
            print(s,sr,flush=True)
    reports.append(dict(sequence="all",**summary(all_rows)))
    with (args.out/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=reports[0]);writer.writeheader();writer.writerows(reports)
    result=dict(source=args.source,roi_file=str(store.path),thresholds=dict(warn=args.warn,alert=args.alert,strong=args.strong),
                expected_frames=sum(len(sorted(store.sequences[s])[:args.limit or None]) for s in sequences),
                processing_seconds=round(perf_counter()-start,3),
                note="Proxy agreement uses MOT vehicle GT boxes and the same provisional ROI; NOT independently labeled sidewalk-intrusion accuracy. Box counts are per frame, not unique vehicles/events.",
                **summary(all_rows))
    (args.out/"summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":main()
