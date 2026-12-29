"""Read raw VisDrone annotations. Download only explicitly requested validation sets."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import os
from urllib.request import urlretrieve
from zipfile import ZipFile
import cv2
from vision import VIS_VEHICLES, rect, aabb, iou, fraction

DET = "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip"
MOT = "https://drive.google.com/file/d/1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu/view"


def annotations(path, mot=False):
    data = {}
    with Path(path).open(encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row:
                continue
            idx = int(row[0]) if mot else 0
            start = 2 if mot else 0
            x,y,w,h,score,cls = map(float,row[start:start+6])
            valid, ignore = data.setdefault(idx,([],[]))
            if min(w,h)<=0:
                continue
            if score<=0 or cls in (0,11):
                ignore.append(rect(x,y,w,h))
            elif cls in VIS_VEHICLES:
                valid.append(rect(x,y,w,h))
    return data


def evaluate(dets, gt, roi):
    valid,ignore = gt
    boxes = [aabb(d.poly) for d in sorted(dets,key=lambda d:-d.score)]
    boxes = [b for b in boxes if not any(fraction(b,z)>.5 for z in ignore)]
    matched = set()
    inside = lambda p: cv2.pointPolygonTest(roi,tuple(p.mean(axis=0)),False)>=0
    for box in boxes:
        score,idx = max(((iou(box,p),j) for j,p in enumerate(valid) if j not in matched),
                        default=(0,None))
        if score>=.5:
            matched.add(idx)
    tp = len(matched)
    return dict(tp=tp,fp=len(boxes)-tp,fn=len(valid)-tp,gt=len(valid),
                count_error=abs(len(boxes)-len(valid)),
                roi_gt=sum(inside(p) for p in valid),
                roi_tp=sum(inside(valid[j]) for j in matched))


def extract(archive, dest):
    with ZipFile(archive) as z:
        for item in z.infolist():
            target = (dest/item.filename).resolve()
            if dest.resolve() not in target.parents or item.is_dir():
                continue
            if target.suffix.lower() not in (".jpg",".jpeg",".png",".txt"):
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(item) as reader, target.open("wb") as writer:
                shutil.copyfileobj(reader,writer)


def download(kind, root):
    name = "VisDrone2019-"+kind.upper()+"-val"
    root.mkdir(exist_ok=True,parents=True)
    archive = root/(name+".zip")
    if not archive.exists():
        temp = archive.with_suffix(".part")
        if kind=="det":
            urlretrieve(DET,temp)
        else:
            gdown = os.environ.get("GDOWN") or shutil.which("gdown")
            if not gdown:
                raise SystemExit("Install gdown or place "+MOT+" at "+str(archive))
            subprocess.run([gdown,"1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu","-O",str(temp)],check=True)
        with ZipFile(temp):
            pass
        temp.replace(archive)
    extract(archive,root)
    base = root/name
    if not (base/"annotations").exists():
        raise SystemExit("Check archive structure under "+str(root))
    if kind=="det":
        candidates = []
        for path in sorted((base/"annotations").glob("*.txt")):
            count = len(annotations(path).get(0,([],[]))[0])
            if count:
                candidates.append((count,base/"images"/(path.stem+".jpg")))
        if not candidates:
            raise SystemExit("No vehicle images")
        # Choose by GT count only, before model predictions are available.
        image = min(candidates,key=lambda p:abs(p[0]-25))[1]
        (root/"demo.txt").write_text(str(image)+"\n",encoding="utf-8")
        print("DET demo:",image)
    else:
        seqs = sorted(p for p in (base/"sequences").iterdir() if p.is_dir())
        for p in seqs:
            print("MOT:",p)
        (root/"sequence.txt").write_text(str(seqs[0])+"\n",encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset",choices=["det","mot","all"])
    parser.add_argument("--root",type=Path,default=Path("datasets"))
    args = parser.parse_args()
    for kind in (["det","mot"] if args.dataset=="all" else [args.dataset]):
        download(kind,args.root)
