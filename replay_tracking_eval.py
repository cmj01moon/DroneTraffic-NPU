from pathlib import Path
from collections import defaultdict
import csv, json, cv2, numpy as np
from vision import Detection, rect, VIS_VEHICLES
from traffic import Tracker
ROOT = Path('datasets/VisDrone2019-MOT-val')
OUT = Path('outputs/density_demo/six')
groups = defaultdict(list)
for line in Path('outputs/mot_fusion/full_boxes.jsonl').open():
    r = json.loads(line); groups[r['sequence']].append(r)
def iou(a,b):
    x1,y1 = max(a[0],b[0]),max(a[1],b[1])
    x2,y2 = min(a[2],b[2]),min(a[3],b[3])
    inter = max(0,x2-x1)*max(0,y2-y1)
    aa = max(0,a[2]-a[0])*max(0,a[3]-a[1])
    bb = max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/max(1e-9,aa+bb-inter)
assert iou([0,0,10,10],[0,0,10,10]) == 1 and iou([0,0,1,1],[2,2,3,3]) == 0
summaries = []
for seq, frames in sorted(groups.items()):
    gt = defaultdict(list)
    with (ROOT/'annotations'/f'{seq}.txt').open() as f:
        for row in csv.reader(f):
            frame, ident = int(row[0]), int(row[1])
            x,y,w,h,score,cls = map(float,row[2:8])
            if score > 0 and int(cls) in VIS_VEHICLES and ident >= 0 and w > 0 and h > 0:
                gt[frame].append((ident,[x,y,x+w,y+h]))
    image = cv2.imread(str(ROOT/'sequences'/seq/'0000001.jpg'))
    h,w = image.shape[:2]
    tracker = Tracker(np.float32([[0,h/2],[w,h/2]]))
    previous, gt_side, gt_counted = {}, {}, set()
    switches = matches = 0
    gt_counts = [0,0]
    last_seen = {}
    for r in frames:
        i = r['frame']
        boxes = [b[:4] for b in r['xyxy_score_source']]
        dets = [Detection(rect(b[0],b[1],b[2]-b[0],b[3]-b[1]),float(b[4]),0) for b in r['xyxy_score_source']]
        ids = tracker.update(dets)
        targets = gt[i]
        candidates = sorted(((iou(box,gb),j,k) for j,box in enumerate(boxes) for k,(_,gb) in enumerate(targets)), reverse=True)
        used_p, used_g = set(), set()
        for overlap,j,k in candidates:
            if overlap < 0.5: break
            if j in used_p or k in used_g: continue
            used_p.add(j); used_g.add(k); matches += 1
            ident = targets[k][0]
            if ident in previous and previous[ident] != ids[j]: switches += 1
            previous[ident] = ids[j]
        for ident,b in targets:
            cx,cy = (b[0]+b[2])/2,(b[1]+b[3])/2
            signed = cy-h/2
            if i-last_seen.get(ident,i) > 5: gt_side.pop(ident,None)
            last_seen[ident] = i
            if abs(signed) <= 2: continue
            old = gt_side.get(ident)
            if old and old[0]*signed < 0 and ident not in gt_counted:
                xhit = old[1] + (cx-old[1])*(-old[0])/(signed-old[0])
                if 0 <= xhit <= w:
                    gt_counts[int(signed < 0)] += 1; gt_counted.add(ident)
            gt_side[ident] = (signed,cx)
    summaries.append(dict(sequence=seq,frames=len(frames),matched_pairs=matches,id_switches=switches,pred_down=tracker.count[0],pred_up=tracker.count[1],gt_down=gt_counts[0],gt_up=gt_counts[1]))
    print(summaries[-1],flush=True)
with (OUT/'tracking_replay.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=summaries[0].keys()); writer.writeheader(); writer.writerows(summaries)
