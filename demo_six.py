from pathlib import Path
import csv, json, subprocess
import cv2
import numpy as np
from data import annotations
ROOT = Path('datasets/VisDrone2019-MOT-val')
OUT = Path('outputs/density_demo/six')
OUT.mkdir(parents=True, exist_ok=True)
W, H = 960, 540
cv2.setNumThreads(2)
def measure(boxes, sx, sy):
    mask = np.zeros((H, W), np.uint8)
    counts = np.zeros(9, dtype=int)
    drawn = []
    for box in boxes:
        x1, y1, x2, y2 = np.rint(np.asarray(box[:4]) * [sx, sy, sx, sy]).astype(int)
        x1, x2 = np.clip([x1, x2], 0, W)
        y1, y2 = np.clip([y1, y2], 0, H)
        if x2 <= x1 or y2 <= y1: continue
        cx, cy = min((x1+x2)//2, W-1), min((y1+y2)//2, H-1)
        counts[(cy//180)*3 + cx//320] += 1
        mask[y1:y2, x1:x2] = 1
        drawn.append((int(x1), int(y1), int(x2), int(y2)))
    pct = np.array([100.0*mask[y:y+180, x:x+320].mean() for y in (0,180,360) for x in (0,320,640)])
    return counts, pct, drawn
a, p, _ = measure([[300,0,340,180], [300,0,340,180]], 1, 1)
assert a.tolist() == [0,2,0,0,0,0,0,0,0] and np.allclose(p[:3], [6.25,6.25,0])
assert measure([],1,1)[1].sum() == 0
groups = {}
for line in Path('outputs/mot_fusion/full_boxes.jsonl').open():
    r = json.loads(line); groups.setdefault(r['sequence'], []).append(r)
assert len(groups) == 6
rows, summaries = [], []
for seq, items in sorted(groups.items()):
    gt = annotations(ROOT/'annotations'/f'{seq}.txt', mot=True)
    code = seq[6:10]
    path = OUT / f'traffic_{code}.mp4'
    args = ['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','12','-i','-','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','25','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    proc = subprocess.Popen(args, stdin=subprocess.PIPE)
    errors = []
    for i, r in enumerate(items, 1):
        assert r['frame'] == i
        img = cv2.imread(str(ROOT/'sequences'/seq/f'{i:07}.jpg'))
        if img is None: raise RuntimeError(f'missing frame {seq}/{i}')
        h, w = img.shape[:2]; sx, sy = W/w, H/h
        pred = [b[:4] for b in r['xyxy_score_source']]
        truth = [[*poly.min(0), *poly.max(0)] for poly in gt.get(i, ([], []))[0]]
        pc, pp, boxes = measure(pred, sx, sy)
        gc, gp, _ = measure(truth, sx, sy)
        row = {'seq':seq, 'frame':i, 'pred_count':int(pc.sum()), 'gt_count':int(gc.sum()), 'pred_pct':float(pp.mean()), 'gt_pct':float(gp.mean())}
        for j in range(9):
            row.update({f'pred_count_{j}':int(pc[j]), f'gt_count_{j}':int(gc[j]), f'pred_pct_{j}':float(pp[j]), f'gt_pct_{j}':float(gp[j])})
        rows.append(row)
        errors.append([abs(pc.sum()-gc.sum()), abs(pp.mean()-gp.mean()), np.abs(pc-gc).mean(), np.abs(pp-gp).mean()])
        img = cv2.resize(img, (W,H))
        for x1,y1,x2,y2 in boxes: cv2.rectangle(img,(x1,y1),(x2,y2),(80,235,80),1)
        for x in (320,640): cv2.line(img,(x,0),(x,H-1),(0,210,255),1)
        for y in (180,360): cv2.line(img,(0,y),(W-1,y),(0,210,255),1)
        cv2.rectangle(img,(0,0),(W,25),(20,24,30),-1)
        cv2.putText(img,f'{code}  frame {i}/{len(items)}  cached fusion boxes (green)  12 fps', (8,18),cv2.FONT_HERSHEY_SIMPLEX,0.52,(255,255,255),1,cv2.LINE_AA)
        for j in range(9):
            x, y = (j%3)*320+4, (j//3)*180+34
            cv2.rectangle(img,(x,y-14),(x+217,y+23),(20,24,30),-1)
            cv2.putText(img,f'P {pc[j]}  {pp[j]:.1f}%  |  GT {gc[j]}  {gp[j]:.1f}%',(x+3,y),cv2.FONT_HERSHEY_SIMPLEX,0.42,(255,255,255),1,cv2.LINE_AA)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    if proc.wait() != 0: raise RuntimeError(f'ffmpeg failed for {seq}')
    m = np.mean(errors,axis=0)
    summaries.append(dict(seq=seq,frames=len(items),count_mae=m[0],occupancy_mae_pp=m[1],grid_count_mae=m[2],grid_occupancy_mae_pp=m[3]))
    print(seq, len(items), m, flush=True)
for name, data in [('grid_frames.csv',rows),('grid_summary.csv',summaries)]:
    with (OUT/name).open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys()); writer.writeheader(); writer.writerows(data)
print('DONE', len(rows), flush=True)
