"""CPU analysis. Counts apply to one fixed camera view."""
import cv2
import numpy as np
from vision import aabb, fraction, iou


class Tracker:
    """Greedy one-to-one matching with velocity and a finite tripwire."""
    def __init__(self, line):
        self.a, self.b = line
        self.length = float(np.linalg.norm(self.b-self.a))
        self.axis = (self.b-self.a)/self.length
        self.normal = np.float32([-self.axis[1], self.axis[0]])
        self.live = {}
        self.next_id = 1
        self.count = [0,0]

    def update(self, detections):
        pairs = []
        for key, t in self.live.items():
            pred = t["box"] + t["v"]*(t["age"]+1)
            mid = pred.mean(axis=0)
            scale = max(20., float(np.linalg.norm(np.ptp(pred,axis=0))))
            for i,d in enumerate(detections):
                distance = np.linalg.norm(d.center-mid)/scale
                if distance < .95:
                    pairs.append((distance + .5*(1-iou(pred,d.poly)),key,i))
        assigned, used = {}, set()
        for _,key,i in sorted(pairs):
            if i not in assigned and key not in used:
                assigned[i] = key
                used.add(key)
        ids = []
        for i,d in enumerate(detections):
            c = d.center
            if i in assigned:
                key = assigned[i]
                t = self.live[key]
                v = (c-t["box"].mean(axis=0))/(t["age"]+1)
                t["v"] = .7*v + .3*t["v"]
            else:
                key = self.next_id
                self.next_id += 1
                t = self.live[key] = dict(v=np.zeros(2,np.float32), side=None, counted=False)
            t.update(box=d.poly,age=0)
            signed = float((c-self.a) @ self.normal)
            if abs(signed) > 2:  # ignore jitter within a 2 px band
                last = t["side"]
                if last and last[0]*signed < 0 and not t["counted"]:
                    hit = last[1] + (c-last[1])*(last[0]/(last[0]-signed))
                    if 0 <= (hit-self.a) @ self.axis <= self.length:
                        self.count[int(signed<0)] += 1
                        t["counted"] = True
                t["side"] = (signed, c)
            ids.append(key)
        for key in list(self.live):
            if key not in used and key not in ids:
                self.live[key]["age"] += 1
                if self.live[key]["age"] > 4:
                    del self.live[key]
        return ids


def cells(points,w,h,n):
    grid = np.zeros((n,n), dtype=int)
    for x,y in points:
        grid[min(n-1,max(0,int(y*n/h))),min(n-1,max(0,int(x*n/w)))] += 1
    return grid


def stats(dets,roi,threshold):
    ratios = [(fraction(d.poly,roi),fraction(aabb(d.poly),roi)) for d in dets]
    return ratios, [sum(r[j]>=threshold for r in ratios) for j in (0,1)]


def draw(image,dets,roi,line,tracker,args,mode):
    frame = image.copy()
    h,w = frame.shape[:2]
    show = lambda task: args.task in ("all",task)
    ratios, alerts = stats(dets,roi,args.alert)
    ids = tracker.update(dets) if show("tracking") else [None]*len(dets)
    grid = cells([d.center for d in dets],w,h,args.grid)
    if show("density"):
        heat = cv2.applyColorMap(np.clip(grid*32,0,255).astype("uint8"),cv2.COLORMAP_TURBO)
        heat = cv2.resize(heat,(w,h),interpolation=cv2.INTER_NEAREST)
        cv2.addWeighted(frame,.76,heat,.24,0,frame)
        for (r,c),val in np.ndenumerate(grid):
            x,y = int(w*c/args.grid),int(h*r/args.grid)
            cv2.rectangle(frame,(x,y),(int(w*(c+1)/args.grid),int(h*(r+1)/args.grid)),(190,190,190),1)
            cv2.putText(frame,str(val),(x+6,y+24),0,.65,(255,255,255),2,cv2.LINE_AA)
    if show("intrusion") or mode=="roi":
        cv2.polylines(frame,[roi.astype("int32")],True,(255,220,10),2)
    if show("tracking"):
        cv2.arrowedLine(frame,tuple(line[0].astype(int)),tuple(line[1].astype(int)),(255,80,240),3)
    j = int(args.box=="aabb")
    records = []
    for d,pair,key in zip(dets,ratios,ids):
        box = aabb(d.poly) if j else d.poly
        r = pair[j]
        col = (106,238,90)
        label = f"#{key} " if key else ""
        if show("intrusion"):
            if r>=args.alert:
                col = (50,50,255)
            elif r>=args.warn:
                col = (0,205,255)
            label += f"{r:.0%}"
        cv2.polylines(frame,[box.astype("int32")],True,col,2)
        x,y = box.min(axis=0).astype(int)
        cv2.putText(frame,label,(max(x,0),max(15,y-3)),0,.45,col,1,cv2.LINE_AA)
        records.append(dict(id=key,confidence=d.score,dota_class=d.cls,
                            polygon=d.poly.tolist(),obb_ratio=pair[0],aabb_ratio=pair[1]))
    msg = f"{mode} | Vehicles {len(dets)}"
    if show("intrusion"):
        msg += f" | Alert {args.box} {alerts[j]}"
    if show("tracking"):
        msg += f" | + {tracker.count[0]}  - {tracker.count[1]}"
    if show("density"):
        msg += f" | Peak {grid.max()}"
    scale = min(.76, w/(len(msg)*21+20))
    cv2.rectangle(frame,(0,h-37),(w,h),(18,28,37),-1)
    cv2.putText(frame,msg,(6,h-11),0,scale,(255,255,255),1,cv2.LINE_AA)
    return frame, dict(vehicles=len(dets),obb_alerts=alerts[0],aabb_alerts=alerts[1],
                       positive=tracker.count[0],negative=tracker.count[1],peak=int(grid.max())), dict(
                       grid=grid.tolist(),objects=records)
