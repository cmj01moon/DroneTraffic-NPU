"""Generate frame-by-frame provisional sidewalk ROIs from hand-traced anchors.

Usage from DroneTraffic-NPU:
  python3 datasets/mot_sidewalk_labeling/propagate_mot_rois.py

Requires cv2 and numpy. No NPU inference. Does not edit source frames or GT.
"""
import bisect
import collections
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "VisDrone2019-MOT-val" / "sequences"
ANCHORS = HERE / "anchors.json"
OUTPUT = HERE / "mot_sidewalk_rois.json"
WIDTH, HEIGHT = 640, 360
cv2.setNumThreads(2)
orb = cv2.ORB_create(nfeatures=850)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
cv2.setRNGSeed(7)


def gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if image is None:
        raise IOError(f"Cannot read {path}")
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def features(img):
    pts = cv2.goodFeaturesToTrack(img, 600, 0.012, 8, blockSize=5)
    return pts


def fit_transform(a, b):
    if a is None or len(a) < 15:
        return None
    a, b = np.asarray(a).reshape(-1, 2), np.asarray(b).reshape(-1, 2)
    mat, mask = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
        ransacReprojThreshold=3.0, maxIters=1500, confidence=0.995)
    if mat is None or mask is None:
        return None
    inlier = mask.ravel().astype(bool)
    count = int(inlier.sum())
    ratio = count / len(a)
    if count < 15 or ratio < 0.42:
        return None
    coverage = np.ptp(a[inlier], axis=0)
    if coverage[0] < WIDTH * 0.22 or coverage[1] < HEIGHT * 0.20:
        return None
    M = np.vstack([mat, [0., 0., 1.]])
    scale = np.hypot(mat[0, 0], mat[1, 0])
    if not 0.60 < scale < 1.65:
        return None
    residual = np.linalg.norm(cv2.perspectiveTransform(a[None].astype(np.float32), M)[0] - b, axis=1)
    median = float(np.median(residual[inlier]))
    # Projective refinement only when it improves the robust fit, while
    # constraining the warp to avoid unstable perspective extrapolation.
    H, hm = cv2.findHomography(a, b, cv2.RANSAC, 3.0, maxIters=1100, confidence=.995)
    if H is not None and hm is not None and np.isfinite(H).all():
        hm = hm.ravel().astype(bool)
        if hm.sum() >= max(20, count * .95):
            pred = cv2.perspectiveTransform(a[None].astype(np.float32), H)[0]
            hm_med = float(np.median(np.linalg.norm(pred[hm] - b[hm], axis=1)))
            corner = np.float32([[[0,0],[WIDTH,0],[WIDTH,HEIGHT],[0,HEIGHT]]])
            c = cv2.perspectiveTransform(corner, H)[0]
            aff = cv2.perspectiveTransform(corner, M)[0]
            if (hm_med < median * .85 and np.max(np.linalg.norm(c-aff, axis=1)) < 45
                and cv2.isContourConvex(c.astype(np.float32))):
                M, count, ratio, median = H, int(hm.sum()), float(hm.mean()), hm_med
    return M, {"inliers":count,"inlier_ratio":round(ratio,3),"median_error_px_640":round(median,3)}


def estimate(src, dst, pts):
    if pts is not None:
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(src,dst,pts,None,
            winSize=(25,25),maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.02))
        if nxt is not None:
            back, bst, _ = cv2.calcOpticalFlowPyrLK(dst,src,nxt,None,
                winSize=(25,25),maxLevel=3)
            if back is not None:
                good = (st.ravel()==1)&(bst.ravel()==1)&(np.linalg.norm((back-pts).reshape(-1,2),axis=1)<1.8)
                result = fit_transform(pts[good],nxt[good])
                if result:
                    return result[0],dict(result[1],algorithm="lk_ransac")
    # Rotation / texture fallback.
    ka, da = orb.detectAndCompute(src, None)
    kb, db = orb.detectAndCompute(dst, None)
    if da is not None and db is not None and len(db)>=2:
        pairs = matcher.knnMatch(da,db,k=2)
        good = [pair[0] for pair in pairs if len(pair)==2 and pair[0].distance < .76*pair[1].distance]
        result = fit_transform([ka[m.queryIdx].pt for m in good],[kb[m.trainIdx].pt for m in good])
        if result:
            return result[0],dict(result[1],algorithm="orb_ransac")
    return None


def clip(poly, axis, bound, keep_greater):
    if len(poly)<3:return []
    out=[]
    for a,b in zip(poly,poly[1:]+poly[:1]):
        ai=(a[axis]>=bound) if keep_greater else (a[axis]<=bound)
        bi=(b[axis]>=bound) if keep_greater else (b[axis]<=bound)
        if ai:out.append(a)
        if ai!=bi:
            t=(bound-a[axis])/(b[axis]-a[axis])
            out.append([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])])
    return out


def warp_regions(regions, M):
    result=[]
    for r in regions:
        p=np.array(r["polygon"],dtype=np.float32)*[WIDTH,HEIGHT]
        p=cv2.perspectiveTransform(p[None].astype(np.float32),M)[0]/[WIDTH,HEIGHT]
        if not np.isfinite(p).all():continue
        p=p.tolist()
        for axis,bound,greater in ((0,0,True),(0,1,False),(1,0,True),(1,1,False)):
            p=clip(p,axis,bound,greater)
        p=list(dict.fromkeys(tuple(round(float(x),6) for x in xy) for xy in p))
        if len(p)<3 or abs(cv2.contourArea(np.asarray(p,dtype=np.float32)))<.00025:continue
        result.append({"id":r["id"],"polygon":p})
    return result


def copy_nearest(regions):
    return [{"id":r["id"],"polygon":r["polygon"]} for r in regions]


def main():
    data=json.loads(ANCHORS.read_text())
    expect={"uav0000117_02622_v":349,"uav0000137_00458_v":233,"uav0000182_00000_v":363,
            "uav0000268_05773_v":978,"uav0000305_00000_v":184,"uav0000339_00001_v":275}
    if set(data["sequences"]) != set(expect):raise ValueError("Unexpected anchor sequences")
    if OUTPUT.exists():raise FileExistsError(f"Existing output preserved: {OUTPUT}")
    output={"version":1,"dataset":data["dataset"],"coordinate_system":data["coordinate_system"],
        "excluded":data["excluded"],"description":"Provisional per-frame sidewalk ROI polygons. 90 visual anchors; other frames use camera-motion propagation or flagged nearest-anchor fallback. Not independently validated ground truth, not vehicle intrusion labels.",
        "sequences":{},"summary":{}}
    total=0
    started=time.perf_counter()
    for seq, anchors in data["sequences"].items():
        files=sorted((ROOT/seq).glob("*.jpg"))
        if len(files)!=expect[seq]:raise ValueError(f"{seq}: expected {expect[seq]}, got {len(files)}")
        by_frame={p.name:p for p in files}
        ids=sorted(int(Path(a).stem) for a in anchors)
        if not set(anchors).issubset(by_frame):raise ValueError(seq+": missing anchor")
        def name(n):return f"{n:07d}.jpg"
        cache={}
        counts=collections.Counter()
        frames={}
        for index,p in enumerate(files):
            number=int(p.stem)
            if p.name in anchors:
                regs=anchors[p.name]
                entry={"source":"visual_keyframe","anchor_frame":p.name,"review_required":True,"rois":regs}
            else:
                pos=bisect.bisect_left(ids,number)
                choices=sorted(ids[max(0,pos-1):min(len(ids),pos+1)],key=lambda a:abs(number-a))
                dst=gray(p)
                entry=None
                for anchor in choices:
                    af=name(anchor)
                    if af not in cache:
                        im=gray(by_frame[af])
                        cache[af]=(im,features(im))
                    src,pts=cache[af]
                    est=estimate(src,dst,pts)
                    if est is None:continue
                    M,quality=est
                    regs=warp_regions(anchors[af],M)
                    if not regs:continue
                    entry={"source":"camera_motion_propagated","anchor_frame":af,"review_required":True,"registration":quality,"rois":regs}
                    break
                if entry is None:
                    af=name(choices[0])
                    entry={"source":"nearest_anchor_fallback","anchor_frame":af,"review_required":True,"rois":copy_nearest(anchors[af])}
            frames[p.name]=entry
            counts[entry["source"]]+=1
            if (index+1)%100==0: print(f"{seq}: {index+1}/{len(files)}",flush=True)
        output["sequences"][seq]=frames
        output["summary"][seq]={"frames":len(frames),**dict(counts)}
        total+=len(frames)
        print(seq,dict(counts),flush=True)
    assert total==2382
    output["total_frames"]=total
    output["processing_seconds"]=round(time.perf_counter()-started,2)
    temp=OUTPUT.with_suffix(".tmp")
    with temp.open("x") as f:json.dump(output,f,ensure_ascii=False,separators=(",",":"))
    temp.rename(OUTPUT)
    print("Saved",OUTPUT,output["summary"],flush=True)

if __name__=="__main__":main()
