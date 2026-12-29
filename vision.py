"""DEEPX YOLO26n-OBB, tiled inference and convex geometry."""
from dataclasses import dataclass
import math
from time import perf_counter as clock
import cv2
import numpy as np

SIZE = 1024
DOTA_VEHICLES = {9, 10}
VIS_VEHICLES = {4, 5, 6, 9}


def rect(x, y, w, h):
    return np.float32([[x, y], [x+w, y], [x+w, y+h], [x, y+h]])


def aabb(poly):
    return rect(*poly.min(axis=0), *np.ptp(poly, axis=0))


def intersection(p, q):
    return max(0., cv2.intersectConvexConvex(p, q)[0])


def fraction(p, q):
    return min(1., intersection(p, q) / max(1e-6, cv2.contourArea(p)))


def iou(p, q):
    overlap = intersection(p, q)
    return min(1., overlap / max(1e-6, cv2.contourArea(p) + cv2.contourArea(q) - overlap))


@dataclass
class Detection:
    poly: np.ndarray
    score: float
    cls: int
    tile: int = 0

    @property
    def center(self):
        return self.poly.mean(axis=0)


def crops(mode, w, h, roi, overlap):
    whole = (0, 0, w, h)
    if mode == "baseline":
        return [whole]
    if mode == "roi":
        x, y = roi.min(axis=0)
        X, Y = roi.max(axis=0)
        dx, dy = (X-x)*0.15, (Y-y)*0.15
        return [whole, (max(0, int(x-dx)), max(0, int(y-dy)),
                        min(w, math.ceil(X+dx)), min(h, math.ceil(Y+dy)))]
    # Overlap is the shared width divided by the tile width.
    tw, th = math.ceil(w/(2-overlap)), math.ceil(h/(2-overlap))
    return [(x, y, x+tw, y+th) for y in (0, h-th) for x in (0, w-tw)]


def letterbox(image):
    h, w = image.shape[:2]
    s = SIZE / max(h, w)
    nw, nh = max(1, round(w*s)), max(1, round(h*s))
    x, y = (SIZE-nw)//2, (SIZE-nh)//2
    # The model declares NHWC; DX-RT's run([image]) receives one HWC buffer.
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if (nw, nh) != (w, h):
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    data = cv2.copyMakeBorder(rgb, y, SIZE-nh-y, x, SIZE-nw-x,
                              cv2.BORDER_CONSTANT, value=(114,114,114))
    return data, (s, x, y)


def decode(raw, transform, crop, tile, threshold):
    if len(raw) != 1:
        raise ValueError("Expected one decoded OBB output. Check parse_model -v.")
    data = np.asarray(raw[0])
    if data.shape not in ((1,300,7), (300,7), (2100,), (1,2100)) or data.dtype.kind != "f":
        raise ValueError(f"Expected float [1,300,7], received {data.shape} {data.dtype}")
    rows = data.reshape(300, 7)
    if not np.isfinite(rows).all() or rows[:,4].min() < 0 or rows[:,4].max() > 1.001:
        raise ValueError("Wrong OBB tensor format. Check score range, model and CPU task.")
    found = []
    for row in rows[rows[:,4] >= threshold]:
        if row[5] not in DOTA_VEHICLES or min(row[2],row[3]) <= 0:
            continue
        box = restore_example(row, transform, crop, threshold)
        poly = cv2.boxPoints(((box["cx"],box["cy"]), (box["width"],box["height"]),
                             box["degrees"]))
        found.append(Detection(poly, float(row[4]), int(row[5]), tile))
    return found


def merge(dets, threshold=.4):
    """Class-agnostic rotated NMS across different crops only."""
    kept = []
    for d in sorted(dets, key=lambda item: -item.score):
        x,y,w,h = cv2.boundingRect(d.poly)
        if any(d.tile != other.tile and x < X+W and X < x+w and y < Y+H and Y < y+h
               and iou(d.poly, other.poly) >= threshold for other,X,Y,W,H in kept):
            continue
        kept.append((d,x,y,w,h))
    return [k[0] for k in kept]


def load_engine(path):
    from dx_engine import InferenceEngine
    engine = InferenceEngine(str(path))
    for name in ("get_input_tensors_info", "get_output_tensors_info"):
        if hasattr(engine, name):
            info = getattr(engine, name)()
            print(name, info)
            if name.startswith("get_input") and (len(info)!=1 or
                    list(info[0]["shape"]) not in ([1,SIZE,SIZE,3], [SIZE,SIZE,3]) or
                    str(info[0]["dtype"]).lower() not in ("uint8","<class 'numpy.uint8'>","uint8_t","|u1")):
                raise ValueError("Need one NHWC 1024x1024 RGB uint8 tensor")
    if hasattr(engine,"get_input_size") and engine.get_input_size()!=SIZE*SIZE*3:
        raise ValueError("Unexpected model input size")
    return engine


def restore_example(row,transform,crop,threshold):
    s,px,py = transform
    x,y,w,h,score,cls,angle = row.tolist()
    x0,y0,x1,y1 = crop
    cx = x0 + min(max((x-px)/s, 0.), x1-x0-1)
    cy = y0 + min(max((y-py)/s, 0.), y1-y0-1)
    # OBB is unchanged by swapping axes and rotating by a quarter turn.
    angle %= math.pi
    swapped = angle >= math.pi/2
    if swapped:
        w,h = h,w
        angle -= math.pi/2
    return dict(cx=cx,cy=cy,width=w/s,height=h/s,degrees=math.degrees(angle),
                swapped=swapped,vehicle=cls in DOTA_VEHICLES,above_threshold=score>=threshold)


def infer(engine, image, mode, roi, args, trace=False):
    h,w = image.shape[:2]
    tiles = crops(mode,w,h,roi,args.overlap)
    dets = []
    pre = run = post = 0.
    samples = []
    for i, crop in enumerate(tiles):
        x,y,X,Y = crop
        t = clock()
        data, transform = letterbox(image[y:Y,x:X])
        t1 = clock()
        raw = engine.run([data])
        t2 = clock()
        batch = decode(raw, transform, crop, i, args.conf)
        dets.extend(batch)
        pre += t1-t
        run += t2-t1
        post += clock()-t2
        if trace:
            arr = np.asarray(raw[0])
            rows = arr.reshape(-1,7)
            ids = np.where(np.isin(rows[:,5], list(DOTA_VEHICLES)))[0]
            best = ids[np.argmax(rows[ids,4])] if len(ids) else np.argmax(rows[:,4])
            samples.append(dict(input_shape=list(data.shape),input_dtype=str(data.dtype),
                                contiguous=data.flags.c_contiguous,crop=crop,scale_pad=transform,shape=list(arr.shape),
                                dtype=str(arr.dtype),score_range=[float(rows[:,4].min()),float(rows[:,4].max())],
                                raw=rows[best].tolist(),kept_before_merge=len(batch),
                                restored=restore_example(rows[best],transform,crop,args.conf)))
    t = clock()
    result = merge(dets,args.nms) if len(tiles)>1 else dets
    post += clock()-t
    return result, dict(calls=len(tiles),pre_ms=pre*1000,engine_ms=run*1000,
                        decode_merge_ms=post*1000), samples
