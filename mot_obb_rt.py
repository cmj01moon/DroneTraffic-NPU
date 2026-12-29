"""Single-pass OBB with CPU letterboxing and DX-RT, no RGA or GStreamer."""
import csv
import sys
import cv2
import numpy as np
from mot_obb_stream import CACHE, MODEL, OUT, select
from vision import load_engine, letterbox, decode


def main(stage):
    if stage not in ('pilot','full'):
        raise ValueError(stage)
    if stage == 'full':
        with (OUT/'pilot_sweep.csv').open() as f:
            scores = {r['method']:float(r['grid_mae']) for r in csv.DictReader(f)
                      if r['sequence']=='all' and r['frames']=='90'}
        if scores['fusion_0.45'] >= scores['26m']:
            raise SystemExit('No improvement on pilot')
    cv2.setNumThreads(2)
    engine = load_engine(MODEL)
    for seq in sorted(CACHE.glob('uav*')):
        paths = select(seq.name,stage)
        if not paths:
            continue
        dest = OUT/seq.name
        dest.mkdir(exist_ok=True, parents=True)
        n = 0
        for path in paths:
            out = dest/(path.stem+'.npy')
            if out.exists():
                continue
            img = cv2.imread(str(path))
            h,w = img.shape[:2]
            data, transform = letterbox(img)
            raw = engine.run([data])
            decode(raw,transform,(0,0,w,h),0,.05)
            temp = out.with_suffix('.tmp.npy')
            np.save(temp,np.asarray(raw[0]).reshape(300,7))
            temp.replace(out)
            n += 1
            if n%200 == 0:
                print(seq.name,n)
        print(seq.name,n,'new frames')


if __name__ == '__main__':
    main(sys.argv[1])
