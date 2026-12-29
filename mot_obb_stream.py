"""Run only missing OBB frames. Build export.so before starting."""
import os
import sys
import subprocess
from pathlib import Path

import cv2
import numpy as np

OUT = Path("outputs/mot_fusion").resolve()
ROOT = Path("datasets/VisDrone2019-MOT-val")
CACHE = Path("outputs/mot_yolo26m_grid")
MODEL = Path.home()/"Workspace/dx-all-suite/workspace/res/models/yolo26n-obb.dxnn"
PILOT = {"0137","0268","0305"}
DTYPE = np.dtype([("pts","<u8"),("rows","<f4",(300,7))])


def select(seq, stage):
    files = sorted((ROOT/"sequences"/seq).glob("*.jpg"))
    if stage == "pilot":
        if seq[6:10] not in PILOT:
            return []
        return [files[i] for i in np.linspace(0,len(files)-1,30).round().astype(int)]
    assert stage == "full"
    return files


def stream(seq, stage):
    import gi
    gi.require_version("Gst","1.0")
    from gi.repository import Gst
    Gst.init(None)
    dest = OUT/seq
    dest.mkdir(exist_ok=True)
    files = [f for f in select(seq,stage) if not (dest/(f.stem+".npy")).exists()]
    if not files:
        return
    from vision import letterbox
    w=h=1024
    raw = dest/"pending.bin"
    os.environ["MOT_OBB_RAW"] = str(raw)
    pipe = Gst.parse_launch(
        f"appsrc name=src block=false max-bytes={w*h*6} format=time "
        f"caps=video/x-raw,format=RGB,width={w},height={h},framerate=30/1,pixel-aspect-ratio=1/1,interlace-mode=progressive ! videoconvert ! video/x-raw,format=RGB ! "
        "dxpreprocess preprocess-id=1 keep-ratio=true pad-value=114 resize-width=1024 resize-height=1024 ! "
        f"queue max-size-buffers=1 ! dxinfer preprocess-id=1 inference-id=1 model-path={MODEL} ! "
        f"queue max-size-buffers=1 ! dxpostprocess inference-id=1 library-file-path={OUT/'export.so'} "
        "function-name=PostProcess ! fakesink sync=false")
    src = pipe.get_by_name("src")
    bus = pipe.get_bus()
    pipe.set_state(Gst.State.PLAYING)
    try:
        import time
        for i,f in enumerate(files):
            deadline = time.monotonic()+15
            while src.get_property("current-level-bytes") >= w*h*6:
                msg = bus.timed_pop_filtered(Gst.SECOND//10,Gst.MessageType.ERROR)
                if msg:
                    raise RuntimeError(msg.parse_error())
                if time.monotonic()>deadline:
                    raise RuntimeError(("stalled",i))
            image = cv2.imread(str(f))
            image,_ = letterbox(image)
            buf = Gst.Buffer.new_allocate(None,image.nbytes,None)
            buf.fill(0,image.tobytes())
            buf.pts = i*Gst.SECOND//30
            buf.duration = Gst.SECOND//30
            if src.emit("push-buffer",buf) != Gst.FlowReturn.OK:
                raise RuntimeError(f)
        src.emit("end-of-stream")
        msg = bus.timed_pop_filtered(30*Gst.SECOND,Gst.MessageType.ERROR|Gst.MessageType.EOS)
        if not msg or msg.type == Gst.MessageType.ERROR:
            raise RuntimeError(msg.parse_error() if msg else "timeout")
    finally:
        pipe.set_state(Gst.State.NULL)
    records = np.fromfile(raw,dtype=DTYPE)
    assert len(records)==len(files), len(records)
    for i,(pts,rows) in enumerate(records):
        assert int(pts)==i*Gst.SECOND//30, (pts,i)
        assert np.isfinite(rows).all() and rows[:,4].min()>=0 and rows[:,4].max()<=1.001
        np.save(dest/(files[i].stem+".npy"),rows)
    print(seq,len(files),"new frames",flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    if len(sys.argv)==3:
        stream(sys.argv[2],stage)
    else:
        for p in sorted(CACHE.glob("uav*")):
            if select(p.name,stage):
                subprocess.run([sys.executable,__file__,stage,p.name],check=True,timeout=360)
