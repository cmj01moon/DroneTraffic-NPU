"""Compare DX-Stream against bench_mot_grid.py on the same 0117 frames.

Run in the DX runtime venv after bench_mot_grid.py. Builds a local copy
of the kit postprocessor with a matching threshold and a box export hook.
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import cv2

from bench_mot_grid import ROOT, MODEL, CONFIG, OUT
from bench_coco26_merge import smart_merge, COCO_VEHICLES
from vision import Detection, rect, crops
from data import annotations, evaluate

sys.path.append("/usr/lib/python3/dist-packages")
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

WORK = Path("outputs/mot_stream_check").resolve()
SEQ = "uav0000117_02622_v"


def build():
    src = Path.home() / "Workspace/dx-all-suite/dx-runtime/dx_stream/dx_stream/custom_library/postprocess_library/yolo26_od/postprocess.cpp"
    code = src.read_text()
    assert "conf_threshold = 0.25f" in code and "for (const auto& box : all_boxes)" in code
    code = code.replace("conf_threshold = 0.25f", f"conf_threshold = {CONFIG.conf}f")
    code = code.replace("for (const auto& box : all_boxes)", """
    static std::ofstream log(std::getenv("MOT_TILE_LOG"));
    log << "tile" << std::endl;
    for (const auto& box : all_boxes)""")
    code = code.replace("dx_add_obj_meta_to_frame(frame_meta, obj_meta);", """
        dx_add_obj_meta_to_frame(frame_meta, obj_meta);
        log << x1 << ' ' << y1 << ' ' << x2 << ' ' << y2 << ' '
            << box.confidence << ' ' << box.class_id << std::endl;""")
    cpp = WORK / "post.cpp"
    cpp.write_text("#include <fstream>\n" + code)
    lib = WORK / "post.so"
    flags = subprocess.check_output(["pkg-config","--cflags","--libs","gstdxstream"],text=True)
    subprocess.run(["g++","-O2","-shared","-fPIC",str(cpp),"-o",str(lib),*flags.split()],check=True)
    return lib


def stream(paths, lib):
    log = WORK / "tiles.txt"
    os.environ["MOT_TILE_LOG"] = str(log)
    h,w = cv2.imread(str(paths[0])).shape[:2]
    tiles = crops("grid",w,h,None,.2)
    tw,th = tiles[0][2:]
    assert tw*3 % 4 == 0
    Gst.init(None)
    pipeline = Gst.parse_launch(
        f"appsrc name=src block=true max-bytes={tw*th*6} format=time "
        f"caps=video/x-raw,format=RGB,width={tw},height={th},framerate=30/1 ! "
        "dxpreprocess preprocess-id=1 keep-ratio=true pad-value=114 resize-width=640 resize-height=640 ! "
        f"queue max-size-buffers=1 ! dxinfer preprocess-id=1 inference-id=1 model-path={MODEL} ! "
        f"queue max-size-buffers=1 ! dxpostprocess inference-id=1 library-file-path={lib} "
        "function-name=PostProcess ! fakesink name=sink sync=false signal-handoffs=true")
    src = pipeline.get_by_name("src")
    done = []
    pipeline.get_by_name("sink").connect("handoff",lambda *args: done.append(perf_counter()))
    bus = pipeline.get_bus()
    pipeline.set_state(Gst.State.PLAYING)
    try:
        for n,path in enumerate([paths[0], *paths]):
            image = cv2.imread(str(path))
            for k,(x,y,X,Y) in enumerate(tiles):
                rgb = cv2.cvtColor(image[y:Y,x:X],cv2.COLOR_BGR2RGB)
                buf = Gst.Buffer.new_wrapped(rgb.tobytes())
                buf.pts = (4*n+k)*Gst.SECOND//30
                buf.duration = Gst.SECOND//30
                if src.emit("push-buffer",buf) != Gst.FlowReturn.OK:
                    raise RuntimeError("appsrc failed")
        src.emit("end-of-stream")
        msg = bus.timed_pop_filtered(30*Gst.SECOND,Gst.MessageType.EOS | Gst.MessageType.ERROR)
        if not msg or msg.type == Gst.MessageType.ERROR:
            raise RuntimeError(msg.parse_error() if msg else "timeout")
    finally:
        pipeline.set_state(Gst.State.NULL)
    assert len(done) == 4*(len(paths)+1)
    return done[-1]-done[3], tiles, log, rect(.25*w,.3*h,.5*w,.4*h)


def main(count):
    WORK.mkdir(exist_ok=True, parents=True)
    paths = sorted((ROOT/"sequences"/SEQ).glob("*.jpg"))[:count]
    gt = annotations(ROOT/"annotations"/(SEQ+".txt"),mot=True)
    with (OUT/SEQ/"frames.csv").open() as f:
        baseline = list(csv.DictReader(f))[:count]
    assert len(paths) == len(baseline) == count
    elapsed, tiles, log, roi = stream(paths,build())
    start = perf_counter()
    batches = []
    for line in log.read_text().splitlines():
        if line == "tile":
            batches.append([])
            continue
        x,y,X,Y,score,cls = map(float,line.split())
        if int(cls) in COCO_VEHICLES and X>x and Y>y:
            k = (len(batches)-1)%4
            dx,dy = tiles[k][:2]
            batches[-1].append(Detection(rect(x+dx,y+dy,X-x,Y-y),score,int(cls),k))
    assert len(batches) == 4*(count+1)
    rows = []
    for i in range(1,count+1):
        ds = smart_merge(sum(batches[4*i:4*i+4],[]),CONFIG.merge_iou,CONFIG.merge_ios)
        rows.append(evaluate(ds,gt.get(i,([],[])),roi))
    total = elapsed + perf_counter()-start
    result = {"frames":count,"sequence":SEQ,"stream_pipeline_fps":count/elapsed,
              "stream_with_merge_eval_fps":count/total,
              "sync_with_merge_eval_fps":count/sum(float(r["seconds"]) for r in baseline)}
    for name,records in [("sync",baseline),("stream",rows)]:
        tp,fp,fn = [sum(int(r[k]) for r in records) for k in ("tp","fp","fn")]
        result[name] = dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn))
    print(result)
    (WORK/"comparison.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    main(100)
