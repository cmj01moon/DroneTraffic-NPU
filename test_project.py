"""Offline tests with a controlled tensor fixture. No hardware, model or network."""
import contextlib
import io
import json
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np

from vision import Detection, rect, decode, infer, letterbox, restore_example, load_engine
from data import annotations, evaluate
from traffic import Tracker, cells, stats
from main import main, options, run, MODES


class Fixture:
    """Simulate the decoded output of a single bright synthetic object."""
    def run(self, inputs):
        frame = inputs[0]
        assert frame.shape==(1024,1024,3) and frame.flags.c_contiguous and frame.dtype==np.uint8
        rows = np.zeros((1,300,7),np.float32)
        x,y,w,h = cv2.boundingRect((frame[:,:,0]>230).astype("uint8"))
        if w and h:
            rows[0,0] = [x+w/2,y+h/2,w,h,.91,10,0]
        return [rows]


def car(x,y):
    return Detection(rect(x-10,y-10,20,20),.9,9)


class Project(unittest.TestCase):
    def test_model_metadata_and_hwc(self):
        from types import SimpleNamespace
        class Runtime(Fixture):
            def get_input_tensors_info(self):
                return [dict(name="images",shape=[1,1024,1024,3],dtype=np.uint8)]
            def get_output_tensors_info(self):
                return [dict(name="output0",shape=[1,300,7],dtype=np.float32)]
        with patch.dict("sys.modules", {"dx_engine":SimpleNamespace(InferenceEngine=lambda p: Runtime())}):
            engine = load_engine("sample.dxnn")
        data,transform = letterbox(np.full((1196,1164,3),[16,27,42],np.uint8))
        self.assertEqual(transform,(1024/1196,13,0))
        self.assertEqual(data[0,12].tolist(),[114]*3)
        self.assertEqual(data[0,13].tolist(),[42,27,16])
        self.assertEqual(data[0,-14].tolist(),[114]*3)
        self.assertEqual(engine.run([data])[0].shape,(1,300,7))
        values = np.array([135.07,464.26,19.383,64.232,.94251,9,.39412])
        info = restore_example(values,transform,(0,0,1164,1196),.3)
        np.testing.assert_allclose([info[k] for k in ("cx","cy","width","height","degrees")],
                                   [142.6,542.2,22.6,75.0,22.6],atol=.06)

    def test_clip_swap_and_offset(self):
        row = np.array([0.,400.,30.,60.,.7,10,-np.pi/6])
        box = restore_example(row,(2,40,0),(100,200,180,300),.3)
        self.assertTrue(box["swapped"])
        np.testing.assert_allclose([box[k] for k in ("cx","cy","width","height","degrees")],
                                   [100,299,30,15,60])
        raw = np.zeros((1,300,7),np.float32)
        raw[0,0] = row
        d = decode([raw],(2,40,0),(100,200,180,300),3,.3)
        np.testing.assert_allclose(d[0].center,[100,299],atol=.001)

    def test_vis(self):
        with TemporaryDirectory() as temp:
            txt = Path(temp)/"gt.txt"
            for mot in (False,True):
                prefix = "1,5," if mot else ""
                txt.write_text("".join(prefix+f"{30*i},0,20,20,1,{i},0,0\n" for i in range(12))
                               +prefix+"410,0,20,20,0,4,0,0\n")
                gt = annotations(txt,mot)[int(mot)]
                self.assertEqual([p[0,0] for p in gt[0]], [120,150,180,270])
                result = evaluate([car(130,10),car(130,10),car(420,10)],gt,rect(100,0,100,50))
                self.assertEqual((result["tp"],result["fp"],result["fn"]),(1,1,3))

    def test_rotate_and_filter(self):
        raw = np.zeros((1,300,7),np.float32)
        raw[0,:3] = [[200,300,80,20,.9,9,np.pi/4],[1,1,2,2,.8,0,0],[2,2,1,1,.1,10,0]]
        ds = decode([raw],(2,0,100),(30,40,542,452),0,.3)
        self.assertEqual(len(ds),1)
        np.testing.assert_allclose(ds[0].center,[130,140],atol=.001)
        ratios,_ = stats(ds,rect(112,150,9,9),.1)
        self.assertLess(ratios[0][0],ratios[0][1])
        with self.assertRaises(ValueError):
            decode([np.zeros(6)],(),(),0,.3)

    def test_grid_and_roi(self):
        img = np.zeros((300,500,3),np.uint8)
        img[142:158,242:258] = 255
        roi = rect(150,60,200,180)
        args = options(["-i","test"])
        for mode,calls in zip(MODES,[1,4,2]):
            ds,times,_ = infer(Fixture(),img,mode,roi,args)
            self.assertEqual(times["calls"],calls)
            self.assertEqual(len(ds),1)
            np.testing.assert_allclose(ds[0].center,[250,150],atol=1)
            self.assertEqual(stats(ds,roi,.3)[1],[1,1])
        self.assertEqual(cells([[0,0],[499,299]],500,300,2).tolist(),[[1,0],[0,1]])

    def test_finite_line(self):
        tracker = Tracker(np.float32([[20,50],[90,50]]))
        for y in (40,48,50,55,60,50,40):
            tracker.update([car(42,y),car(70,100-y),car(110,y)])
        self.assertEqual(tracker.count,[1,1])

    @unittest.skipUnless(Path("datasets/demo.txt").exists(),"Run python3 data.py det to test real input")
    def test_det_download_and_cli(self):
        root = Path("datasets/VisDrone2019-DET-val")
        image = Path(Path("datasets/demo.txt").read_text().strip())
        self.assertEqual(len(list((root/"images").glob("*.jpg"))),548)
        with TemporaryDirectory() as temp, patch("main.load_engine",return_value=Fixture()), contextlib.redirect_stdout(io.StringIO()):
            model = Path(temp)/"fixture.dxnn"
            model.touch()
            main(["-i",str(image),"-m",str(model),"--mode","compare","--det-gt",
                  str(root/"annotations"),"-o",temp])
            self.assertTrue((Path(temp)/"comparison.jpg").is_file())
            self.assertEqual(len((Path(temp)/"comparison.csv").read_text().splitlines()),4)
            self.assertGreater(json.loads((Path(temp)/"grid/summary.json").read_text())["gt"],0)

    def test_outputs(self):
        with TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            seq = root/"seq"
            seq.mkdir()
            for i,y in enumerate([70,76,80,86,90],1):
                frame = np.zeros((160,240,3),np.uint8)
                frame[y-8:y+8,65:81] = 255
                self.assertTrue(cv2.imwrite(str(seq/f"{i:04}.png"),frame))
            for task in ("intrusion","density","tracking"):
                for mode in MODES:
                    args = options(["-i",str(seq),"-o",str(root/task),"--task",task,"--mode",mode])
                    s = run(Fixture(),args,mode)
                    self.assertEqual(s["frames"],5)
                    self.assertEqual(s["mean_vehicles"],1)
                    self.assertEqual(s["positive"],int(task=="tracking"))
                    self.assertTrue((root/task/mode/"result.avi").stat().st_size>0)
                    self.assertEqual(len((root/task/mode/"objects.jsonl").read_text().splitlines()),5)


if __name__=="__main__":
    unittest.main()
