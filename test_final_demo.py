import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import final_demo
from vision import Detection, rect

SAMPLE = Path("sample/0305")


class TileModel:
    """COCO output: a car around the bright object in the 640x640 input."""
    def __init__(self, path): pass
    def get_input_tensors_info(self):
        return [dict(name="images", shape=[1, 640, 640, 3], dtype=np.uint8)]
    def get_output_tensors_info(self):
        return []
    def run(self, inputs):
        rows = np.zeros((1, 300, 6), np.float32)
        x, y, w, h = cv2.boundingRect((inputs[0][:, :, 0] > 230).astype("uint8"))
        if w and h:
            rows[0, 0] = [x, y, x+w, y+h, .8, 2]
        return [rows]


class WholeModel(TileModel):
    """DOTA output at 1024x1024."""
    def get_input_tensors_info(self):
        return [dict(name="images", shape=[1, 1024, 1024, 3], dtype=np.uint8)]
    def run(self, inputs):
        rows = np.zeros((1, 300, 7), np.float32)
        x, y, w, h = cv2.boundingRect((inputs[0][:, :, 0] > 230).astype("uint8"))
        if w and h:
            rows[0, 0] = [x+w/2, y+h/2, w, h, .9, 10, 0]
        return [rows]


class FinalDemo(unittest.TestCase):
    def test_density(self):
        counts, cover, _ = final_demo.density([rect(300, 0, 40, 180)]*2, 960, 540)
        self.assertEqual(counts.tolist(), [0, 2, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(cover[:3], [6.25, 6.25, 0])
        self.assertEqual(final_demo.density([], 960, 540)[1].sum(), 0)

    def test_fusion_thresholds_and_overlap(self):
        box = lambda x, s: Detection(rect(x, 0, 20, 20), s, 2, 3)
        kept = final_demo.fuse([box(0, .3), box(100, .2)], [box(1, .9), box(200, .4), box(300, .5)])
        self.assertEqual([round(d.score, 1) for d in kept], [.9, .5])

    def test_replay_matches_published_fusion(self):
        with TemporaryDirectory() as folder:
            result = final_demo.main(["--replay", "--limit", "3", "-o", folder])
            rows = list(csv.DictReader((Path(folder)/"frames.csv").open()))
            self.assertTrue((Path(folder)/"result.avi").stat().st_size)
        saved = [json.loads(x) for x in (SAMPLE/"boxes.jsonl").read_text().splitlines()]
        self.assertEqual([int(r["pred"]) for r in rows], [sum(r["fusion"]) for r in saved[:3]])
        self.assertEqual([int(r["truth"]) for r in rows], [sum(r["gt"]) for r in saved[:3]])
        self.assertNotIn("fps", result)

    def test_live_path_with_fixture_models(self):
        def engine(path):
            return TileModel(path) if "26m" in path else WholeModel(path)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"images").mkdir()
            image = np.zeros((540, 960, 3), np.uint8)
            image[50:90, 60:130] = 255
            cv2.imwrite(str(root/"images/0000001.jpg"), image)
            (root/"annotations.txt").write_text("1,1,60,50,70,40,1,4,0,0\n")
            (root/"boxes.jsonl").write_text(json.dumps(
                dict(frame=1, xyxy_score_source=[[60, 50, 130, 90, .9, "obb"]]))+"\n")
            for name in ("yolo26m.dxnn", "yolo26n-obb.dxnn"):
                (root/name).touch()
            with patch.dict("sys.modules", dx_engine=SimpleNamespace(InferenceEngine=engine)):
                result = final_demo.main(["-i", folder, "-o", str(root/"out"),
                                          "--model-m", str(root/"yolo26m.dxnn"),
                                          "--model-obb", str(root/"yolo26n-obb.dxnn")])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 0))
        self.assertGreater(result["fps"], 0)

    def test_missing_model_message(self):
        with self.assertRaisesRegex(SystemExit, "Missing yolo26m.dxnn"):
            final_demo.main(["--model-m", "missing.dxnn", "--model-obb", "missing.dxnn"])


if __name__ == "__main__":
    unittest.main()
