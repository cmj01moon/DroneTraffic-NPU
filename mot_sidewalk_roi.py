"""Per-frame sidewalk ROI adapter for VisDrone MOT; no NPU dependency.

ROI overlap = intersection(vehicle AABB, union of sidewalk polygons) /
              visible vehicle-box area. Candidate, not proven traffic violation.
"""
from pathlib import Path
import json
import math
import numpy as np
import cv2

DEFAULT_ROI = Path("datasets/mot_sidewalk_labeling/mot_sidewalk_rois_refined.json")
FALLBACK_ROI = Path("datasets/mot_sidewalk_labeling/mot_sidewalk_rois_interpolated.json")


class SidewalkROIStore:
    def __init__(self, path=None):
        self.path = Path(path) if path else (DEFAULT_ROI if DEFAULT_ROI.is_file() else FALLBACK_ROI)
        self.data = json.loads(self.path.read_text())
        if self.data.get("coordinate_system") != "normalized_xy_0_1":
            raise ValueError("Expected normalized ROI polygons")
        self.sequences = self.data["sequences"]

    def frame(self, sequence, frame):
        name = f"{int(frame):07d}.jpg" if isinstance(frame, (int, np.integer)) else Path(frame).name
        if name.isdigit():
            name = f"{int(name):07d}.jpg"
        try:
            return self.sequences[sequence][name]
        except KeyError:
            raise KeyError(f"No sidewalk label for {sequence}/{name}; do not substitute a rectangle")

    def mask(self, sequence, frame, width, height):
        entry = self.frame(sequence, frame)
        mask = np.zeros((height, width), np.uint8)
        contours = []
        for roi in entry["rois"]:
            p = np.asarray(roi["polygon"], np.float64)
            if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                raise ValueError(f"Invalid polygon: {sequence}/{frame}/{roi['id']}")
            p = np.rint(p * [width-1, height-1]).astype(np.int32)
            if abs(cv2.contourArea(p)) < 1:
                continue
            # Rasterize separately (union, including concave and overlapping polygons).
            cv2.fillPoly(mask, [p], 1)
            contours.append(p)
        return mask, contours, entry


class SidewalkAssessment:
    def __init__(self, mask, warn=.10, alert=.25, strong=.50):
        if not 0 <= warn <= alert <= strong <= 1:
            raise ValueError("Require 0 <= warn <= alert <= strong <= 1")
        self.mask = mask
        self.integral = cv2.integral(mask, sdepth=cv2.CV_32S)
        self.h, self.w = mask.shape
        self.warn, self.alert, self.strong = warn, alert, strong

    def classify(self, box):
        x,y,X,Y = map(float, box[:4])
        if not all(map(math.isfinite, (x,y,X,Y))) or X <= x or Y <= y:
            raise ValueError(f"Invalid box: {box}")
        # Coordinates describe visible portion of box. Half-open pixel range.
        x,y,X,Y = max(0,math.floor(x)),max(0,math.floor(y)),min(self.w,math.ceil(X)),min(self.h,math.ceil(Y))
        if X <= x or Y <= y:
            return {"overlap":0., "center_on_sidewalk":False, "state":"out_of_frame"}
        t = self.integral
        area = (int(t[Y,X])-int(t[y,X])-int(t[Y,x])+int(t[y,x])) / ((X-x)*(Y-y))
        center = bool(self.mask[(y+Y-1)//2,(x+X-1)//2])
        candidate = area >= self.strong or (area >= self.alert and center)
        state = "candidate" if candidate else ("review" if area >= self.warn else "clear")
        return {"overlap":round(area,6), "center_on_sidewalk":center, "state":state}
