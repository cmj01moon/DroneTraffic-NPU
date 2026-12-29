# MOT sidewalk ROI integration (2026-12-29)

## Scope
- VisDrone2019-MOT-val traffic sequences 2–7 only (2,382 frames). Excludes basketball 0000086.
- The existing DET file `datasets/sidewalk_gt.json` is NOT used here.
- `datasets/mot_sidewalk_labeling/mot_sidewalk_rois_refined.json` contains frame-specific normalized polygons. 90 visual anchors are preserved. 521 other frames receive camera-motion residual correction; remaining frames retain original interpolation or nearest reference. All require review.
- Motion estimated on Mac on 643 available sampled images, 637 adjacent pairs, 617 accepted with robust similarity fits. Keyframe leave-one-out development check: 78 anchors; average union ROI IoU 0.6187 -> 0.6320 after selecting refinement only on sequences 0137 and 0182. Selection used the same internal checks, so this is not independent test accuracy. Rapid rotation on 0305 and visibility changes in 0182/0137 remain difficult.
- `refinement_validation.json` contains per-sequence and held-out-frame details. `motion.jsonl` and `refine_motion.py` reproduce the refinement using the previously saved anchors and interpolated JSON.

## Integration
No original teammate scripts were modified or NPU inference rerun.
- `mot_sidewalk_roi.py`: loads exact sequence/frame ROI; union of polygons (concave/multiple supported); calculates visible vehicle-box overlap and center containment.
- `bench_mot_sidewalk.py`: joins MOT cached boxes from Grid or Fusion with these labels and VisDrone vehicle GT boxes.
- `test_mot_sidewalk_roi.py`: tests candidate/review/clear, clipped/out-of-frame, concavity, union, missing frame.
- Thresholds: warning >=10%; candidate if overlap >=50% or overlap >=25% and vehicle center on sidewalk. These are explicit provisional engineering defaults; alter via --warn/--alert/--strong. Because AABB may include road and sidewalk perspective/occlusions can be ambiguous, do not describe candidate as proven violation.

From repo root:

```bash
python3 test_mot_sidewalk_roi.py
python3 -u bench_mot_sidewalk.py --source grid -o outputs/mot_sidewalk_grid_new
python3 -u bench_mot_sidewalk.py --source fusion -o outputs/mot_sidewalk_fusion_new
```

Default ROI prefers refined file, then interpolated. Each run writes frames.csv, candidates.jsonl, summary.csv/.json, and three overlay samples per sequence (disable media via --no-media). Use a NEW output directory. Grid and Fusion cache frame counts must match ROI input unless --allow-partial explicitly chosen.

## Metrics
Proxy TP/FP/FN are IoU>=0.5 matches to MOT vehicle GT boxes classified as candidates using the SAME provisional sidewalk polygon and thresholds. They measure agreement with ROI-derived box proxy labels, NOT independent intrusion accuracy. Counts are detection-box/frame occurrences, not unique vehicles or legal violations. Report actual project vehicle-detection F1 separately. Independent human annotation of confirmed intrusion events remains necessary for true intrusion precision/recall.

For live integration: import SidewalkROIStore and SidewalkAssessment, call store.mask(sequence, frame, w, h), then assessment.classify([x1,y1,x2,y2]) once per detected vehicle. Do not pass arbitrary concave polygons into vision.intersectConvexConvex.
