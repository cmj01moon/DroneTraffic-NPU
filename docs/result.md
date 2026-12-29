# 결과 파일과 한계

[발표 자료](https://cmj01moon.github.io/DroneTraffic-NPU/six/)에 나온 수치의 근거와 해석 범위를 정리했다.

## 결과 파일

| 내용 | 파일 |
|---|---|
| 모델별·영상별 검출 성능과 차량 수 오차 | [full.csv](../outputs/mot_fusion/full.csv) |
| 합친 박스, 2,382프레임 | [full_boxes.jsonl](../outputs/mot_fusion/full_boxes.jsonl) |
| OBB 신뢰도 기준 비교, 90프레임 | [pilot_sweep.csv](../outputs/mot_fusion/pilot_sweep.csv) |
| 영상별 밀집도 오차 | [grid_summary.csv](six/grid_summary.csv) |
| 프레임별 3×3 격자 값 | [grid_frames.csv](six/grid_frames.csv) |
| 0305 도로 ROI 시연 | [traffic_0305.mp4](traffic_0305.mp4) |
| 프레임별 인도 다각형 | [mot_sidewalk_rois_refined.json](../datasets/mot_sidewalk_labeling/mot_sidewalk_rois_refined.json) |

## 전체 결과

VisDrone2019-MOT-val의 교통 영상 6개, 2,382프레임 기준이다.

| 방법 | Precision | Recall | F1 | 차량 수 오차 | 칸별 차량 수 오차 |
|---|---:|---:|---:|---:|---:|
| YOLO26m, 2×2 타일 | 0.699 | 0.565 | 0.625 | 6.03대 | 0.87대 |
| YOLO26n-OBB, 전체 화면 | 0.873 | 0.085 | 0.155 | 15.27대 | 1.72대 |
| 두 모델 결합 | 0.713 | 0.622 | 0.664 | 5.00대 | 0.78대 |

향상은 대부분 0305 영상에서 나왔다. OBB 신뢰도 기준을 정할 때 쓰지 않은 영상 3개에서는 F1이 0.668로 같았다.

## 해석할 때 주의할 점

- 검출 지표는 외접 박스 IoU 0.5 기준의 수업용 지표이며 공식 AP가 아니다.
- 점유율은 화면에서 박스가 덮은 비율이다. 실제 도로 면적의 점유율이 아니다.
- 발표 영상은 저장된 추론 결과를 다시 그린 것이다. 실시간 처리 영상이 아니다.
- 도로 ROI는 0305의 1~144프레임에 맞춘 수동 근사다.
- 인도 다각형은 기준 90장을 그린 뒤 보간·보정한 잠정 자료다. 침범 의심 표시는 실제 위반을 뜻하지 않으며, 독립적인 정답으로 정확도를 검증하지 않았다.
- 추적과 방향별 통행량은 표준 추적 지표로 평가하지 않았다.
