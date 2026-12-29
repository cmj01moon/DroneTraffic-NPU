# DroneTraffic-NPU

[![CPU checks](https://github.com/cmj01moon/DroneTraffic-NPU/actions/workflows/tests.yml/badge.svg)](https://github.com/cmj01moon/DroneTraffic-NPU/actions/workflows/tests.yml)

**[발표 자료 열기 (13조)](https://cmj01moon.github.io/DroneTraffic-NPU/six/)** · [실험 과정과 모델 선택](#실험-과정과-모델-선택) · [추가 실험 코드 설명](#6-추가-실험-코드)

드론 영상에서 차량을 검출해 화면을 3×3으로 나눈 칸별 차량 수와 점유율을 보여주는 프로젝트다. DEEPX DX-M1 NPU에서 성격이 다른 두 모델을 실행하고 결과를 합친다. 비스듬히 찍은 장면은 YOLO26m이, 위에서 내려다본 장면은 YOLO26n-OBB가 보완한다.

| YOLO26m: 6대 | YOLO26n-OBB: 28대 | 결합: 29대 |
|:---:|:---:|:---:|
| ![YOLO26m이 찾은 차량 6대](docs/six/assets/pipe_m.jpg) | ![YOLO26n-OBB가 찾은 차량 28대](docs/six/assets/pipe_obb.jpg) | ![두 모델을 합쳐 찾은 차량 29대](docs/six/assets/pipe_fused.jpg) |

위에서 내려다본 0305 영상의 첫 프레임이며 정답은 29대다. 결합 효과가 가장 큰 영상의 예시로, 대수가 같아도 모든 박스가 정확하다는 뜻은 아니다.

**처리 순서:** 드론 영상 → YOLO26m(2×2 타일)과 YOLO26n-OBB(전체 화면) → 겹치는 박스 정리 → 3×3 밀집도 계산 → 결과 영상

![키트에서 실행한 결과 화면. 초록 박스는 검출한 차량, 노란 선은 3×3 격자다.](docs/final_preview.jpg)

키트에서 `bash kit.sh final`을 실행한 화면이다. P는 예측, GT는 정답의 차량 수와 점유율이다.

| 교통 영상 6개, 2,382프레임 | YOLO26m | 결합 |
|---|---:|---:|
| 검출 F1 | 0.625 | **0.664** |
| 칸별 차량 수 오차 | 0.87대 | **0.78대** |
| 프레임당 처리 시간 | **297ms** | 364ms |

지정 영역 침범, 방향별 통행량, 인도 침범 의심 표시도 실험했지만 정확도를 검증하지 않아 주요 결과에는 넣지 않았다. 모델과 강의자료, 원본 데이터 전체는 저장소에 포함하지 않는다.

## 바로 실행하기

DEEPX 교육키트에서 다음 명령으로 발표한 앙상블(YOLO26m 2×2 타일 + YOLO26n-OBB)을 실행한다. 데이터는 따로 받지 않아도 된다.

```bash
git clone https://github.com/cmj01moon/DroneTraffic-NPU.git
cd DroneTraffic-NPU
bash kit.sh final
```

결과는 `outputs/final/`에 저장된다. `result.avi`는 차량 박스와 3×3 밀집도를 그린 영상, `preview.jpg`는 첫 장면, `summary.json`은 정확도와 처리 속도다. `summary.json`의 `saved_result`는 같은 60프레임에서 미리 저장한 결과이므로 실행 결과와 비교할 수 있다.

두 모델은 `~/Workspace/dx-all-suite/workspace/res/models/`에서 찾는다. 다른 위치에 있으면 경로를 지정한다.

```bash
MODEL_M=/경로/yolo26m.dxnn MODEL=/경로/yolo26n-obb.dxnn bash kit.sh final
```

NPU나 모델이 없으면 저장된 추론 결과로 같은 영상을 만든다. Python과 NumPy, OpenCV만 필요하며 처리 속도는 측정하지 않는다.

```bash
bash kit.sh final --replay
```

시연 영상은 VisDrone2019-MOT-val `uav0000305_00000_v`의 앞 60프레임이다. 앙상블 효과가 가장 컸던 영상이므로 전체 성능을 대표하지 않는다. 전체 결과와 한계는 [결과 정리](docs/result.md)에 있다.

## 사용한 데이터셋

평가에는 드론으로 촬영한 공개 데이터셋 [VisDrone2019](https://github.com/VisDrone/VisDrone-Dataset)의 검증(val) 세트 두 가지를 사용했다. 이 데이터로 모델을 새로 학습하지 않고, 이미 학습된 모델을 평가했다.

| 데이터셋 | 구성 | 사용한 곳 |
|---|---|---|
| VisDrone2019-DET-val | 낱장 사진 548장 | 모델과 추론 방식 비교. YOLO26m 설정은 30장으로 정하고 나머지 518장으로 평가 |
| VisDrone2019-MOT-val | 연속 프레임 영상 7개 중 교통 영상 6개, 2,382프레임 | 앙상블 검출과 밀집도 평가, 발표 영상, 인도 ROI 실험 |

MOT-val에서 농구장 영상 `uav0000086_00000_v`는 제외했다. 사용한 영상은 다음과 같다.

| 영상 | 프레임 | 해상도 | 정답 차량 박스 |
|---|---:|---:|---:|
| `uav0000117_02622_v` | 349 | 2720×1530 | 5,505 |
| `uav0000137_00458_v` | 233 | 2688×1512 | 7,060 |
| `uav0000182_00000_v` | 363 | 1344×756 | 8,177 |
| `uav0000268_05773_v` | 978 | 3840×2160 | 11,084 |
| `uav0000305_00000_v` | 184 | 1904×1071 | 4,500 |
| `uav0000339_00001_v` | 275 | 1904×1071 | 3,960 |
| 합계 | 2,382 | | 40,286 |

정답 박스는 프레임마다 센 값이므로 서로 다른 차량의 대수가 아니다. VisDrone의 car, van, truck, bus를 모두 차량 하나로 묶어 평가했다.

- **모델의 학습 데이터:** YOLO26m은 일반 사진 데이터셋 COCO, YOLO26n-OBB는 항공 사진 데이터셋 DOTA로 학습된 모델이다.
- **직접 만든 데이터:** 인도 영역은 MOT 영상의 기준 프레임 90장에 표시한 뒤 나머지 프레임에 보간·보정했다. VisDrone이 제공하는 정답이 아니다.
- **저장소에 포함한 데이터:** 0305 영상의 앞 60프레임과 정답, 인도 영역 좌표다. 전체 데이터는 [2장](#2-첫-실행과-2분-시연)과 [3장](#3-visdrone-mot-통행량)의 방법으로 받는다.

### 데이터셋 출처

영상과 정답은 [VisDrone 공식 저장소](https://github.com/VisDrone/VisDrone-Dataset)에서 배포하는 자료다. 공식 저장소가 안내하는 논문은 다음과 같다.

```bibtex
@article{zhu2021detection,
  title={Detection and tracking meet drones challenge},
  author={Zhu, Pengfei and Wen, Longyin and Du, Dawei and Bian, Xiao and Fan, Heng and Hu, Qinghua and Ling, Haibin},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume={44},
  number={11},
  pages={7380--7399},
  year={2021},
  publisher={IEEE}
}
```

## 실험 과정과 모델 선택

YOLO26m은 비스듬히 찍은 영상에서, YOLO26n-OBB는 위에서 수직으로 내려다본 영상에서 더 잘 검출했다. 두 모델의 강점이 달라 결과를 합쳤다.

### 1단계. 기본 모델과 추론 방식

DET-val 518장에서 비교했다.

| 모델과 입력 방식 | Precision | Recall | F1 | FPS |
|---|---:|---:|---:|---:|
| YOLO26n, 전체 화면 | 0.630 | 0.381 | 0.475 | 13.4 |
| YOLO26m, 전체 화면 | 0.728 | 0.525 | 0.610 | 11.9 |
| **YOLO26m, 2×2 타일** | 0.752 | 0.610 | **0.674** | 3.4 |

화면을 나누면 작은 차량이 모델 입력에서 더 크게 보여 누락이 줄었다. 추론이 4회로 늘어 속도는 느려졌지만, F1이 가장 높은 이 조합을 기본 검출기로 골랐다.

### 2단계. OBB 모델 크기

DET-val 548장을 전체 화면으로 한 번씩 추론했다.

| 모델 | Precision | Recall | F1 | FPS |
|---|---:|---:|---:|---:|
| **YOLO26n-OBB** | 0.423 | 0.116 | **0.182** | **11.2** |
| YOLO26s-OBB | 0.634 | 0.069 | 0.124 | 10.4 |
| YOLO26m-OBB | 0.698 | 0.076 | 0.137 | 8.6 |

가장 작은 n의 F1과 속도가 모두 높았다. 단독으로는 놓치는 차량이 많아 보조 모델로만 썼다. 1단계와는 사진 수, 신뢰도 기준, FPS 측정 범위가 달라 두 표를 직접 비교할 수 없다.

### 3단계. 촬영 시점별 차이

MOT-val 영상 6개의 F1이다. 시점은 각 영상의 첫 장면을 보고 구분했다.

| 영상 | 촬영 시점 | YOLO26m | YOLO26n-OBB | 결합 |
|---|---|---:|---:|---:|
| 0117 | 사선, 야간 | **0.686** | 0.000 | 0.686 |
| 0137 | 사선 | **0.814** | 0.010 | 0.811 |
| 0182 | 사선 | **0.641** | 0.000 | 0.641 |
| 0268 | 사선, 먼 도로 | **0.440** | 0.004 | 0.439 |
| 0339 | 사선 | **0.703** | 0.000 | 0.702 |
| 0305 | 수직(top-down) | 0.405 | **0.815** | 0.814 |
| 전체 | | 0.625 | 0.155 | **0.664** |

사선 영상에서는 YOLO26m이, 수직 영상에서는 OBB가 크게 앞섰다. YOLO26m은 일반 사진인 COCO, OBB는 항공 사진인 DOTA로 학습했기 때문으로 해석한다. 결합하면 영상마다 더 잘한 모델과 거의 같은 F1이 나왔다.

### 4단계. 결합 기준

두 모델의 박스가 IoU 0.4 이상 겹치면 신뢰도가 높은 박스만 남긴다. 한 모델만 찾은 차량은 그대로 둔다. OBB의 신뢰도 기준은 0137, 0268, 0305에서 뽑은 90프레임으로 정했다.

| OBB 신뢰도 기준 | Precision | Recall | F1 | 칸별 차량 수 오차 |
|---|---:|---:|---:|---:|
| 결합 안 함 | 0.820 | 0.515 | 0.633 | 1.11대 |
| 0.05 | 0.558 | 0.738 | 0.636 | 1.56대 |
| 0.25 | 0.787 | 0.730 | 0.758 | 0.77대 |
| **0.45** | 0.844 | 0.714 | **0.773** | **0.69대** |
| 0.50 | 0.847 | 0.705 | 0.769 | 0.70대 |

기준이 낮으면 오검출이 늘었다. F1이 가장 높고 칸별 오차가 가장 작은 0.45를 골랐다. 0.05부터 0.50까지의 전체 결과는 [pilot_sweep.csv](outputs/mot_fusion/pilot_sweep.csv)에 있다.

### 결과와 한계

- 전체 F1은 0.625에서 0.664로 올랐고, 프레임당 처리 시간은 297ms에서 364ms로 약 23% 늘었다.
- 향상은 거의 전부 0305에서 나왔다. 수직 영상이 하나뿐이므로 다른 수직 영상에서도 같은 효과가 나는지는 확인하지 못했다.
- 신뢰도 기준을 정할 때 쓰지 않은 0117, 0182, 0339에서는 결합해도 F1이 0.668로 같았다.
- 3단계의 OBB 수치는 신뢰도 기준 0.45의 결과다. 영상별 전체 수치는 [full.csv](outputs/mot_fusion/full.csv)에 있다.

## 1. 키트에서 처음 실행하기

강의 기준은 Orange Pi 5 Plus, Ubuntu Jammy, DX-M1, DX-All-Suite 2.3.0과 DX-RT 3.3.0이다. 미리 설치된 교육키트에서 Bash와 DX-Runtime의 Python, NumPy, OpenCV, dx_engine을 사용한다. 아래 명령은 프로젝트 루트에서 실행한다.

```bash
git clone https://github.com/cmj01moon/DroneTraffic-NPU.git
cd DroneTraffic-NPU
export DX_ALL_SUITE="$HOME/Workspace/dx-all-suite"
source "$DX_ALL_SUITE/dx-runtime/venv-dx-runtime/bin/activate"
bash kit.sh check
bash kit.sh dota
```

이미 clone했다면 기존 저장소에서 `git pull --ff-only`를 실행하고 위의 export부터 진행한다. ZIP만 받았다면 Git 명령 대신 다음을 실행하고 위의 export부터 진행한다.

```bash
wget -O traffic.zip https://github.com/cmj01moon/DroneTraffic-NPU/archive/refs/heads/main.zip
unzip traffic.zip
cd DroneTraffic-NPU-main
```

### 첫 결과 확인

`check`는 NPU 상태, 가상환경, 모델 경로를 출력한다. `dota`는 추가 다운로드 없이 키트의 P0284.png를 전체 이미지 1회 방식으로 처리한다. 워밍업은 별도다. 결과는 `outputs/dota/baseline/P0284.jpg`, `raw.json`, `summary.json`에 남는다. 명령 실행 시 처음 표시하는 Course reference는 비교용이다. 실제 값은 마지막 JSON에서 확인한다.

| 항목 | 16번 실습의 참고값 |
|---|---|
| 원본 가로 × 세로 | 1164 × 1196 |
| scale, 왼쪽·위쪽 여백 | 0.856187, 13, 0 |
| mean_vehicles / mean_large / mean_small | 46 / 34 / 12 |
| 최고점 차량 중심, 폭·높이, 각도 | (142.6, 542.2), 22.6 × 75.0, 22.6° |

해당 값은 동일 모델·사진·confidence 0.3을 사용한 강의 출력이다. 결과가 다르면 모델 경로와 `raw.json`의 입력, scale_pad, raw, restored를 확인한다. VisDrone에 위 개수 기준을 적용하지 않는다.

### 설치 위치가 다른 경우

- 스크립트는 지정한 `MODEL`을 우선한다. 없으면 Notebook의 `~/Workspace/dx-app-examples/assets/models/yolo26n-obb.dxnn`, DX-APP의 `$DX_ALL_SUITE/dx-runtime/dx_app/assets/models/yolo26n-obb.dxnn` 순으로 찾는다. 둘 다 없으면 `DX_ROOT`(기본 홈) 아래에서 알려진 파일명을 검색한다.
- `DX_EXAMPLES`로 Notebook 디렉터리, `DOTA_SAMPLE`로 사진 경로를 지정할 수 있다. 사진 기본값은 `$DX_ALL_SUITE/dx-runtime/dx_app/sample/dota8_test/P0284.png`이다. 가상환경이 활성화되지 않았을 때 kit.sh는 기본 실습 venv의 Python을 우선 사용한다. data.py를 직접 실행하기 전에는 위 source 명령을 사용한다.
- 강의 파일이 없으면 [DEEPX DX-APP](https://github.com/DEEPX-AI/dx_app/blob/main/MODELS.md)에서 설치 SDK에 호환되는 YOLO26-n-obb를 확인한다. 동명 모델도 출력 규격을 확인한다. 일반 detection 모델이나 raw head 출력은 지원하지 않는다.
- 실습 환경에서 `python3 -c "import dx_engine,cv2,numpy"`가 성공해야 한다. `dx_engine`이 없으면 키트의 DX-RT Python 환경을 확인한다. 일반 PC에서 CPU 테스트만 하려면 별도 venv에 `python3 -m pip install numpy==1.26.4 opencv-python-headless==4.10.0.84`를 설치하고 `python3 -m unittest -v`를 실행한다.

## 2. 첫 실행과 2분 시연

시연 전에 아래 준비를 마친다. DET val 548장만 다운로드하고 GT 차량 수가 25에 가장 가까운 한 장의 경로를 `datasets/demo.txt`에 저장한다. 동점이면 파일명순이다. 이 한 장은 시연용이다.

```bash
bash kit.sh profile
python3 data.py det
bash kit.sh demo
cat outputs/demo/comparison.csv
```

기본 시연 사진은 `0000155_00801_d_0000001.jpg`이다. `demo`는 같은 사진에 세 방식을 적용한다. 왼쪽부터 baseline, grid, roi 순서로 `outputs/demo/comparison.jpg`에 저장된다. 모니터가 연결돼 있으면 `xdg-open outputs/demo/comparison.jpg`로 확인한다. 창 없이 실행해도 결과가 저장된다. `--show`는 OpenCV GUI가 있는 키트에서만 사용한다. 사진은 키를 눌러 다음으로 이동하고 영상은 Q 또는 Esc로 현재 실행을 끝낸다. 벤치마크에는 사용하지 않는다.

| 실행 | 입력과 엔진 호출 수 | 용도 |
|---|---|---|
| `bash kit.sh baseline` | 전체 1회 | 기본 검출 |
| `bash kit.sh grid` | 2×2 타일 4회 | 전역 작은 차량 탐지 실험 |
| `bash kit.sh roi` | 전체 1회 + 지정 영역 1회 | 관심영역의 차량 누락 개선 실험 |

각 모드에서 `--task intrusion`, `--task density`, `--task tracking`, `--task all`을 선택한다. 기본은 all이다. tracking 단독 실행은 연속 프레임이 필요하다. DET는 독립 사진으로 처리하므로 누적 통행량은 0이다.

```bash
bash kit.sh grid --task intrusion --box obb --overlap 0.2
bash kit.sh roi --task density --grid 4
bash kit.sh demo --task intrusion --roi .2 .3 .7 .25 .8 .6 .2 .7
bash kit.sh baseline --task intrusion --box aabb -o outputs/horizontal
```

DOTA에서도 세 모드 비교는 `bash kit.sh dota --mode compare`로 실행한다. 기본 시연과 결과를 별도로 보관하려면 `-o outputs/dota-compare`를 붙인다.

## 3. VisDrone-MOT 통행량

약 1.48GB의 ZIP과 압축 해제 공간을 준비한다. 기존 SDK와 분리한 다운로드 전용 venv를 쓰거나 공식 ZIP을 직접 받아 `datasets/VisDrone2019-MOT-val.zip`으로 둔다. ZIP이 있으면 아래 세 줄 대신 `python3 data.py mot`를 실행하고 track 명령으로 넘어간다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install gdown
GDOWN="$PWD/.venv/bin/gdown" python3 data.py mot
bash kit.sh track --mode baseline --task tracking --limit 60
bash kit.sh track --mode grid --task tracking --limit 60
bash kit.sh track --mode roi --task tracking --limit 60
```

자동 선택은 파일명순 첫 시퀀스다. `cat datasets/sequence.txt`로 확인한다. 특정 시퀀스는 `SEQ`로 바꾼다. 기본 100장, `--limit 0`은 전체이며 AVI는 용량이 크다. 실제 시연에는 카메라가 움직이지 않는 구간과 도로를 가로지르는 선을 선택한다.

```bash
ls datasets/VisDrone2019-MOT-val/sequences
bash kit.sh track --mode compare --line .1 .5 .9 .5 --limit 30
bash kit.sh run -i road.mp4 --task all --mode roi --limit 80 -o outputs/road
```

- `--roi`는 좌상단을 원점으로 가로·세로 길이로 나눈 0~1 좌표 네 쌍이다. 볼록 사각형을 둘레 순서대로 지정한다. 기본은 x 25~75%, y 30~70%이다. ROI crop은 경계마다 폭·높이의 15%씩 확장한다.
- `--line x1 y1 x2 y2`는 방향을 가진 선분이다. 기본 수평선에서 +는 위→아래, -는 아래→위다. 차량 중심이 선분을 통과하면 ID당 최초 1회만 센다. 전후 2px는 흔들림 방지 구간이다. 속도 예측과 거리·IoU 기반 일대일 매칭을 쓰고 4프레임을 넘겨 놓치면 ID를 폐기한다. 가림, 급회전, 카메라 이동은 ID 교체나 오집계를 유발할 수 있다.
- `--fps`는 저장 영상 재생 속도이며 기본 25다. 실제 처리 속도는 `app_fps`로 확인한다. 독립 사진 폴더는 항상 `--det-gt`와 함께 사용한다. MOT 폴더는 한 시퀀스의 0을 채운 프레임 파일명 순서로 처리한다.

## 4. 무엇을 측정하는가

```bash
bash kit.sh bench --limit 30
cat outputs/bench/comparison.csv
bash kit.sh bench --limit 0 -o outputs/full
```

- 원본 VisDrone GT 중 유효한 Car(4), Van(5), Truck(6), Bus(9)만 Vehicle로 평가한다. 원본 이미지에는 다른 물체도 보인다. DOTA 모델의 large-vehicle(9), small-vehicle(10)만 추론 결과로 남긴다. 모델은 Van을 별도로 구분할 수 없고, 다른 물체를 차량으로 오인할 수 있다.
- 예측 OBB의 외접 AABB와 GT를 confidence 순서로 IoU ≥ 0.5에서 일대일 매칭한다. 무시 영역, others와 50% 넘게 겹치는 예측은 평가에서 제외한다. 데이터셋 공식 AP와 다른 수업용 지표다. Precision·Recall·F1 및 장당 차량 수 MAE를 계산한다. roi_recall은 중심이 ROI 안인 GT 중 검출된 비율이다. GT가 없으면 빈 값이다.
- 침범 비율은 선택한 박스와 ROI의 교집합 면적을 박스 면적으로 나눈 값이다. 기본 10% 미만 초록, 10% 이상 노랑, 30% 이상 빨강이다. `--warn`, `--alert`로 조정하는 시연 기준이다. `obb_alerts`, `aabb_alerts`는 동일 검출의 표현만 바꿔 비교한다. 실제 침범 정확도와 선 통과 정답은 따로 사람이 확인한다. 검출 F1로 대신할 수 없다.
- 밀집도는 4×4 격자별 차량 중심 개수다. Peak는 최대 칸의 개수이며 교통 정체나 실제 면적당 밀도를 뜻하지 않는다.
- grid는 기본 20% 겹침, roi는 전체와 crop 결과를 합친다. 서로 다른 타일 사이에서만 회전 IoU ≥ 0.4이면 높은 점수를 유지한다. 경계에서 잘린 박스가 중복으로 남을 수 있다.

## 5. 발표용 로그와 모델 규격

```bash
dxrt-cli --status
bash kit.sh profile
cat outputs/parse.txt
tail -4 outputs/model.txt
cat outputs/demo/roi/raw.json
cat outputs/demo/roi/summary.json
```

`bash kit.sh profile`은 선택한 모델에 대해 `parse_model -m "$MODEL" -v`와 `run_model -m "$MODEL" -l 100`을 실행한다. 구형/신형 명령 이름을 찾아 `outputs/parse.txt`와 `outputs/model.txt`로 남긴다. 과제용 예시 규격을 사용하므로 실제 tensor 이름과 task dependencies는 해당 키트에서 확인한다.

| 단계 | 데이터 | 처리 |
|---|---|---|
| 읽기 | H×W×3 BGR uint8 | CPU |
| 전처리 | RGB letterbox, 여백 114, 연속 배열 (1024,1024,3) uint8 | CPU |
| 추론 | dx_engine.InferenceEngine.run([data]), 출력 [1,300,7] float | DX-RT, NPU 및 모델 내부 CPU task |
| 복원 | cx, cy, width, height, confidence, DOTA class, radian | CPU |
| 출력 | 회전 꼭짓점, 침범 비율, 격자, 추적 ID | CPU |

모델 메타데이터는 images [1,1024,1024,3]이고 실제 Python 호출은 HWC 배열 하나를 리스트에 담는다. npu_0 이후 cpu_0이 상위 300개를 선택한다. 단일 입력 안에서는 별도 NMS가 없다. 입력은 255로 나누지 않는다. 이미 decode된 점수에 sigmoid를 다시 적용하지 않는다. `raw.json`은 첫 프레임 타일별 대표 행과 복원값을 담는다. 차량 후보가 없으면 최고점 행을 기록한다. 중심은 (cx−padX)/scale+cropX, (cy−padY)/scale+cropY로 복원하고 폭과 높이는 scale로 나눈다. 각도는 180° 주기로 정리한 뒤 90° 이상이면 폭과 높이를 맞바꿔 [0°, 90°)에 맞춘다. 중심을 입력 사진 또는 타일의 유효 픽셀 범위로 제한하고 타일 시작점을 더한다. 후보 300개는 최종 차량 수가 아니다. 기본 confidence는 0.3이다.

결과는 출력 폴더의 모드별 하위 디렉터리에 저장된다. `settings.json`은 인자, `objects.jsonl`은 차량별 좌표와 두 침범 비율, `frames.csv`는 단계별 ms와 카운트, `summary.json`은 평균과 누적 통계, `result.avi`는 연속 입력의 결과다. 같은 경로에 다시 실행하면 동명의 파일이 바뀌므로 보존할 실험은 `-o`로 분리한다.

`engine_ms`는 프레임당 모든 동기식 호출 합계다. `app_fps`는 모델 로딩과 워밍업 1회를 제외하고 읽기, 추론, 후처리, 평가, 결과 기록을 포함한다. bench는 영상 인코딩을 제외한다. `run_model` 처리량과 비교할 때는 호출 횟수와 CPU 시간을 함께 보고한다. 실측 전에 특정 방식이 우수하다고 가정하지 않는다.

## 6. 추가 실험 코드

YOLO26m(COCO, 2×2 타일)과 YOLO26n-OBB의 결과를 합쳐 VisDrone-MOT 교통 영상 6개의 밀집도를 분석한 코드다. 농구장 영상 `uav0000086_00000_v`는 제외한다. 결과 수치와 한계는 [발표 자료](https://cmj01moon.github.io/DroneTraffic-NPU/six/)에 있다.

### 파일 설명

실행 위치에서 `NPU`는 키트가 필요하다는 뜻이다. `CPU`는 저장된 추론 결과(`outputs/`)를 다시 읽으므로 NPU가 필요 없다.

| 파일 | 실행 위치 | 역할 |
|---|---|---|
| [final_demo.py](final_demo.py) | NPU, CPU | `bash kit.sh final`이 실행하는 최종 시연. `--replay`는 CPU만 사용 |
| [bench_coco26.py](bench_coco26.py) | NPU | DET-val에서 일반 YOLO26(COCO)을 baseline·grid·roi로 평가 |
| [bench_coco26_merge.py](bench_coco26_merge.py) | NPU | 위 평가에 IoU 0.4 또는 IoS 0.85 기준의 타일 중복 제거를 추가 |
| [bench_mot_grid.py](bench_mot_grid.py) | NPU | 영상 6개, 2,382프레임에 YOLO26m 2×2 타일 추론을 실행하고 박스를 저장 |
| [bench_mot_stream.py](bench_mot_stream.py) | NPU | 0117 영상 100프레임에서 동기 실행과 DX-Stream의 속도·정확도 비교 |
| [mot_obb_rt.py](mot_obb_rt.py) | NPU | DX-RT로 OBB 추론을 실행하고 프레임별 출력을 저장 |
| [mot_obb_stream.py](mot_obb_stream.py) | NPU | 같은 OBB 추론의 DX-Stream 버전. `outputs/mot_fusion/export.so`가 필요 |
| [mot_obb_export.cpp](mot_obb_export.cpp) | NPU | `export.so`의 소스. DX-Stream 출력 텐서를 파일로 저장 |
| [bench_mot_fusion.py](bench_mot_fusion.py) | CPU | YOLO26m과 OBB 박스를 NMS로 합치고 단독 모델과 비교 |
| [bench_density_abc.py](bench_density_abc.py) | CPU | 저신뢰도 박스를 거르는 세 방법(전체, 0.25 이상, 0.25 이상 또는 3프레임 연속)의 격자 오차 비교 |
| [density_demo.py](density_demo.py) | CPU | 밀집도 오차 집계와 0305 도로 ROI 시연 영상 생성 |
| [demo_six.py](demo_six.py) | CPU | 발표 자료에 쓰는 영상 6개와 격자별 오차 CSV 생성 |
| [replay_tracking_eval.py](replay_tracking_eval.py) | CPU | 저장된 박스로 추적기를 실행해 ID 교체와 방향별 통과 수 비교 |
| [mot_sidewalk_roi.py](mot_sidewalk_roi.py) | CPU | 프레임별 인도 다각형을 읽고 차량과의 겹침을 판정하는 모듈 |
| [bench_mot_sidewalk.py](bench_mot_sidewalk.py) | CPU | 저장된 박스에 인도 ROI를 적용해 침범 의심 차량을 집계 |
| [test_mot_sidewalk_roi.py](test_mot_sidewalk_roi.py) | CPU | 인도 ROI 판정 단위 테스트. 데이터 없이 실행 가능 |
| [sidewalk_labeler.py](sidewalk_labeler.py) | CPU | DET 사진의 인도와 침범 차량을 브라우저에서 표시하는 도구 |

인도 ROI의 제작 방법, 판정 기준, 한계는 [MOT_SIDEWALK_INTEGRATION.md](MOT_SIDEWALK_INTEGRATION.md)에 정리했다.

### 실행 순서

[3장](#3-visdrone-mot-통행량)의 MOT 데이터와 `~/Workspace/dx-all-suite/workspace/res/models/`의 `yolo26m.dxnn`, `yolo26n-obb.dxnn`이 필요하다. Pillow와 ffmpeg도 사용하며, `density_demo.py`는 NanumSquare 글꼴이 필요하다. 뒤 단계가 앞 단계의 결과를 읽으므로 순서대로 실행한다. 합친 결과 `outputs/mot_fusion/full_boxes.jsonl`은 저장소에 있으므로, MOT 데이터만 받으면 마지막 세 명령을 바로 실행할 수 있다.

```bash
python3 bench_mot_grid.py          # YOLO26m 박스 저장
python3 bench_density_abc.py       # 선택: 신뢰도 기준 비교
python3 mot_obb_rt.py pilot        # 90프레임 OBB 추론
python3 bench_mot_fusion.py sweep  # OBB 신뢰도 기준 비교
python3 mot_obb_rt.py full         # 전체 OBB 추론
python3 bench_mot_fusion.py full   # full_boxes.jsonl 생성
python3 density_demo.py
python3 demo_six.py
python3 replay_tracking_eval.py
```

`mot_obb_rt.py full`은 90프레임 비교에서 합친 결과의 격자 오차가 YOLO26m보다 작을 때만 진행한다.

인도 ROI 실험은 저장소에 포함된 `datasets/mot_sidewalk_labeling/mot_sidewalk_rois_refined.json`과 별도로 받은 MOT 데이터를 사용한다. 결과는 침범 의심 후보이며 실제 위반을 확정하지 않는다.

```bash
python3 test_mot_sidewalk_roi.py
python3 bench_mot_sidewalk.py --source fusion -o outputs/mot_sidewalk_fusion
```

[VisDrone 공식 배포](https://github.com/VisDrone/VisDrone-Dataset) · [DET 미러](https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip) · [MOT val](https://drive.google.com/file/d/1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu/view) · [DX-RT Python API](https://developer.deepx.ai/tech-docs/DXNN-SDK/DX-RT/10_02_Python_API_Reference/)
