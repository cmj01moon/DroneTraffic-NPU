# DroneTraffic-NPU

[![CPU checks](https://github.com/cmj01moon/DroneTraffic-NPU/actions/workflows/tests.yml/badge.svg)](https://github.com/cmj01moon/DroneTraffic-NPU/actions/workflows/tests.yml)

DEEPX 교육키트의 YOLO26n-OBB로 차량을 검출하고, 지정 영역 침범·격자별 밀집도·방향별 통행량을 계산한다. 터미널 실행이 기본이다. 모델, 강의자료, 원본 데이터는 저장소에 포함하지 않는다. CI의 합성 추론과 실제 NPU 실행을 구분한다. 실제 NPU 성능은 키트에서 측정해야 한다.

## 1. 키트 준비

Linux, Bash, Python 3.9+, NumPy, OpenCV 4, DX-RT 및 같은 환경의 `dx_engine`이 필요하다. 강의용 DX-All-Suite 환경을 우선 사용한다. 키트의 실제 설치 경로와 SDK 버전은 장비별로 확인한다. 기존 SDK를 덮어쓰지 않는다.

```bash
git clone https://github.com/cmj01moon/DroneTraffic-NPU.git
cd DroneTraffic-NPU
bash kit.sh check
```

Git 없이 받으려면 위 블록 대신 다음을 사용한다.

```bash
wget -O traffic.zip https://github.com/cmj01moon/DroneTraffic-NPU/archive/refs/heads/main.zip
unzip traffic.zip
cd DroneTraffic-NPU-main
bash kit.sh check
```

`check`는 홈 디렉터리에서 가상환경 후보, P0284.png, OBB 모델을 찾고 NPU 상태와 Python 모듈을 확인한다. 프로젝트에서 작성한 점검 스크립트다. 모듈 오류가 나면 출력된 경로 중 실습에 사용하는 신뢰할 수 있는 환경을 선택한다. 아래 경로는 예시이며 실제 출력값으로 바꾼다.

```bash
source /path/to/course/venv/bin/activate
export MODEL="/path/to/assets/models/yolo26n-obb.dxnn"
bash kit.sh check
```

- `MODEL` 미지정 시 `DX_ROOT` 아래에서 두 파일명 `yolo26n-obb.dxnn`, `yolo26-n-obb_1024x1024.dxnn` 중 정렬상 첫 파일을 찾는다. 기본 검색 범위는 `$HOME`이다. 여러 모델이 있으면 반드시 원하는 절대경로를 지정한다.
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

DOTA8 실습 사진은 경로를 확인한 뒤 직접 지정한다. `kit.sh`가 자동으로 찾은 모델 경로를 직접 실행에도 쓰려면 먼저 `export MODEL`로 지정한다.

```bash
python3 main.py -m "$MODEL" -i /path/to/sample/dota8_test/P0284.png --task intrusion --mode compare -o outputs/dota
```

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
python3 main.py -m "$MODEL" -i road.mp4 --task all --mode roi --limit 80 -o outputs/road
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
dxrt-cli -s
parse_model -m "$MODEL" -v
run_model -m "$MODEL" -l 100 | tail -4
cat outputs/demo/roi/raw.json
cat outputs/demo/roi/summary.json
```

`bash kit.sh profile`은 구형/신형 명령 이름을 찾아 `outputs/parse.txt`와 `outputs/model.txt`로 남긴다. 과제용 예시 규격을 사용하므로 실제 tensor 이름과 task dependencies는 해당 키트에서 확인한다.

| 단계 | 데이터 | 처리 |
|---|---|---|
| 읽기 | H×W×3 BGR uint8 | CPU |
| 전처리 | RGB letterbox, 여백 114, [1,1024,1024,3] uint8 | CPU |
| 추론 | dx_engine.InferenceEngine.run([data]), 출력 [1,300,7] float | DX-RT, NPU 및 모델 내부 CPU task |
| 복원 | cx, cy, width, height, confidence, DOTA class, radian | CPU |
| 출력 | 회전 꼭짓점, 침범 비율, 격자, 추적 ID | CPU |

입력은 255로 나누지 않는다. 이미 decode된 점수에 sigmoid를 다시 적용하지 않는다. `raw.json`은 첫 프레임 타일별 대표 행과 복원값을 담는다. 차량 후보가 없으면 최고점 행을 기록한다. 중심은 (cx−padX)/scale+cropX, (cy−padY)/scale+cropY로 복원하고 폭과 높이는 scale로 나눈다. 각도는 OpenCV용 degree로 바꾼다. 후보 300개는 최종 차량 수가 아니다. 기본 confidence는 0.3이다.

결과는 출력 폴더의 모드별 하위 디렉터리에 저장된다. `settings.json`은 인자, `objects.jsonl`은 차량별 좌표와 두 침범 비율, `frames.csv`는 단계별 ms와 카운트, `summary.json`은 평균과 누적 통계, `result.avi`는 연속 입력의 결과다. 같은 경로에 다시 실행하면 동명의 파일이 바뀌므로 보존할 실험은 `-o`로 분리한다.

`engine_ms`는 프레임당 모든 동기식 호출 합계다. `app_fps`는 모델 로딩과 워밍업 1회를 제외하고 읽기, 추론, 후처리, 평가, 결과 기록을 포함한다. bench는 영상 인코딩을 제외한다. `run_model` 처리량과 비교할 때는 호출 횟수와 CPU 시간을 함께 보고한다. 실측 전에 특정 방식이 우수하다고 가정하지 않는다.

[VisDrone 공식 배포](https://github.com/VisDrone/VisDrone-Dataset) · [DET 미러](https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip) · [MOT val](https://drive.google.com/file/d/1rqnKe9IgU_crMaxRoel9_nuUsMEBBVQu/view) · [DX-RT Python API](https://developer.deepx.ai/tech-docs/DXNN-SDK/DX-RT/10_02_Python_API_Reference/)
