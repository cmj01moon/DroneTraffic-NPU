#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
pick() { command -v "$1" || command -v "$2" || true; }
export DX_ALL_SUITE=${DX_ALL_SUITE:-"$HOME/Workspace/dx-all-suite"}
runtime="$DX_ALL_SUITE/dx-runtime"
app="$runtime/dx_app"
examples=${DX_EXAMPLES:-"$HOME/Workspace/dx-app-examples"}
sample=${DOTA_SAMPLE:-"$app/sample/dota8_test/P0284.png"}
if [[ -z ${DOTA_SAMPLE:-} && ! -f "$sample" && -f "$examples/sample/dota8_test/P0284.png" ]]; then
  sample="$examples/sample/dota8_test/P0284.png"
fi
if [[ -x "$runtime/venv-dx-runtime/bin/python3" && -z ${VIRTUAL_ENV:-} ]]; then
  export VIRTUAL_ENV="$runtime/venv-dx-runtime"
  export PATH="$VIRTUAL_ENV/bin:$PATH"
fi
py=$(pick python3 python)
status=$(pick dxrt-cli dxcli)
parse=$(pick parse_model dxparse)
run=$(pick run_model dxrun)
root=${DX_ROOT:-$HOME}
if [[ -z ${MODEL:-} ]]; then
  for folder in "$examples" "$app"; do
    candidate="$folder/assets/models/yolo26n-obb.dxnn"
    if [[ -f "$candidate" ]]; then MODEL=$candidate; break; fi
  done
fi
if [[ -z ${MODEL:-} ]]; then
  MODEL=$(find "$root" -type f \( -name 'yolo26n-obb.dxnn' -o -name 'yolo26-n-obb_1024x1024.dxnn' \) 2>/dev/null | sort | head -1)
fi
export MODEL
if [[ ${1:-check} == check ]]; then
  uname -m
  echo "Python: $py | MODEL: $MODEL | status: $status | parse: $parse | run: $run"
  echo "DX_ALL_SUITE: $DX_ALL_SUITE | DOTA: $sample"
  if [[ -n "$status" ]]; then "$status" --status || "$status" -s || { echo "Check NPU connection"; exit 1; }
  else echo "Missing dxrt-cli or dxcli"; exit 1; fi
  if [[ ! -f "$MODEL" || ! -f "$sample" || ! -d "$runtime/venv-dx-runtime" ]]; then
    echo "Activation candidates and OBB models under $root"
    find "$root" \( -path '*/bin/activate' -o -iname '*obb*.dxnn' -o -name 'P0284.png' \) -print 2>/dev/null || true
  fi
  "$py" -c 'import sys,cv2,numpy,dx_engine; print(sys.executable,cv2.__version__,numpy.__version__,dx_engine.__file__)'
  [[ -f "$MODEL" ]] || { echo "Set MODEL to the course YOLO26n-OBB file"; exit 1; }
  exit
fi
[[ -f "$MODEL" ]] || { echo "Set MODEL or DX_ROOT. See bash kit.sh check"; exit 1; }
echo "Using $MODEL"
action=$1
shift
case "$action" in
  run) "$py" main.py "$@" ;;
  dota)
    [[ -f "$sample" ]] || { echo "Missing $sample. Set DOTA_SAMPLE to P0284.png."; exit 1; }
    echo "Course reference only (P0284.png, conf=0.3): large 34, small 12, total 46."
    "$py" main.py --mode baseline --task intrusion -i "$sample" -o outputs/dota "$@" ;;
  profile)
    [[ -n "$parse" && -n "$run" ]] || { echo "Missing SDK utilities"; exit 1; }
    mkdir -p outputs
    set -o pipefail
    "$parse" -m "$MODEL" -v | tee outputs/parse.txt
    "$run" -m "$MODEL" -l 100 | tee outputs/model.txt | tail -4 ;;
  demo|grid|roi|baseline)
    [[ -s datasets/demo.txt ]] || { echo "First run python3 data.py det"; exit 1; }
    [[ "$action" != demo ]] || action=compare
    "$py" main.py --mode "$action" -i "$(cat datasets/demo.txt)" --det-gt datasets/VisDrone2019-DET-val/annotations -o outputs/demo "$@" ;;
  bench)
    "$py" main.py --mode compare -i datasets/VisDrone2019-DET-val/images --det-gt datasets/VisDrone2019-DET-val/annotations --no-media -o outputs/bench "$@" ;;
  track)
    [[ -s datasets/sequence.txt ]] || { echo "First run python3 data.py mot"; exit 1; }
    seq=${SEQ:-$(cat datasets/sequence.txt)}
    "$py" main.py --mode baseline --task all -i "$seq" --mot-gt "$(dirname "$(dirname "$seq")")/annotations/$(basename "$seq").txt" --limit 100 -o outputs/track "$@" ;;
  *) echo "Usage: bash kit.sh check|profile|run|dota|demo|baseline|grid|roi|bench|track"; exit 2 ;;
esac
