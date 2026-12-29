#!/usr/bin/env bash
# Isolated integration check. The fixture never calls the physical accelerator.
set -eu
temp_home=$(mktemp -d)
export HOME="$temp_home"
export DX_ALL_SUITE="$HOME/Workspace/dx-all-suite"
unset MODEL VIRTUAL_ENV DX_EXAMPLES DOTA_SAMPLE DX_ROOT
bin="$DX_ALL_SUITE/dx-runtime/venv-dx-runtime/bin"
models="$HOME/Workspace/dx-app-examples/assets/models"
app="$DX_ALL_SUITE/dx-runtime/dx_app"
mkdir -p "$models" "$app/sample/dota8_test" "$app/assets/models" "$bin"
touch "$models/yolo26n-obb.dxnn"
ln -s "$(command -v python3)" "$bin/python3"
printf '#!/bin/bash\n[[ "$1" == --status ]]\n' > "$bin/dxrt-cli"
chmod +x "$bin/dxrt-cli"
cat > "$HOME/dx_engine.py" <<'PY'
from test_project import Fixture
class InferenceEngine(Fixture):
    def __init__(self, model):
        self.path = model
PY
export PYTHONPATH="$HOME"
python3 - "$app/sample/dota8_test/P0284.png" <<'PY'
import cv2, sys, numpy as np
im = np.zeros((1196,1164,3),np.uint8)
im[500:550,600:630] = 255
assert cv2.imwrite(sys.argv[1],im)
PY
bash kit.sh check
bash kit.sh dota -o "$HOME/out"
mv "$models/yolo26n-obb.dxnn" "$app/assets/models/"
bash kit.sh dota -o "$HOME/fallback"
bash kit.sh final --replay --limit 2 -o "$HOME/replay"
if bash kit.sh final --limit 1 -o "$HOME/missing" 2> "$HOME/missing.txt"; then
  echo "final must stop without yolo26m.dxnn"; exit 1
fi
grep -q 'Missing yolo26m.dxnn' "$HOME/missing.txt"
python3 - "$HOME" <<'PY'
import json, sys
from pathlib import Path
for sub in ("out","fallback"):
    dest = Path(sys.argv[1])/sub/"baseline"
    values = json.loads((dest/"summary.json").read_text())
    assert values["mean_large"]==0 and values["mean_small"]==1
    trace = json.loads((dest/"raw.json").read_text())[0]
    assert trace["input_shape"]==[1024,1024,3] and trace["contiguous"]
PY
