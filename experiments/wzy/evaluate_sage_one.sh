#!/bin/bash
set -euo pipefail
SEED=$1
ROOT="outputs/wzy/sage405/seed_${SEED}"
python - "$ROOT" "$SEED" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1])/'baseline';target=(Path(f'outputs/wzy/heldout_405/seed_{sys.argv[2]}')/'baseline').resolve()
if p.exists():assert p.resolve()==target
else:p.symlink_to(target,target_is_directory=True)
PY
python accel/eval_accel.py --results_root "$ROOT" --presets baseline,stacked_balanced,stacked_balanced_sage --output_dir "$ROOT/eval" 2>&1 | tee "logs/wzy/eval_sage_${SEED}.log"
python experiments/wzy/verify_eval.py "$ROOT" --presets baseline,stacked_balanced,stacked_balanced_sage --count 8 --data_path experiments/wzy/heldout8.txt
python experiments/wzy/window_metrics.py --root "$ROOT" --presets baseline,stacked_balanced,stacked_balanced_sage 2>&1 | tee "logs/wzy/windows_sage_${SEED}.log"
