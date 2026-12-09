import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
for name,expected in [('baseline_smoke',1),('baseline_16',16),('baseline_201',16),('vbench_dmd',6220),('vbench_today',260)]:
 marker=root/f'logs/{name}.exit'
 count=len(list((root/f'videos/{name}').glob('*.mp4')))
 if name=='vbench_dmd':count=len(list((root/'experiments/baseline/vbench_records').glob('*.json')))
 if name=='vbench_today':count=len(list((root/'experiments/baseline/vbench_today/records').glob('*.json')))
 print(json.dumps(dict(stage=name,validated_or_generated=count,total=expected,exit_code=marker.read_text().strip() if marker.exists() else None)))
for name in ['vbench_pilot','vbench_preflight','vbench_evaluation']:
 marker=root/f'logs/{name}.exit'
 print(name,marker.read_text().strip() if marker.exists() else 'pending/running')

if (root/"experiments/baseline/vbench_today/selection.json").exists():
 print("ACTIVE: vbench_today, 260 videos; full vbench_dmd deliberately stopped, outputs retained.")
 print("subset dimensions passed:",len(list((root/"experiments/baseline/vbench_today/results").glob("*.provenance.json"))),"/ 16")
