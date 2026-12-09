import json
from pathlib import Path
from provenance import file_hash
root=Path(__file__).resolve().parents[2]
manifest=json.loads((root/'experiments/baseline/vbench_manifest.json').read_text())
for job in manifest['jobs']:
 key=f"{job['prompt_index']:04d}-{job['sample_index']:02d}"
 record=json.loads((root/f'experiments/baseline/vbench_records/{key}.json').read_text())
 assert record['job']==job
 assert file_hash(root/'videos/vbench_dmd'/job['filename'])==record['sha256']
print('COMPLETE_VBENCH_SET_VERIFIED',len(manifest['jobs']))
