import hashlib,json
from pathlib import Path
r=Path('/root/autodl-tmp/self-forcing-attention')
b=r/'experiments/baseline/vbench_today'
m=json.loads((b/'manifest.json').read_text())
s=json.loads((b/'selection.json').read_text())
assert m['jobs']==s['jobs'] and len(m['jobs'])==260
for j in m['jobs']:
 k=f"{j['prompt_index']:04d}-{j['sample_index']:02d}"
 a=json.loads((b/'records'/f'{k}.json').read_text())
 assert a['job']==j
 assert hashlib.sha256((r/'videos/vbench_today'/j['filename']).read_bytes()).hexdigest()==a['sha256']
print('SUBSET_VALIDATED',len(m['jobs']))
