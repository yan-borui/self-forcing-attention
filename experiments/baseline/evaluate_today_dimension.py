"""One isolated official VBench dimension, with input-bound result reuse."""
import argparse, json, math, subprocess, time
from pathlib import Path
import torch
from vbench import VBench
from provenance import file_hash,signature,validate_detail_count
ap=argparse.ArgumentParser()
ap.add_argument('--dimension',required=True);ap.add_argument('--videos',required=True)
ap.add_argument('--output',required=True);ap.add_argument('--custom',action='store_true')
a=ap.parse_args()
repo=Path('/root/autodl-tmp/evaluation/VBench')
meta=Path('/root/autodl-tmp/self-forcing-attention/experiments/baseline/vbench_today/metadata.json')
output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
result=output/f'{a.dimension}_eval_results.json'
sidecar=output/f'{a.dimension}.provenance.json'
mode='custom_input' if a.custom else 'vbench_standard'
inputs=[]
if a.custom:
 inputs=sorted(Path(a.videos).glob('*.mp4'))
else:
 for entry in json.loads(meta.read_text()):
  if a.dimension in entry['dimension']:
   for i in range(5):
    path=Path(a.videos)/f"{entry['prompt_en']}-{i}.mp4"
    assert path.is_file(),path
    inputs.append(path)
assert inputs
source_files=subprocess.check_output(['git','-C',str(repo),'ls-files','-z'],text=True).split('\0')
provenance=dict(dimension=a.dimension,mode=mode,scope='40-prompt subset, not full VBench',metadata=file_hash(meta),
 videos={str(p):file_hash(p) for p in inputs},
 source_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
 evaluator_sources={p:file_hash(repo/p) for p in source_files if p.endswith('.py')},
 environment=subprocess.check_output([__import__('sys').executable,'-m','pip','freeze'],text=True))
fingerprint=signature(provenance)
reusable=False
if result.exists() and sidecar.exists():
 saved=json.loads(sidecar.read_text())
 reusable=saved.get('fingerprint')==fingerprint and saved.get('result_sha256')==file_hash(result)
if not reusable:
 if result.exists():result.rename(result.with_suffix(f'.stale-{time.time_ns()}.json'))
 VBench(torch.device('cuda'),str(meta),str(output)).evaluate(
  videos_path=a.videos,name=a.dimension,dimension_list=[a.dimension],local=True,mode=mode)
r=json.loads(result.read_text())
assert set(r)=={a.dimension}
assert math.isfinite(float(r[a.dimension][0]))
scored=len(r[a.dimension][1])
validate_detail_count(a.dimension,len(inputs),scored)
record=dict(fingerprint=fingerprint,provenance=provenance,result_sha256=file_hash(result),input_count=len(inputs),scored_count=scored,official_color_filter=a.dimension=='color')
temp=sidecar.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2));temp.replace(sidecar)
print('DIMENSION_PASS',a.dimension,r[a.dimension][0],len(r[a.dimension][1]))
