"""Execution-only smoke of official evaluators. Outputs are NOT benchmark scores."""
import argparse,copy,importlib,json,math
from pathlib import Path
import torch
from vbench.utils import init_submodules
ap=argparse.ArgumentParser();ap.add_argument('dimension');a=ap.parse_args();dim=a.dimension
root=Path(__file__).resolve().parents[2]
meta=json.loads(Path('/root/autodl-tmp/evaluation/VBench/vbench/VBench_full_info.json').read_text())
entry=copy.deepcopy(next(x for x in meta if dim in x['dimension']))
entry['dimension']=[dim]
# Arbitrary completed video exercises the metric; its content is not a standard-prompt sample.
entry['video_list']=[str(root/('videos/vbench_color_check/0-0_ema.mp4' if dim=='color' else 'videos/baseline_smoke/0-0_ema.mp4'))]
out=root/'experiments/baseline/vbench_technical_checks';out.mkdir(exist_ok=True)
info=out/f'{dim}.input.json';info.write_text(json.dumps([entry]))
models=init_submodules([dim],local=True)
compute=getattr(importlib.import_module(f'vbench.{dim}'),f'compute_{dim}')
result=compute(str(info),torch.device('cuda'),models[dim],imaging_quality_preprocessing_mode='longer')
assert math.isfinite(float(result[0])) and len(result[1])==1
(out/f'{dim}.pass.json').write_text(json.dumps({'dimension':dim,'status':'PASS','not_a_benchmark_score':True}))
print('TECHNICAL_CHECK_PASS',dim)
