import argparse,csv,hashlib,json,math
from pathlib import Path
from protocol_checks import check_rows,require_finite
ap=argparse.ArgumentParser();ap.add_argument('root');ap.add_argument('--presets',required=True);ap.add_argument('--data_path',required=True);ap.add_argument('--count',type=int,required=True);a=ap.parse_args();root=Path(a.root)
rows=list(csv.DictReader((root/'eval/per_video_metrics.csv').open()));names=a.presets.split(',');assert len(rows)==a.count*len(names)
identity={}
for name in names:
 source=list(csv.DictReader((root/name/'summary.csv').open()));assert len(source)==a.count
 check_rows(source,[x.strip() for x in Path(a.data_path).read_text().splitlines() if x.strip()][:a.count])
 subset=[r for r in rows if r['preset']==name];assert len(subset)==a.count and {int(r['prompt_idx']) for r in subset}==set(range(a.count))
 for r in subset:
  require_finite(value for key,value in r.items() if key!='preset')
 for r in source:
  idx=int(r['prompt_idx']);reference=list(csv.DictReader((root/'baseline/summary.csv').open()))[idx]
  assert (r['prompt'],r['seed'])==(reference['prompt'],reference['seed'])
  p=root/name/f'prompt_{idx:02d}.mp4';identity[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
result=dict(video_sha256=identity,result_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'eval').glob('*.csv')},evaluator_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('accel').glob('eval*.py')})
(root/'eval/validation.json').write_text(json.dumps(result,indent=2));print('EVAL_VALIDATED',root,len(rows))
