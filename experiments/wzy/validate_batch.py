import argparse,csv,hashlib,json
from pathlib import Path
import av,numpy as np
from protocol_checks import check_rows,require_finite
ap=argparse.ArgumentParser();ap.add_argument('folder');ap.add_argument('--prompts',type=int,required=True);ap.add_argument('--frames',type=int,required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--data_path',required=True);ap.add_argument('--presets',required=True);a=ap.parse_args()
p=Path(a.folder);results=[]
for name in a.presets.split(','):
 d=p/name;agg=json.loads((d/'aggregate.json').read_text());rows=list(csv.DictReader((d/'summary.csv').open()))
 assert len(rows)==a.prompts and agg['num_prompts']==a.prompts
 expected=[x.strip() for x in Path(a.data_path).read_text().splitlines() if x.strip()][:a.prompts]
 check_rows(rows,expected,a.seed)
 for row in rows:require_finite(row[k] for k in ('total_s','dit_s','vae_s','fps','peak_mib'))
 assert agg['num_rgb_frames']==a.frames and agg['num_output_frames']==(a.frames+3)//4
 assert len(list(d.glob('prompt_*.mp4')))==a.prompts
 for i,row in enumerate(rows):
  assert int(row['prompt_idx'])==i and int(row['seed'])==a.seed+i
  v=d/f'prompt_{i:02d}.mp4';dark=0;green=0;n=0;means=[]
  with av.open(str(v)) as c:
   assert float(c.streams.video[0].average_rate)==16
   for f in c.decode(video=0):
    assert (f.width,f.height)==(832,480)
    x=f.to_ndarray(format='rgb24');m=x.mean(axis=(0,1));means.append(m.tolist());dark+=int(x.max()<3);green+=int(m[1]>150 and m[0]<30 and m[2]<30);n+=1
  assert n==a.frames,(v,n)
  assert dark<n and green<n,'Entire video is black/green'
  results.append(dict(preset=name,index=i,seed=a.seed+i,frames=n,sha256=hashlib.sha256(v.read_bytes()).hexdigest(),bytes=v.stat().st_size,black_frame_flags=dark,green_frame_flags=green,mean_rgb=means))
(p/'validation.json').write_text(json.dumps(dict(validated=len(results),videos=results),indent=2))
print('BATCH_VALIDATED',str(p),len(results))
