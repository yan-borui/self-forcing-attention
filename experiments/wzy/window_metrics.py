"""Exploratory fixed-24-frame windows; flags are not human-confirmed failures."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from accel.eval_utils import IndependentEvaluator,read_mp4_rgb
from accel.eval_accel import compute_ref_fidelity,laplacian_sharpness
import lpips
ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--presets',required=True);a=ap.parse_args();root=Path(a.root)
device=torch.device('cuda');evaluator=IndependentEvaluator(device);lp=lpips.LPIPS(net='alex').to(device).eval();output=root/'temporal';output.mkdir(exist_ok=True)
records=[]
for name in a.presets.split(','):
 for row in csv.DictReader((root/name/'summary.csv').open()):
  idx=int(row['prompt_idx']);seed=int(row['seed']);video=root/name/f'prompt_{idx:02d}.mp4';reference=root/'baseline'/video.name
  identity=dict(evaluator_code={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'accel').glob('eval*.py')},video=hashlib.sha256(video.read_bytes()).hexdigest(),reference=hashlib.sha256(reference.read_bytes()).hexdigest(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),models=hashlib.sha256((ROOT/'experiments/wzy/eval-models.json').read_bytes()).hexdigest(),prompt=row['prompt'],seed=seed)
  cache=output/f'{name}_{idx:02d}.json'
  if cache.exists():
   saved=json.loads(cache.read_text())
   if saved['identity']==identity:records.extend(saved['windows']);continue
  v=read_mp4_rgb(video);r=v if name=='baseline' else read_mp4_rgb(reference);assert v.shape==r.shape
  t=len(v);indices=sorted(set(range(0,t,4))|{t-1});sample=v[indices]
  with torch.no_grad():
   dino=evaluator.encode_dino_frames(sample);clip=evaluator.encode_clip_frames(sample);text=evaluator.encode_text(row['prompt']);similarity=(clip*text).sum(-1)
   anchor=F.normalize(dino[[i for i,x in enumerate(indices) if x<24]].mean(0,keepdim=True),dim=-1)
  first_rgb=v[:16].mean((0,2,3));windows=[]
  for start in range(0,t,24):
   end=min(t,start+24);vv=v[start:end];rr=r[start:end];ix=[i for i,x in enumerate(indices) if start<=x<end];features=dino[ix]
   motion=float((vv[1:]-vv[:-1]).abs().mean()) if len(vv)>1 else 0.0
   native_motion=float((rr[1:]-rr[:-1]).abs().mean()) if len(rr)>1 else 0.0
   fidelity=compute_ref_fidelity(vv,rr,lp,device) if name!='baseline' else dict(lpips_full=0.0,sharpness_ratio=1.0)
   adj=float((features[1:]*features[:-1]).sum(-1).mean()) if len(features)>1 else None
   first=float((features*dino[:1]).sum(-1).mean())
   rgb=vv.mean((0,2,3));black=bool(float(vv.max())<3/255);green=bool(rgb[1]>150/255 and rgb[0]<30/255 and rgb[2]<30/255)
   windows.append(dict(preset=name,prompt_idx=idx,seed=seed,total_frames=t,start_frame=start+1,end_frame=end,time_mid_s=(start+end)/32,dino_subject_window=(first+adj)/2 if adj is not None else None,dino_anchor_fixed24=float((features*anchor).sum(-1).mean()),clip_text=float(similarity[ix].mean()),lpips_vs_native=fidelity['lpips_full'],sharpness_ratio=fidelity['sharpness_ratio'],motion_mae=motion,native_motion_mae=native_motion,color_drift_from_first16=float((rgb-first_rgb).norm()),black_window_flag=black,green_window_flag=green,relative_freeze_flag=bool(motion<0.001 and native_motion>0.005),review_status='unreviewed'))
  cache.write_text(json.dumps(dict(identity=identity,windows=windows),indent=2));records.extend(windows);print('WINDOWS_DONE',name,idx,len(windows),flush=True)
  del v,r,sample,dino,clip;torch.cuda.empty_cache()
with (output/'window_metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print('WINDOW_METRICS_COMPLETE',len(records),flush=True)
