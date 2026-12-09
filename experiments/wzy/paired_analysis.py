"""Prompt-cluster inference for the predeclared two-seed factorial experiment."""
import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from protocol_checks import require_finite
NAMES=('sink0_uniform','sink0_hybrid','sink3_uniform','sink3_hybrid')
def paired_effects(rows,metric):
 assert len({(int(rows[n]['prompt_idx']),int(rows[n]['seed'])) for n in NAMES})==1
 a,b,c,d=[float(rows[n][metric]) for n in NAMES]
 require_finite([a,b,c,d])
 return dict(sink=((c-a)+(d-b))/2,hybrid=((b-a)+(d-c))/2,interaction=(d-c)-(b-a))
def holm(values):
 order=sorted(range(len(values)),key=lambda i:values[i]);out=[0.0]*len(values);prev=0
 for rank,i in enumerate(order):prev=max(prev,min(1.0,(len(values)-rank)*values[i]));out[i]=prev
 return out
def statistics(values):
 require_finite(values)
 x=np.asarray(values,float);rng=np.random.default_rng(42);means=x[rng.integers(0,len(x),size=(5000,len(x)))].mean(1)
 nz=x[np.abs(x)>1e-12]
 return dict(n_prompts=len(x),mean=float(x.mean()),median=float(np.median(x)),positive=int((x>1e-12).sum()),negative=int((x< -1e-12).sum()),ties=int((np.abs(x)<=1e-12).sum()),ci95_prompt_bootstrap=[float(v) for v in np.quantile(means,[.025,.975])],wilcoxon_p=float(wilcoxon(nz).pvalue) if len(nz) else 1.0)
def main():
 root=Path(__file__).resolve().parents[2];out=root/'outputs/wzy/analysis';out.mkdir(exist_ok=True)
 results=[]
 for rgb in (201,405):
  by_seed={}
  for base in (2026,3026):
   folder=root/f'outputs/wzy/heldout_{rgb}/seed_{base}';rows=list(csv.DictReader((folder/'eval/per_video_metrics.csv').open()));mapping={}
   for name in NAMES:
    source={int(r['prompt_idx']):r for r in csv.DictReader((folder/name/'summary.csv').open())}
    for r in rows:
     if r['preset']==name:
      idx=int(r['prompt_idx']);r=dict(r,seed=int(source[idx]['seed']));assert r['seed']==base+idx;mapping[(idx,name)]=r
   assert len(mapping)==32
   by_seed[base]=mapping
  for metric in ('dino_tail_anchor','clip_tail','lpips_tail','motion_vitality','color_drift'):
   effects={seed:[paired_effects({n:m[(i,n)] for n in NAMES},metric) for i in range(8)] for seed,m in by_seed.items()}
   for factor in ('sink','hybrid','interaction'):
    x=np.array([[effects[s][i][factor] for i in range(8)] for s in (2026,3026)])
    results.append(dict(rgb=rgb,metric=metric,factor=factor,primary=metric in ('dino_tail_anchor','clip_tail') and factor!='interaction',higher_is_better=(True if metric in ('dino_tail_anchor','clip_tail') else False if metric=='lpips_tail' else None),per_seed={str(s):statistics(x[j]) for j,s in enumerate((2026,3026))},cross_seed_prompt_mean=statistics(x.mean(0)),sign_reversals=int((x[0]*x[1]<0).sum()),same_nonzero_sign=int((x[0]*x[1]>0).sum()),paired_values=x.tolist()))
 primary=[r for r in results if r['primary']];corrected=holm([r['cross_seed_prompt_mean']['wilcoxon_p'] for r in primary])
 for r,p in zip(primary,corrected):r['holm_p_across_8_primary_tests']=p
 payload=dict(scope='Eight fixed held-out prompts and two base seeds; prompt-level paired effects; not independent videos or proof over all seeds.',primary_metrics=['dino_tail_anchor','clip_tail'],primary_hypotheses=8,results=results)
 (out/'paired_factorial.json').write_text(json.dumps(payload,indent=2));print('PAIRED_ANALYSIS_COMPLETE',len(results))
if __name__=='__main__':main()
