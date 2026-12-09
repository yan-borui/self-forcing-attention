"""Build figures only from completed study outputs, no synthetic scores."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/wzy/analysis';OUT.mkdir(exist_ok=True)
NAMES=['baseline','taehv_compile','sink0_uniform','sink0_hybrid','sink3_uniform','sink3_hybrid']
LABELS=['Native','System','No protection','Hybrid only','Sink only','Sink + hybrid']
COLORS=['#222222','#888888','#b36b42','#647ba8','#719784','#007f86']
rows=[];windows=[];flags=[]
for rgb in (201,405):
 for seed in (2026,3026):
  folder=ROOT/f'outputs/wzy/heldout_{rgb}/seed_{seed}'
  assert (folder/'eval/validation.json').exists()
  rows.extend(dict(r,rgb=rgb,base_seed=seed) for r in csv.DictReader((folder/'eval/per_video_metrics.csv').open()))
  w=list(csv.DictReader((folder/'temporal/window_metrics.csv').open()));windows.extend(dict(r,rgb=rgb,base_seed=seed) for r in w)
  for name in NAMES:
   for i in range(8):
    subset=[r for r in w if r['preset']==name and int(r['prompt_idx'])==i]
    marked=[r for r in subset if any(r[k]=='True' for k in ('black_window_flag','green_window_flag','relative_freeze_flag'))]
    flags.append(dict(rgb=rgb,base_seed=seed,preset=name,prompt_idx=i,automatic_flag=bool(marked),first_flag_frame=min([int(r['start_frame']) for r in marked],default=None),human_confirmed_failure=None))
assert len(rows)==192
for name,data in [('per_video_all.csv',rows),('automatic_review_flags.csv',flags)]:
 with (OUT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
for col,rgb in enumerate((201,405)):
 for row,metric in enumerate(('dino_anchor_fixed24','clip_text')):
  ax=axes[row,col]
  for name,label,color in zip(NAMES,LABELS,COLORS):
   data=[r for r in windows if r['rgb']==rgb and r['preset']==name];times=sorted({float(r['time_mid_s']) for r in data});means=[np.mean([float(r[metric]) for r in data if float(r['time_mid_s'])==t]) for t in times]
   ax.plot(times,means,label=label,color=color,linewidth=1.7,linestyle='--' if name in ('taehv_compile','sink0_uniform') else '-')
  ax.set(title=f'{rgb} frames: '+('identity anchor' if row==0 else 'text alignment'),xlabel='Video time (seconds)',ylabel='DINO cosine to first 24 frames' if row==0 else 'OpenCLIP cosine to prompt')
axes[0,0].legend(fontsize=8);fig.suptitle('Fixed 24-frame windows; mean over 8 prompts x 2 seeds');fig.savefig(OUT/'temporal_quality.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
for ax,rgb in zip(axes,(201,405)):
 for name,label,color in zip(NAMES,LABELS,COLORS):
  data=[r for r in rows if r['rgb']==rgb and r['preset']==name];x=np.median([float(r['fps']) for r in data]);y=np.mean([float(r['dino_tail_anchor']) for r in data]);ax.scatter(x,y,color=color,s=45);ax.annotate(label,(x,y),xytext=(5,5),textcoords='offset points',fontsize=8)
 ax.set(title=f'{rgb} frames: speed and tail consistency',xlabel='Median pipeline throughput (frames/second)',ylabel='Mean DINO tail anchor cosine')
fig.suptitle('Timing excludes model loading, compilation warmup and MP4 encoding');fig.savefig(OUT/'speed_quality.png',dpi=160);plt.close(fig)
paired=json.loads((OUT/'paired_factorial.json').read_text());fig,axes=plt.subplots(2,2,figsize=(10,9),constrained_layout=True)
for col,rgb in enumerate((201,405)):
 for row,metric in enumerate(('dino_tail_anchor','clip_tail')):
  ax=axes[row,col]
  for factor,color in [('sink','#007f86'),('hybrid','#b36b42')]:
   r=next(r for r in paired['results'] if r['rgb']==rgb and r['metric']==metric and r['factor']==factor);x=np.asarray(r['paired_values']);ax.scatter(x[0],x[1],color=color,label=factor,alpha=.8)
   for i in range(8):ax.annotate(str(i),(x[0,i],x[1,i]),fontsize=7)
  ax.axhline(0,color='gray',linewidth=.7);ax.axvline(0,color='gray',linewidth=.7);ax.set(title=f'{rgb} frames: {metric}',xlabel='Paired factor effect, base seed 2026',ylabel='Paired factor effect, base seed 3026');ax.legend()
fig.suptitle('One point per prompt; opposite signs indicate a seed reversal');fig.savefig(OUT/'cross_seed_effects.png',dpi=160);plt.close(fig)
summary=dict(main_videos=192,prompts=8,seeds=[2026,3026],frames=[201,405],automatic_flagged_videos=sum(x['automatic_flag'] for x in flags),human_confirmed_failure_rate=None,methods={})
for rgb in (201,405):
 for name in NAMES:
  r=[x for x in rows if x['rgb']==rgb and x['preset']==name];summary['methods'][f'{rgb}/{name}']=dict(median_pipeline_seconds=float(np.median([float(x['total_s']) for x in r])),mean_dino_tail=float(np.mean([float(x['dino_tail_anchor']) for x in r])),mean_clip_tail=float(np.mean([float(x['clip_tail']) for x in r])),max_allocated_mib=max(float(x['peak_mib']) for x in r))
summary['sage_comparisons']=[]
for seed in (2026,3026):
 p=ROOT/f'outputs/wzy/sage405/seed_{seed}/eval/per_video_metrics.csv'
 generation=ROOT/f'logs/wzy/sage405_{seed}.exit';evaluation=ROOT/f'logs/wzy/eval_sage_{seed}.exit'
 if not p.exists() or not generation.exists() or not evaluation.exists() or generation.read_text().strip()!='0' or evaluation.read_text().strip()!='0':continue
 assert (p.parent/'validation.json').exists()
 r=list(csv.DictReader(p.open()));m={(x['preset'],int(x['prompt_idx'])):x for x in r}
 for i in range(8):
  a=m[('stacked_balanced',i)];b=m[('stacked_balanced_sage',i)];summary['sage_comparisons'].append(dict(base_seed=seed,prompt_idx=i,pipeline_speedup=float(a['total_s'])/float(b['total_s']),dino_tail_delta=float(b['dino_tail_anchor'])-float(a['dino_tail_anchor']),clip_tail_delta=float(b['clip_tail'])-float(a['clip_tail'])))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
text='WZY held-out study: completed quantitative outputs\n\nScope: 8 fixed prompts, 2 base seeds, 201 and 405 RGB frames. These are exploratory paired results, not a full VBench/Table 1 replication.\nTiming: CUDA pipeline timing excludes loading, warmup, initial-noise generation, video encoding and scoring. Allocated VRAM differs from nvidia-smi total VRAM.\n\nThe held-out sample lacks explicit occlusion-and-reappearance and major scene/light transitions. No claim is made that prompts were absent from model training.\n\nLPIPS measures divergence from matched native outputs, not ground-truth quality. DINO/CLIP need motion and visual context. Automated black/green/freeze flags are review candidates, not confirmed semantic failures. Human-confirmed failure rate is intentionally unset until visual annotation.\n\nWithin-length matched comparisons are valid; same seed across lengths does not guarantee identical initial-noise prefixes. Passing 405 frames does not establish the ultimate failure boundary.\n\nFiles: summary.json, paired_factorial.json, per_video_all.csv, automatic_review_flags.csv and three PNG figures.\n'
(OUT/'REPORT.txt').write_text(text)
print('REPORT_GENERATED',OUT)
