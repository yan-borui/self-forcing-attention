from pathlib import Path
import json
r=Path(__file__).resolve().parents[2]
original=['baseline','taehv_compile','stacked_balanced','stacked_fast','stacked_balanced_sage','stacked_fast_sage']
factor=['baseline','taehv_compile','sink0_uniform','sink0_hybrid','sink3_uniform','sink3_hybrid']
stages=[('pilot81',original,12),('reproduce201',original,24),('pilot405',['baseline','sink3_hybrid'],2)]
for rgb in (201,405):
 for seed in (2026,3026):stages.append((f'heldout_{rgb}/seed_{seed}',factor,48))
for seed in (2026,3026):stages.append((f'sage405/seed_{seed}',['stacked_balanced','stacked_balanced_sage'],16))
total=0
for name,configs,expected in stages:
 p=r/'outputs/wzy'/name;count=sum(len(list((p/c).glob('prompt_*.mp4'))) for c in configs);total+=count
 print(json.dumps(dict(stage=name,generated=count,expected=expected,validated=(p/'validation.json').exists(),eval_validated=(p/'eval/validation.json').exists())))
print('GENERATED_TOTAL',total,'/ 262')
for name in ('study_status.json','study_generation.exit','study_evaluation.exit'):
 p=r/'logs/wzy'/name
 if p.exists():print(name,p.read_text().strip())
