"""Serialize validated experiments under tmux; keep exact upstream inference commands."""
import datetime,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from study_identity import ROOT,freeze,file_hash
from protocol_checks import require_empty_unidentified_output
os.chdir(ROOT)
LOG=ROOT/'logs/wzy';SELF='/root/miniconda3/envs/self_forcing/bin/python'
ORIGINAL='baseline,taehv_compile,stacked_balanced,stacked_fast,stacked_balanced_sage,stacked_fast_sage'
FACTORIAL='baseline,taehv_compile,sink0_uniform,sink0_hybrid,sink3_uniform,sink3_hybrid'
def now():return datetime.datetime.now().astimezone().isoformat()
def event(stage,status,**extra):
 p=LOG/'study_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(stage=stage,status=status,time=now(),**extra),indent=2));tmp.replace(p)
 with (ROOT/'experiments/wzy/LEDGER.txt').open('a') as f:f.write(f'{now()}: {stage}: {status}\n')
def wait_marker(path):
 while not path.exists():time.sleep(10)
 assert path.read_text().strip()=='0',f'Dependency failed: {path}'
def run(cmd,log):
 print('RUN',now(),' '.join(map(str,cmd)),flush=True)
 with log.open('a') as f:
  result=subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT)
 if result.returncode:raise RuntimeError(f'Command failed ({result.returncode}); see {log}')
def validate(out,n,latents,seed,presets,data):
 run([SELF,'experiments/wzy/validate_batch.py',out,'--prompts',n,'--frames',4*latents-3,'--seed',seed,'--presets',presets,'--data_path',data],LOG/'validation.log')
def generate(stage,entry,presets,data,n,latents,seed,warm,out):
 identity=freeze();out=Path(out);out.mkdir(parents=True,exist_ok=True)
 cmd=[SELF,entry,'--presets',presets,'--data_path',data,'--max_prompts',str(n),'--num_output_frames',str(latents),'--seed',str(seed),'--warmup_runs',str(warm),'--output_root',str(out),'--skip_existing']
 manifest=dict(identity=identity,command=cmd,prompts=file_hash(data));mp=out/'experiment_manifest.json'
 if mp.exists():assert json.loads(mp.read_text())==manifest,f'Changed run identity: {out}'
 else:
  require_empty_unidentified_output(out)
  mp.write_text(json.dumps(manifest,indent=2))
 event(stage,'running');run(cmd,LOG/f'{stage}.log');assert freeze()==identity
 validate(out,n,latents,seed,presets,data)
 (LOG/f'{stage}.exit').write_text('0\n');event(stage,'validated')
def main():
 wait_marker(LOG/'reproduce201.exit')
 with (ROOT/'experiments/wzy/gpu.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  freeze();validate('outputs/wzy/reproduce201',4,51,2026,ORIGINAL,'accel/prompts_scale201.txt')
  event('reproduce201','validated')
  generate('pilot405','experiments/wzy/run_factorial.py','baseline,sink3_hybrid','experiments/wzy/heldout8.txt',1,102,2026,0,'outputs/wzy/pilot405')
  event('evaluation_preflight','running');run(['bash','experiments/wzy/preflight_evaluation.sh'],LOG/'evaluation_preflight.log');event('evaluation_preflight','passed')
  for latent in (51,102):
   rgb=4*latent-3
   for seed in (2026,3026):
    generate(f'heldout_{rgb}_{seed}','experiments/wzy/run_factorial.py',FACTORIAL,'experiments/wzy/heldout8.txt',8,latent,seed,1,f'outputs/wzy/heldout_{rgb}/seed_{seed}')
  for seed in (2026,3026):
   try:
    generate(f'sage405_{seed}','accel/run_batch.py','stacked_balanced,stacked_balanced_sage','experiments/wzy/heldout8.txt',8,102,seed,1,f'outputs/wzy/sage405/seed_{seed}')
   except RuntimeError as e:
    (LOG/f'sage405_{seed}.exit').write_text('1\n');event(f'sage405_{seed}','failed_optional',error=str(e))
 freeze(strict=True)
 event('generation','complete');(LOG/'study_generation.exit').write_text('0\n')
if __name__=='__main__':
 try:main()
 except Exception as e:
  event('generation','failed',error=str(e));(LOG/'study_generation.exit').write_text('1\n');raise
