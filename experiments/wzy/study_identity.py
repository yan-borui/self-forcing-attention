import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def file_hash(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
 return h.hexdigest()
def code_identity():
 paths=[]
 for directory in ('accel','wan','utils','pipeline','demo_utils','configs'):
  paths.extend(p for p in (ROOT/directory).rglob('*') if p.suffix in ('.py','.yaml','.yml'))
 paths.extend([ROOT/'third_party/taehv/taehv.py',ROOT/'experiments/wzy/run_factorial.py'])
 return {str(p.relative_to(ROOT)):file_hash(p) for p in sorted(paths)}
def freeze(strict=False):
 b=ROOT/'experiments/wzy';p=b/'study_identity.json'
 models=[ROOT/'checkpoints/self_forcing_dmd.pt',ROOT/'third_party/taehv/taew2_1.pth']
 models.extend(x for x in (ROOT/'wan_models/Wan2.1-T2V-1.3B').glob('*.pth'))
 state=dict(code=code_identity(),model_stats={str(x.relative_to(ROOT)):[x.stat().st_size,x.stat().st_mtime_ns] for x in models},heldout=file_hash(b/'heldout8.txt'),old_prompts=file_hash(ROOT/'accel/prompts_scale201.txt'),environment=subprocess.check_output(['/root/miniconda3/envs/self_forcing/bin/python','-m','pip','freeze'],text=True))
 if p.exists():
  old=json.loads(p.read_text());assert old['identity']==state,'Study source, model metadata, prompts or environment changed.'
 else:
  old=dict(identity=state,model_sha256={str(x.relative_to(ROOT)):file_hash(x) for x in models});p.write_text(json.dumps(old,indent=2))
 if strict:
  for path,digest in old['model_sha256'].items():assert file_hash(ROOT/path)==digest,'Model content changed: '+path
 return file_hash(p)
if __name__=='__main__':print('FROZEN_IDENTITY',freeze())
