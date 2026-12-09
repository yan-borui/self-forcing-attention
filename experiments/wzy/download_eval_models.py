import hashlib,json,os,subprocess
from pathlib import Path
b=Path('/root/autodl-tmp/self-forcing-attention/experiments/wzy');cache=Path('/root/autodl-tmp/evaluation/cache/huggingface/hub')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8*1024*1024),b''):h.update(c)
 return h.hexdigest()
for model in json.loads((b/'eval-hf-sources.json').read_text(encoding='utf-8-sig')):
 repo=model['repo'];rev=model['revision'];p=cache/('models--'+repo.replace('/','--'));snapshot=p/'snapshots'/rev;snapshot.mkdir(parents=True,exist_ok=True);(p/'refs').mkdir(exist_ok=True)
 selected=['config.json','open_clip_model.safetensors'] if repo.startswith('timm/') else ['config.json','pytorch_model.bin']
 for info in model['files']:
  name=info['rfilename']
  if name not in selected:continue
  target=snapshot/name;expected=(info.get('lfs') or {}).get('sha256')
  if target.exists() and target.stat().st_size==info['size'] and (not expected or sha(target)==expected):continue
  success=False
  for host in ('https://huggingface.co','https://hf-mirror.com'):
   cmd=['aria2c','--continue=true','--allow-overwrite=true','--auto-file-renaming=false','--file-allocation=none','--max-connection-per-server=8','--split=8','--min-split-size=4M','--max-tries=3','--retry-wait=3','--timeout=30','--connect-timeout=20','--summary-interval=30','--console-log-level=warn','--dir='+str(snapshot),'--out='+name+'.download']
   if expected:cmd+=['--checksum=sha-256='+expected]
   cmd+=[f'{host}/{repo}/resolve/{rev}/{name}']
   print('DOWNLOAD',repo,name,host,flush=True)
   if subprocess.run(cmd).returncode==0:
    partial=target.with_name(name+'.download');assert partial.stat().st_size==info['size'];assert not expected or sha(partial)==expected;partial.replace(target);success=True;break
  assert success,(repo,name)
 (p/'refs/main').write_text(rev)
print('HF_MODELS_VERIFIED',flush=True)
