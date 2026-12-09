from pathlib import Path
import json,os,time,hashlib,subprocess
import open_clip,lpips
from transformers import AutoModel
from huggingface_hub import HfApi
b=Path('/root/autodl-tmp/self-forcing-attention/experiments/wzy')
print('OPENCLIP_CONFIG',open_clip.get_pretrained_cfg('ViT-L-14','openai'),flush=True)
model,_,_=open_clip.create_model_and_transforms('ViT-L-14',pretrained='openai')
print('OPENCLIP_LOADED',flush=True);del model
revision='f205d5d8e640a89a2b8ef0369670dfc37cc07fc2'
model=AutoModel.from_pretrained('facebook/dino-vitb16',revision=revision)
print('DINO_LOADED',revision,flush=True);del model
marker=b.parents[1]/'logs/wzy/alex_model.exit'
while not marker.exists():time.sleep(5)
assert marker.read_text().strip()=='0'
model=lpips.LPIPS(net='alex').eval()
print('LPIPS_LOADED',flush=True);del model
(b/'eval-models.json').write_text(json.dumps(dict(dino_revision=revision,clip_model='ViT-L-14',clip_pretrained='openai',lpips='alex v0.1',hf_home=os.environ['HF_HOME'],torch_home=os.environ['TORCH_HOME']),indent=2))

manifest=json.loads((b/'eval-models.json').read_text())
manifest['hf_sources']=json.loads((b/'eval-hf-sources.json').read_text(encoding='utf-8-sig'))
manifest['environment']=subprocess.check_output([__import__('sys').executable,'-m','pip','freeze'],text=True)
p=Path(os.environ['TORCH_HOME'])/'hub/checkpoints/alexnet-owt-7be5be79.pth'
manifest['alexnet_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
(b/'eval-models.json').write_text(json.dumps(manifest,indent=2))
