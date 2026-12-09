import difflib,json,subprocess,re
from pathlib import Path
b=Path('experiments/wzy'); out=b/'historical_prompt_inputs';out.mkdir(exist_ok=True)
paths=subprocess.check_output(['git','ls-tree','-r','--name-only','origin/ybr'],text=True).splitlines()
paths=[p for p in paths if p.startswith('results/') and p.endswith('.txt') and 'prompt' in p.lower() and 'indices' not in p]
norm=lambda s:' '.join(re.sub(r'^\d+\s*:\s*','',s).lower().split())
history=[]
for path in paths:
 text=subprocess.check_output(['git','show','origin/ybr:'+path],text=True)
 (out/path.replace('/','__')).write_text(text)
 history.extend((path,p.strip()) for p in text.splitlines() if len(p.strip())>40)
selected=(b/'heldout8.candidate.txt').read_text().splitlines()
rows=[]
for i,p in enumerate(selected):
 scores=sorted([(difflib.SequenceMatcher(None,norm(p).split(),norm(q).split(),autojunk=False).ratio(),path,q) for path,q in history],reverse=True)
 rows.append(dict(index=i,exact_matches=[path for path,q in history if norm(p)==norm(q)],nearest=[dict(similarity=x,path=path,prompt=q) for x,path,q in scores[:3]]))
a=dict(branch_revision=subprocess.check_output(['git','rev-parse','origin/ybr'],text=True).strip(),files=paths,history_entries=len(history),selected=rows,scope='Public archived prompt text inputs only; unarchived pilot history cannot be verified; lexical similarity is not semantic proof.')
(b/'heldout_audit.json').write_text(json.dumps(a,ensure_ascii=False,indent=2))
print(json.dumps(a,ensure_ascii=False,indent=2))
