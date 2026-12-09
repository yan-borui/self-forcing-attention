"""Prepare a bounded, reproducible VBench subset without altering official code."""
import collections
import hashlib
import json
from pathlib import Path
import random
import shutil

ROOT = Path('/root/autodl-tmp/self-forcing-attention')
BASE = ROOT / 'experiments/baseline'
OUT = BASE / 'vbench_today'
OUT.mkdir(exist_ok=True)
metadata_path = Path('/root/autodl-tmp/evaluation/VBench/vbench/VBench_full_info.json')
metadata = json.loads(metadata_path.read_text())
full = json.loads((BASE / 'vbench_manifest.json').read_text())
by_prompt = {x['prompt_en']: x for x in metadata}
dimensions = sorted({d for x in metadata for d in x['dimension']})
rng = random.Random(20261208)
pool = [x for x in metadata if 'temporal_flickering' not in x['dimension']]
rng.shuffle(pool)
# Reuse the first three scheduled static prompts, selected by input order, not score.
selected = [x for x in metadata if 'temporal_flickering' in x['dimension']][:3]
counts = collections.Counter(d for x in selected for d in x['dimension'])
while min(counts.get(d, 0) for d in dimensions) < 3:
    best = max(pool, key=lambda x: sum(max(0, 3-counts[d]) for d in x['dimension']))
    assert any(counts[d] < 3 for d in best['dimension'])
    selected.append(best)
    pool.remove(best)
    counts.update(best['dimension'])
assert len(selected) <= 40
while len(selected) < 40:
    best = max(pool, key=lambda x: sum(1/(1+counts[d]) for d in x['dimension']))
    selected.append(best)
    pool.remove(best)
    counts.update(best['dimension'])
selected_set = {x['prompt_en'] for x in selected}
selected = [x for x in metadata if x['prompt_en'] in selected_set]
jobs = [x for x in full['jobs'] if x['prompt'] in selected_set]
assert len(selected_set) == 40 and len(jobs) == 260
assert len(counts) == 16 and min(counts.values()) >= 3
assert sum('temporal_flickering' in x['dimension'] for x in selected) == 3
for x in selected:
    assert x == by_prompt[x['prompt_en']]
selection = dict(label='VBench 40-prompt subset; not full Table 1 reproduction',
                 selection_seed=20261208, selection_rule='first three static prompts for reuse; deterministic shuffled greedy dimension coverage, minimum three prompts per dimension, filled to forty',
                 source_metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
                 prompt_count=40, video_count=260, dimension_prompt_counts=dict(sorted(counts.items())),
                 jobs=jobs)
for name, data in [('selection.json', selection), ('metadata.json', selected)]:
    p = OUT / name
    if p.exists():
        assert json.loads(p.read_text()) == data, f'Immutable selection changed: {p}'
    else:
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2))
(OUT/'prompts.txt').write_text('\n'.join(x['prompt_en'] for x in selected)+'\n')

# Keep the previously audited full-run wrapper intact and make a separate adapter.
source = (BASE/'vbench_generate.py').read_text()
source = source.replace("output = ROOT / 'videos/vbench_dmd'", "output = ROOT / 'videos/vbench_today'")
source = source.replace("records = ROOT / 'experiments/baseline/vbench_records'", "records = ROOT / 'experiments/baseline/vbench_today/records'")
source = source.replace('    jobs = make_jobs()\n', "    selection = json.loads((ROOT/'experiments/baseline/vbench_today/selection.json').read_text())\n    jobs = selection['jobs']\n")
source = source.replace("ROOT / 'experiments/baseline/vbench_manifest.json'", "ROOT / 'experiments/baseline/vbench_today/manifest.json'")
source = source.replace("'sampling': 'batch size 1; first 5 per unique prompt, then 20 extra per flicker prompt'", "'sampling': '40-prompt subset; batch one; five samples, twenty-five for three static prompts'")
needle = '    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)'
source = source.replace(needle, "    old = json.loads((ROOT/'experiments/baseline/vbench_manifest.json').read_text())\n    for field in ('commit', 'sources', 'weights', 'environment'):\n        assert provenance[field] == old['provenance'][field], 'Cannot reuse videos after provenance change: '+field\n" + needle)
(BASE/'vbench_today_generate.py').write_text(source)

videos = ROOT/'videos/vbench_today'
records = OUT/'records'
videos.mkdir(exist_ok=True)
records.mkdir(exist_ok=True)
reused = 0
for job in jobs:
    key = f"{job['prompt_index']:04d}-{job['sample_index']:02d}"
    record = BASE/'vbench_records'/f'{key}.json'
    original = ROOT/'videos/vbench_dmd'/job['filename']
    if not record.exists():
        continue
    saved = json.loads(record.read_text())
    assert saved['job'] == job
    assert hashlib.sha256(original.read_bytes()).hexdigest() == saved['sha256']
    target = videos/job['filename']
    if not target.exists():
        target.hardlink_to(original)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == saved['sha256']
    shutil.copy2(record, records/record.name)
    reused += 1

evaluator = (BASE/'evaluate_dimension.py').read_text()
evaluator = evaluator.replace("meta=repo/'vbench/VBench_full_info.json'", "meta=Path('/root/autodl-tmp/self-forcing-attention/experiments/baseline/vbench_today/metadata.json')")
evaluator = evaluator.replace('provenance=dict(dimension=a.dimension,mode=mode,metadata=file_hash(meta),', "provenance=dict(dimension=a.dimension,mode=mode,scope='40-prompt subset, not full VBench',metadata=file_hash(meta),")
(BASE/'evaluate_today_dimension.py').write_text(evaluator)

validator = '''import hashlib,json
from pathlib import Path
r=Path('/root/autodl-tmp/self-forcing-attention')
b=r/'experiments/baseline/vbench_today'
m=json.loads((b/'manifest.json').read_text())
s=json.loads((b/'selection.json').read_text())
assert m['jobs']==s['jobs'] and len(m['jobs'])==260
for j in m['jobs']:
 k=f"{j['prompt_index']:04d}-{j['sample_index']:02d}"
 a=json.loads((b/'records'/f'{k}.json').read_text())
 assert a['job']==j
 assert hashlib.sha256((r/'videos/vbench_today'/j['filename']).read_bytes()).hexdigest()==a['sha256']
print('SUBSET_VALIDATED',len(m['jobs']))
'''
(BASE/'validate_today_set.py').write_text(validator)
plan = '''# Same-day VBench subset execution plan

Goal: complete Steps 8 and 9 at a small, disclosed scale on the RTX 3090 today.
User direction: full generation is unnecessary; finish generation and evaluation today.
Decision: 40 official prompts, at least 3 per dimension, 5 samples each; 3 flicker prompts have 25 samples each. Total 260 videos. This is an exploratory subset, not the paper's Table 1 benchmark.
Alternatives: first N prompts fail dimension coverage; full benchmark exceeds today's budget.

- [x] Stop full generation and its waiting evaluator; preserve outputs.
- [x] Fix metadata and selection seed, preserving official semantic labels and original/expanded prompt pairs.
- [x] Reuse only videos whose jobs, source, weights, environment and hashes match.
- [ ] Run bounded generation in tmux and verify all 260 records and video hashes.
- [ ] Run all 16 official dimensions using subset metadata, applying the official static filter before flicker evaluation.
- [ ] Record per-dimension scores, scored counts, timings and any failures. Only aggregate all 16 passing dimensions, prominently labeled SUBSET ONLY.

Checks: exactly 40 unique prompts, 260 unique jobs, all 16 dimensions >=3 prompts, immutable selection, no altered original model/evaluation source. If static filtering yields fewer than 5 usable samples, report the shortage; never fake completeness. Keep original full-run files for future resumption.
'''
(ROOT/'docs/superpowers/plans/2026-12-08-vbench-today.md').write_text(plan)
(OUT/'README.txt').write_text(plan)
print(json.dumps(dict(prompt_count=40, total=260, reused=reused, remaining=260-reused, coverage=dict(counts)), ensure_ascii=False))
