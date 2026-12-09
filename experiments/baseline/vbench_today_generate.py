"""Run the unchanged official inference entrypoint with resumable, batch-one VBench jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
from provenance import file_hash
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def make_jobs():
    raw = (ROOT / 'prompts/vbench/all_dimension.txt').read_text().splitlines()
    extended = (ROOT / 'prompts/vbench/all_dimension_extended.txt').read_text().splitlines()
    assert len(raw) == len(extended)
    metadata = json.loads(Path('/root/autodl-tmp/evaluation/VBench/vbench/VBench_full_info.json').read_text())
    assert set(raw) == {x['prompt_en'] for x in metadata}
    flicker = {x['prompt_en'] for x in metadata if 'temporal_flickering' in x['dimension']}
    # Original inference overwrites duplicate prompt filenames; keep its last occurrence explicitly.
    last = {p: i for i, p in enumerate(raw)}
    jobs = []
    for extra in (False, True):
        for p, i in last.items():
            if extra and p not in flicker:
                continue
            for sample in (range(5, 25) if extra else range(5)):
                name = f'{p}-{sample}.mp4'
                assert '/' not in name and len(name.encode()) <= 255
                jobs.append(dict(prompt=p, extended=extended[i], prompt_index=i, sample_index=sample,
                                 seed=i * 25 + sample, filename=name))
    assert len({j['filename'] for j in jobs}) == len(jobs)
    return jobs


def validate_video(path):
    import av
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        assert float(stream.average_rate) == 16
        count = 0
        for frame in video.decode(video=0):
            assert (frame.width, frame.height) == (832, 480)
            count += 1
        assert count == 81, (path, count)
    assert path.stat().st_size > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    output = ROOT / 'videos/vbench_today'
    records = ROOT / 'experiments/baseline/vbench_today/records'
    selection = json.loads((ROOT/'experiments/baseline/vbench_today/selection.json').read_text())
    jobs = selection['jobs']
    print('Checking source and model fingerprints before accepting completed jobs...', flush=True)
    tracked = subprocess.check_output(['git','ls-files','-z'],text=True).split('\0')
    source_hashes = {x:file_hash(ROOT/x) for x in tracked if x and (ROOT/x).is_file()}
    weights = [ROOT/'checkpoints/self_forcing_dmd.pt'] + [x for x in (ROOT/'wan_models/Wan2.1-T2V-1.3B').rglob('*') if x.is_file() and '.cache' not in x.parts]
    provenance = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                      sources=source_hashes, weights={str(x.relative_to(ROOT)):file_hash(x) for x in weights},
                      environment=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),
                      wrapper_sha256=file_hash(__file__))
    manifest = {'provenance':provenance,'jobs': jobs, 'seed_rule': '25 * original_prompt_index + sample_index',
                'duplicate_rule': 'last occurrence, matching final files from official inference',
                'sampling': '40-prompt subset; batch one; five samples, twenty-five for three static prompts',
                'source_commit': provenance['commit']}
    old = json.loads((ROOT/'experiments/baseline/vbench_manifest.json').read_text())
    for field in ('commit', 'sources', 'weights', 'environment'):
        assert provenance[field] == old['provenance'][field], 'Cannot reuse videos after provenance change: '+field
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)
    manifest_path = ROOT / 'experiments/baseline/vbench_today/manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest, 'Manifest changed; do not mix runs.'
    else:
        manifest_path.write_text(manifest_text)
    todo = []
    for job in jobs:
        key = f"{job['prompt_index']:04d}-{job['sample_index']:02d}"
        record = records / f'{key}.json'
        target = output / job['filename']
        if record.exists() and target.exists():
            saved = json.loads(record.read_text())
            assert saved['job'] == job
            assert saved['sha256'] == hashlib.sha256(target.read_bytes()).hexdigest(), target
            continue
        todo.append(job)
    print(json.dumps(dict(total=len(jobs), complete=len(jobs)-len(todo), pending=len(todo))), flush=True)
    if args.dry_run or not todo:
        return
    if args.limit:
        todo = todo[:args.limit]
    output.mkdir(parents=True, exist_ok=True)
    records.mkdir(parents=True, exist_ok=True)
    import torch
    import torchvision.io
    import utils.dataset
    from utils.misc import set_seed
    original_write = torchvision.io.write_video
    started = {}

    class ExpandedDataset(torch.utils.data.Dataset):
        def __init__(self, prompt_path, extended_prompt_path=None):
            assert Path(prompt_path).resolve() == ROOT / 'prompts/vbench/all_dimension.txt'
        def __len__(self):
            return len(todo)
        def __getitem__(self, idx):
            job = todo[idx]
            set_seed(job['seed'])
            started[idx] = time.monotonic()
            print('VBENCH_BEGIN ' + json.dumps({k: job[k] for k in ('prompt_index','sample_index','seed')}), flush=True)
            return dict(prompts=job['prompt'], extended_prompts=job['extended'], idx=idx)

    def write_verified(filename, video_array, fps, **kwargs):
        idx = int(Path(filename).name.split('-')[0])
        job = todo[idx]
        target = output / job['filename']
        temporary = output / (target.stem + '.partial.mp4')
        original_write(str(temporary), video_array, fps, **kwargs)
        validate_video(temporary)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        temporary.replace(target)
        result = dict(job=job, sha256=digest, bytes=target.stat().st_size,
                      seconds_including_encode_and_check=time.monotonic()-started[idx])
        key = f"{job['prompt_index']:04d}-{job['sample_index']:02d}"
        record = records / f'{key}.json'
        temp_record = record.with_suffix('.tmp')
        temp_record.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        temp_record.replace(record)
        print('VBENCH_DONE ' + json.dumps(dict(index=idx+1, run_total=len(todo), **{k:result[k] for k in ('seconds_including_encode_and_check','bytes')})), flush=True)

    utils.dataset.TextDataset = ExpandedDataset
    torchvision.io.write_video = write_verified
    sys.argv = ['inference.py', '--config_path', 'configs/self_forcing_dmd.yaml',
                '--checkpoint_path', 'checkpoints/self_forcing_dmd.pt',
                '--data_path', 'prompts/vbench/all_dimension.txt',
                '--extended_prompt_path', 'prompts/vbench/all_dimension_extended.txt',
                '--output_folder', str(output), '--num_output_frames', '21',
                '--num_samples', '1', '--seed', '0', '--save_with_index', '--use_ema']
    runpy.run_path(str(ROOT / 'inference.py'), run_name='__main__')

if __name__ == '__main__':
    main()
