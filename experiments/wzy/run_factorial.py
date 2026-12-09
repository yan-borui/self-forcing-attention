import sys
from pathlib import Path
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from accel import run_batch
from accel.pipeline_accel import build_presets

def build_wzy_presets():
    presets=build_presets()
    base=presets['stacked_balanced']
    for sink in [0,3]:
        for hybrid in [False,True]:
            mode='hybrid' if hybrid else 'uniform'
            name=f'sink{sink}_{mode}'
            presets[name]=replace(base,name=name,sink_size=sink,local_attn_size=12,
                denoising_steps_anchor=[1000,750,500,250] if hybrid else [1000,500,250],
                denoising_steps_late=[1000,500,250],anchor_chunks=4,
                write_policy='periodic_late',attn_backend='sdpa')
    return presets

run_batch.build_presets=build_wzy_presets
if __name__=='__main__':run_batch.main()
