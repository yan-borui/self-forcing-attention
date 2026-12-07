"""Record versions and verify that the evaluation entry points are unmodified."""

import importlib.metadata as md
import json
import platform
import subprocess
import sys
import tarfile
from pathlib import Path

from inputs import HERE, VAES

packages = [
    "torch",
    "torchvision",
    "triton",
    "flash-attn",
    "sageattention",
    "nvidia-cuda-runtime-cu12",
    "diffusers",
    "av",
    "transformers",
    "open_clip_torch",
    "huggingface_hub",
    "timm",
    "safetensors",
    "lpips",
    "scipy",
    "numpy",
    "pillow",
]
originals = [
    "accel/eval_utils.py",
    "accel/eval_ybr_videos.py",
    "accel/eval_accel.py",
    "accel/prompts_scale201.txt",
]
with tarfile.open(HERE / "inputs/accel.tar") as tar:
    for name in originals:
        assert tar.extractfile(name).read() == (HERE / "src" / name).read_bytes()
assets = Path("/data/video-inference-assets/accel-4090-20261207/hf/hub")
record = dict(
    source="origin/accel@95525ef3a63c5e290d4e8ee5ea419ba496a8876b",
    unchanged=originals,
    python=sys.version,
    os=platform.platform(),
    gpu=subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
        text=True,
    ).strip(),
    packages={p: md.version(p) for p in packages},
    checkpoints=(VAES / "provenance/models.txt").read_text().splitlines(),
    taehv_revision=(VAES / "provenance/taehv-revision.txt").read_text().strip(),
    hf_models={
        k.name: (k / "refs/main").read_text().strip() for k in assets.glob("models--*")
    },
    omp_threads=4,
    skip_vlm=True,
)
assert record["packages"]["sageattention"] == "1.0.6"
(HERE / "provenance/environment.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
