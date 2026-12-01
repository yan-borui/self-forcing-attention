"""Freeze the files used by the profile and independent scale runs."""

import difflib
import importlib.metadata as meta
import os
import platform
import subprocess
import sys
from pathlib import Path

configured_root = os.environ.get("PROJECT_ROOT")
root = (
    Path(configured_root).resolve()
    if configured_root
    else Path(
        subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=Path(__file__).resolve().parent,
            text=True,
        ).strip()
    )
)
study = root / "runs/profile-bottleneck-20261126"
source = study / "provenance/source"
with (study / "provenance/implementation.patch").open("w") as f:
    for name in (
        "inference.py",
        "pipeline/causal_inference.py",
        "wan/modules/causal_model.py",
    ):
        old = subprocess.check_output(
            ["git", "show", "HEAD:" + name], cwd=root, text=True
        ).splitlines(keepends=True)
        actual = source / name
        if name == "inference.py" and (source / "inference_payload.py").exists():
            actual = source / "inference_payload.py"
        new = actual.read_text().splitlines(keepends=True)
        f.writelines(
            difflib.unified_diff(old, new, fromfile="a/" + name, tofile="b/" + name)
        )
with (study / "environment.txt").open("w") as f:
    f.write(platform.platform() + "\n" + sys.version + "\n")
    for cmd in (
        ["git", "rev-parse", "HEAD"],
        [
            "/usr/lib/wsl/lib/nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv",
        ],
    ):
        f.write(subprocess.check_output(cmd, cwd=root, text=True))
    for pkg in (
        "torch",
        "sageattention",
        "flash-attn",
        "triton",
        "av",
        "torchvision",
        "diffusers",
        "transformers",
    ):
        f.write(f"{pkg}=={meta.version(pkg)}\n")
    for name in (
        "checkpoints/self_forcing_dmd.pt",
        "wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth",
        "wan_models/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth",
    ):
        file = root / name
        f.write(
            f"{name}: {file.stat().st_size} bytes, mtime_ns={file.stat().st_mtime_ns}\n"
        )
