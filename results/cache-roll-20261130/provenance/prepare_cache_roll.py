"""Freeze the cache-layout comparison beside the completed terminal-write study."""

import argparse
import ast
import difflib
import importlib.metadata as metadata
import shutil
import subprocess
from pathlib import Path


FILES = ("inference.py", "pipeline/causal_inference.py", "wan/modules/causal_model.py")


def prepare(root, package, name):
    runs = (root / "runs").resolve()
    study = (runs / name).resolve()
    if study.parent != runs:
        raise ValueError("The study must be a new, direct child of runs")
    previous = runs / "terminal-write-20261130"
    frozen = previous / "provenance"
    provenance = study / "provenance"
    study.mkdir()
    provenance.mkdir()
    source = provenance / "source"
    shutil.copytree(
        frozen / "source",
        source,
        symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copyfile(previous / "long.yaml", study / "long.yaml")
    selected = (
        (runs / "length-201-20261124/seed-2026/prompts.txt")
        .read_text()
        .splitlines()[:4]
    )
    (study / "prompts.txt").write_text("\n".join(selected) + "\n")
    (study / "profile-prompts.txt").write_text("\n".join(selected[:2]) + "\n")
    revision = (frozen / "upstream_revision.txt").read_text().strip()
    for name in ("upstream_revision.txt", "models.txt", "measure_terminal.py"):
        shutil.copyfile(frozen / name, provenance / name)
    with (provenance / "implementation.patch").open("w") as patch:
        for name in FILES:
            target = source / name
            if target.is_symlink() or not target.resolve().is_relative_to(
                source.resolve()
            ):
                raise ValueError(f"Would write outside the new source snapshot: {name}")
            updated = (package / name).read_text(encoding="utf8")
            ast.parse(updated)
            target.write_text(updated, encoding="utf8")
            original = subprocess.check_output(
                ["git", "show", f"{revision}:{name}"], cwd=root, text=True
            )
            patch.writelines(
                difflib.unified_diff(
                    original.splitlines(True),
                    updated.splitlines(True),
                    fromfile=f"a/{name}",
                    tofile=f"b/{name}",
                )
            )
    for name in ("run_cache_roll.sh", "measure_cache_roll.py", "prepare_cache_roll.py"):
        (provenance / name).write_text(
            (package / "course" / name).read_text(encoding="utf8"), encoding="utf8"
        )
    subprocess.run(["bash", "-n", str(provenance / "run_cache_roll.sh")], check=True)
    hardware = subprocess.check_output(
        [
            "/usr/lib/wsl/lib/nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv",
        ],
        text=True,
    )
    packages = (
        "torch",
        "torchvision",
        "sageattention",
        "flash-attn",
        "triton",
        "av",
        "diffusers",
        "transformers",
    )
    (provenance / "environment.txt").write_text(
        hardware + "".join(f"{key}=={metadata.version(key)}\n" for key in packages)
    )
    print(study)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("name")
    args = parser.parse_args()
    prepare(args.root.resolve(), args.package.resolve(), args.name)
