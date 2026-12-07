"""Prepare the isolated CUDA header and the 4-prompt resident-text variant."""

import difflib
import re
import shutil
import sys
import tarfile
from pathlib import Path

BATCH = Path(__file__).resolve().parents[1]
OUT = BATCH / "repairs"
OLD = Path("/data/vae-sage2-20261207")
CUDA = Path("/data/video-inference-assets/sage2-20261207/cuda-12.8")


def record(before, after, name):
    return "".join(
        difflib.unified_diff(
            before.splitlines(True), after.splitlines(True), "a/" + name, "b/" + name
        )
    )


def header():
    name = "include/crt/math_functions.h"
    target = CUDA / name
    assert target.resolve() == target
    src = target.read_text()
    fixed, count = re.subn(
        r"(?m)^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ .+?\b(?:sinpi|cospi)f?\((?:double|float) x\)) noexcept \(true\);$",
        r"\1;",
        src,
    )
    assert count == 4 and fixed == target.with_suffix(".h.upstream").read_text()
    (OUT / "math_functions.h.before").write_text(src)
    (OUT / "cuda.patch").write_text(record(src, fixed, name))
    target.write_text(fixed)
    print(
        "CUDA 12.8 header matches the isolated upstream copy after exactly four edits"
    )


def light_load(dest):
    # B's T5 loader avoids a 21 GiB intermediate FP32 copy before BF16 placement.
    shutil.copytree(OLD / "provenance/source", dest, symlinks=True)
    name = "utils/wan_wrapper.py"
    with tarfile.open(BATCH / "inputs/accel.tar") as tar:
        original = tar.extractfile(name).read()
    assert original == (dest / name).read_bytes()
    adapted = (BATCH / "src" / name).read_text()
    assert (dest / name).resolve() == dest / name
    (dest / name).write_text(adapted)
    (OUT / "loader.patch").write_text(record(original.decode(), adapted, name))


def resident():
    dest = OUT / "source"
    light_load(dest)
    changes = [
        (
            "inference_payload.py",
            "import argparse",
            "import signal\nsignal.alarm(288)\nimport argparse",
        ),
        (
            "inference_payload.py",
            "low_memory = get_cuda_free_memory_gb(gpu) < 40",
            "low_memory = False",
        ),
        (
            "inference_payload.py",
            "            if args.save_latents:",
            "            if idx == 0:\n"
            "                from inspect_video import inspect\n"
            "                smoke = inspect(output_path)\n"
            "                print('Warm-up smoke:', smoke, flush=True)\n"
            "                assert smoke['black_frames'] == smoke['green_frames'] == 0\n"
            "                signal.alarm(0)\n"
            "            if args.save_latents:",
        ),
        (
            "pipeline/causal_inference.py",
            "        decode_start = self._stage_mark()",
            "        # No subsequent block reads this clip's KV. Release before the RGB peak.\n"
            "        self.kv_cache1 = self.crossattn_cache = None\n"
            "        decode_start = self._stage_mark()",
        ),
    ]
    diff = ""
    for name, old, new in changes:
        file = dest / name
        assert file.resolve() == file
        src = file.read_text()
        assert src.count(old) == 1
        revised = src.replace(old, new)
        compile(revised, name, "exec")
        file.write_text(revised)
        diff += record(src, revised, name)
    (OUT / "resident.patch").write_text(diff)
    prompts = (OLD / "inputs/prompts.txt").read_text().splitlines()
    (OUT / "four.txt").write_text("\n".join(prompts[:4]) + "\n")
    print("Resident T5, prompt indices 0..3, original random stream")


if __name__ == "__main__":
    if sys.argv[1] == "header":
        header()
    elif sys.argv[1] == "sage":
        light_load(OUT / "sage_source")
    elif sys.argv[1] == "resident":
        resident()
