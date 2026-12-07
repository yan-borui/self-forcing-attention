"""One foreground worker under both RTX 4090 locks. Keep all large writes in /data."""

import importlib.metadata as md
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

STUDY = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ["PROJECT_ROOT"])
ASSETS = Path(os.environ["ASSETS"])
SRC = STUDY / "provenance/source"
EVAL = ROOT / ".course/eval"
EARLY = ROOT / "runs/early-repeat-20261205"
SAGE = ASSETS / "sage2-20261207"
V2 = SAGE / "SageAttention-2.2.0"
PY = sys.executable
BASE = [SRC, ASSETS / "taehv"]
V1 = ("native", "sage", "native_tae", "sage_tae")
V2_ROLES = ("sage2", "sage2_early_write", "sage2_tae")
START = time.time()
STOP = min(START + 4 * 3600, int(sys.argv[1])) - 40


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def record_failure(label, note):
    note = re.sub(r"(?i)(token|password|api_key)=\S+", r"\1=[redacted]", note)
    note = re.sub(r"(?i)(https?://)[^/\s]+@", r"\1[redacted]@", note)
    with (STUDY / "FAILED.md").open("a") as f:
        f.write(f"## {label} · {stamp()}\n\n~~~text\n{note}\n~~~\n\n")


def run(label, cmd, *, cwd=SRC, modules=BASE, variables=None, log=None, end=STOP):
    log = log or STUDY / "logs" / f"{label}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join(map(str, modules)), **(variables or {})
    )
    args = list(map(str, cmd))
    print(stamp(), "START", label, "remaining", int(STOP - time.time()), flush=True)
    subprocess.run(["df", "-h", "/", "/data"], check=True)
    command = shlex.join(args)
    log.with_suffix(".cmd").write_text(command + "\n")
    started = time.time()
    limit = min(end, STOP) - started
    if limit <= 0:
        raise TimeoutError(label)
    with log.open("w") as out:
        proc = subprocess.Popen(
            args,
            cwd=cwd,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log.with_suffix(".pid").write_text(str(proc.pid))
        try:
            status = proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            status = 124
            print(f"{label}: time budget exhausted after {limit:.1f}s", file=out)
    wall = time.time() - started
    log.with_suffix(".exit").write_text(f"{status}\n")
    print(stamp(), "END", label, "rc", status, "wall", round(wall, 2), flush=True)
    if status:
        error = log.read_text(errors="replace")
        record_failure(label, f"{command}\nexit={status}\n{error}")
        raise subprocess.CalledProcessError(status, args)


def generate(base, role, seed, prompts="prompts", length=201, end=STOP):
    dest = base / role
    v2 = role in V2_ROLES
    attention = "native" if role.startswith("native") else "sage"
    if role == "sage2_early_write":
        attention = "early_write"
    impl = "sage2" if v2 else attention
    decoder = "taew2_1" if role.endswith("_tae") else "native"
    cfg = "long.yaml" if length == 201 else "short.yaml"
    cmd = [
        PY,
        STUDY / "course/variant.py",
        "--config_path",
        STUDY / "inputs" / cfg,
        "--checkpoint_path",
        "checkpoints/self_forcing_dmd.pt",
        "--use_ema",
        "--num_samples",
        1,
        "--seed",
        seed,
        "--save_with_index",
        "--save_latents",
        "--report_latency",
        "--profile_stages",
        "--profile_self_attention",
        "--output_folder",
        dest / "videos",
        "--data_path",
        STUDY / "inputs" / f"{prompts}.txt",
        "--attention_policy",
        attention,
        "--num_output_frames",
        (length + 3) // 4,
    ]
    run(
        f"{base.name}-{role}",
        cmd,
        modules=[V2, *BASE] if v2 else BASE,
        variables=dict(ATTENTION_IMPL=impl, DECODER=decoder),
        log=dest / "inference.log",
        end=end,
    )


def score(base, roles, seed, count=16, end=STOP):
    modules = [
        STUDY / "provenance",
        EVAL / "length/packages",
        EVAL / "packages",
        EVAL / "VBench",
        SRC,
    ]
    run(
        f"{base.name}-score-{roles[0]}",
        [PY, STUDY / "course/score.py", base, EVAL, seed, count, *roles],
        modules=modules,
        end=end,
    )


def decode(dest, sources, end=STOP):
    for decoder in ("native", "taew2_1"):
        run(
            f"{dest.name}-{decoder}",
            [PY, STUDY / "course/decode.py", decoder, dest, *sources],
            end=end,
        )


def startup(v2):
    end = time.time() + 299
    base = STUDY / ("startup-sage2" if v2 else "startup-vae")
    base.mkdir()
    reference = STUDY / "seed-2028/native" if v2 else EARLY / "seed-2028/native"
    (base / "native").symlink_to(reference, target_is_directory=True)
    if not v2:
        decode(base / "decode", [reference / "videos/0-0_ema.pt"], end)
    role = "sage2" if v2 else "native_tae"
    generate(base, role, 2028, "two" if v2 else "one", end=end)
    score(base, [role], 2028, 2 if v2 else 1, end)


def build():
    cuda = SAGE / "cuda-12.8"
    cmd = [PY, "setup.py", "build_ext", "--inplace", "egg_info"]
    includes = sorted((ROOT / ".course/lib/base/nvidia").glob("*/include"))
    opts = dict(
        CUDA_HOME=str(cuda),
        TORCH_CUDA_ARCH_LIST="8.9",
        MAX_JOBS="3",
        EXT_PARALLEL="1",
        CXX_APPEND_FLAGS="-g0",
        CPATH=os.pathsep.join(map(str, includes)),
    )
    # Only this process sees the private toolchain and build tree.
    started = time.time()
    old = os.environ["PATH"]
    try:
        os.environ["PATH"] = f"{SAGE}/bin:{cuda}/bin:{old}"
        run("compile", cmd, cwd=V2, modules=[], variables=opts, end=started + 895)
    finally:
        os.environ["PATH"] = old
        (STUDY / "provenance/build.json").write_text(
            json.dumps(
                dict(wall_s=time.time() - started, options=opts, release="v2.2.0"),
                indent=2,
            )
        )


def paired(base, roles, seed):
    for role in roles:
        generate(base, role, seed)
    score(base, roles, seed)


def fallback(tae_ok):
    print(stamp(), "FALLBACK SageAttention 1.0.6, seed 2027", flush=True)
    roles = V1 if tae_ok else V1[:2]
    paired(STUDY / "seed-2027", roles, 2027)
    for role in roles:
        generate(STUDY / "profile-81", role, 2027, "three", length=81)


def attempt(label, func, *args):
    try:
        func(*args)
        return True
    except subprocess.CalledProcessError as exc:
        print(stamp(), label, "failed", exc.returncode, flush=True)
    except Exception:
        record_failure(label, traceback.format_exc())
        traceback.print_exc()
    if time.time() >= STOP:
        raise TimeoutError("stage 3 deadline")
    return False


def main():
    (STUDY / "acquired.txt").write_text(stamp() + "\n")
    print(
        stamp(),
        "ACQUIRED",
        "deadline",
        datetime.fromtimestamp(STOP).isoformat(),
        flush=True,
    )
    subprocess.run(["df", "-h", "/", "/data"], check=True)
    subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used",
            "--format=csv",
        ],
        check=True,
    )
    packages = [
        "torch",
        "torchvision",
        "triton",
        "sageattention",
        "flash-attn",
        "diffusers",
        "av",
        "transformers",
        "nvidia-cuda-runtime-cu12",
    ]
    info = {p: md.version(p) for p in packages}
    print(sys.version, info, flush=True)
    if info["sageattention"] != "1.0.6":
        raise RuntimeError("Unexpected base package")
    (STUDY / "provenance/environment.json").write_text(json.dumps(info, indent=2))
    tae_ok = attempt("startup-vae", startup, False)
    base = STUDY / "seed-2028"
    if not attempt("controls", paired, base, V1[:2], 2028):
        return 1
    if tae_ok:
        tae_ok = attempt("lightweight", paired, base, V1[2:], 2028)
    if tae_ok:
        old = ROOT / "runs/length-201-20261124/seed-2026"
        attempt(
            "table-tennis",
            decode,
            STUDY / "table-tennis",
            [old / role / "videos/5-0_ema.pt" for role in V1[:2]],
        )
    ready = attempt("build", build) and attempt("startup-sage2", startup, True)
    if ready:
        ready = attempt(
            "sage2", paired, base, V2_ROLES if tae_ok else V2_ROLES[:2], 2028
        )
    if not ready:
        if not attempt("fallback", fallback, tae_ok):
            return 1
    if md.version("sageattention") != "1.0.6":
        raise RuntimeError("Base package changed")
    print(stamp(), "GPU WORK COMPLETE", "sage2" if ready else "fallback", flush=True)
    return 0 if tae_ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        record_failure("worker", traceback.format_exc())
        raise
