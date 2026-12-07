"""Paired clip metrics using the same VBench, LPIPS and MP4 path as early-repeat."""

import json
import math
import re
import sys
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch

from score_length import fidelity, latent_frames, measure, models
from summarize_pilot import OPERATOR, TIMING, frames, video_path

DECODER_CONTROL = {"native_tae": "native", "sage_tae": "sage", "sage2_tae": "sage2"}
STAGES = re.compile(r"prompt=(\d+) stage=(\w+) seconds=([\d.]+)")


def decide(base, role, count):
    cases = [
        json.loads((base / "clips" / f"{i}-{role}.json").read_text())
        for i in range(count)
    ]
    rows = [case["video"] for case in cases]
    result = dict(
        policy=role,
        samples=rows,
        first_chunk_l2=[c["chunks"][0]["relative_l2"] for c in cases],
    )
    valid = all(r["black_frames"] == r["green_frames"] == 0 for r in rows)
    if role == "native_tae":
        valid &= rows[0]["same_attention_prefix"] == 17
    else:
        # Compare the same second prompt after warm-up in all three processes.
        controls = base.parent / "seed-2028"
        seconds = {
            p: timings(controls / p)[1]["attention_s"] for p in ("native", "sage")
        }
        result["warm_attention_s"] = {**seconds, role: rows[1]["attention_s"]}
        valid &= rows[1]["attention_s"] < min(seconds.values())
    result["passed"] = valid
    (base / "decision.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("CHECK", json.dumps(result, allow_nan=False), flush=True)
    if not valid:
        raise SystemExit(20)


def timings(folder):
    log = (folder / "inference.log").read_text(errors="replace")
    data = {
        int(i): dict(seconds=float(t), peak_mib=float(p), reserved_mib=float(r))
        for i, t, p, r in TIMING.findall(log)
    }
    for i, role, n, ms in OPERATOR.findall(log):
        data[int(i)][role + "_attn_s"] = float(ms) / 1000
        data[int(i)][role + "_calls"] = int(n)
    for i, stage, t in STAGES.findall(log):
        data[int(i)][stage + "_s"] = float(t)
    for row in data.values():
        row["attention_s"] = sum(
            row[k + "_attn_s"] for k in ("denoise", "last_denoise", "write")
        )
    return data


def color_stats(filename):
    samples = (
        np.asarray([f[::8, ::8].mean(axis=(0, 1)) for f in frames(filename)]) / 255.0
    )
    if samples.shape != (201, 3):
        raise ValueError((filename, samples.shape))
    lum = samples @ [0.2126, 0.7152, 0.0722]
    r, g, b = samples.T
    return dict(
        red=float(r.mean()),
        green=float(g.mean()),
        blue=float(b.mean()),
        mean_luma=float(lum.mean()),
        min_luma=float(lum.min()),
        black_frames=int((samples.max(1) < 2 / 255).sum()),
        green_frames=int(((g > 0.5) & (np.maximum(r, b) < 0.05)).sum()),
    )


def prefix(a, b):
    for idx, (x, y) in enumerate(zip(a.split(3), b.split(3))):
        if not torch.equal(x, y):
            return idx
    return len(a) // 3


def paired_metrics(base, role, idx, nets, device, case):
    candidate = video_path(base, role, idx)
    result = color_stats(candidate)
    result["same_attention_prefix"] = None
    result["same_attention_tail_lpips"] = None
    result["same_attention_tail_psnr"] = None
    result["write_control_prefix"] = None
    if role in DECODER_CONTROL:
        control = DECODER_CONTROL[role]
        ref = video_path(base, control, idx)
        result["same_attention_prefix"] = prefix(
            latent_frames(ref), latent_frames(candidate)
        )
        if control == "native":
            tail = case["windows"][-1]
            lpips, psnr = tail["lpips"], tail["psnr_db"]
        else:
            mse, perceptual = fidelity(ref, candidate, nets[-1], device)
            lpips, psnr = mean(perceptual[-24:]), -10 * math.log10(mean(mse[-24:]))
        result.update(same_attention_tail_lpips=lpips, same_attention_tail_psnr=psnr)
    if role == "sage2_early_write":
        ref = video_path(base, "sage2", idx)
        result["write_control_prefix"] = prefix(
            latent_frames(ref), latent_frames(candidate)
        )
    return result


@torch.inference_mode()
def main(base, assets, seed, count, roles):
    lines = (base.parent / "inputs/prompt_indices.txt").read_text().splitlines()
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    device = torch.device("cuda:0")
    nets = models(assets, device)
    out = base / "clips"
    out.mkdir(exist_ok=True)
    for role in roles:
        timed = timings(base / role)
        for idx in range(count):
            dest = out / f"{idx}-{role}.json"
            if dest.exists():
                continue
            print(f"MEASURE {seed} {idx} {role}", flush=True)
            case = measure(base, role, idx, f"line-{lines[idx]}", seed, device, nets)
            row = case["video"]
            row.update(timed[idx])
            row.update(paired_metrics(base, role, idx, nets, device, case))
            tail = case["windows"][-1]
            row.update(tail_lpips=tail["lpips"], tail_psnr=tail["psnr_db"])
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(case, allow_nan=False))
            tmp.replace(dest)
            print(json.dumps(row, allow_nan=False), flush=True)
    if base.name.startswith("startup-"):
        decide(base, roles[0], count)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        int(sys.argv[3]),
        int(sys.argv[4]),
        sys.argv[5:],
    )
