"""Compare two nested BF16 write schedules against the same archived native trajectory."""

import argparse
import csv
import math
import sys
from pathlib import Path

import torch


CONTRASTS = (("sage", "early_write"), ("early_write", "native_write"))
END_FRAMES = (81, 153, 201)
PREFIX_END = 57


def load_latents(study, policy, prompt, seed=2026):
    file = study / f"seed-{seed}" / policy / "videos" / f"{prompt}-0_ema.pt"
    tensor = torch.load(file, weights_only=True, map_location="cpu")
    if tensor.shape != (51, 16, 60, 104) or tensor.dtype != torch.bfloat16:
        raise ValueError(f"Unexpected latent shape or dtype for {file}")
    return tensor


def direction(native, original, changed):
    to_native = native - original
    step = changed - original
    residual = native - changed
    native_norm = torch.linalg.vector_norm(native).item()
    before_sq = torch.dot(to_native, to_native).item()
    after_sq = torch.dot(residual, residual).item()
    step_sq = torch.dot(step, step).item()
    if native_norm == 0:
        raise ValueError("Undefined native-relative latent distance")
    return dict(
        before_relative_l2=math.sqrt(before_sq) / native_norm,
        after_relative_l2=math.sqrt(after_sq) / native_norm,
        displacement_ratio=math.sqrt(step_sq / before_sq) if before_sq else None,
        cosine_to_native=(
            torch.dot(step, to_native).item() / math.sqrt(step_sq * before_sq)
            if step_sq and before_sq
            else None
        ),
        squared_gain=1 - after_sq / before_sq if before_sq else None,
    )


def window_scores(study, source_lines):
    policies = ("sage", "early_write", "native_write")
    frames = {}
    with (study / "summary/frames.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            policy = row["policy"]
            if policy not in policies:
                continue
            prompt = int(row["prompt"])
            if (
                row["scene"] != f"line-{source_lines[prompt]}"
                or int(row["seed"]) != 2026
            ):
                raise ValueError(f"Unexpected prompt or seed at index {prompt}")
            frames[policy, prompt, int(row["frame"])] = float(row["lpips"])
    with (study / "summary/windows.csv").open(encoding="utf-8-sig", newline="") as f:
        published = {
            (r["policy"], int(r["prompt"]), int(r["end"])): float(r["lpips"])
            for r in csv.DictReader(f)
        }
    scores = {}
    for prompt in range(len(source_lines)):
        for policy in policies:
            for end in (PREFIX_END, *END_FRAMES):
                key = policy, prompt, end
                mean = (
                    math.fsum(
                        frames[policy, prompt, f] for f in range(end - 23, end + 1)
                    )
                    / 24
                )
                if end in END_FRAMES and abs(mean - published[key]) > 1e-12:
                    raise ValueError(
                        f"Frame average differs from archived result at {key}"
                    )
                scores[key] = mean
    return scores


def analyze(study):
    source_lines = (study / "provenance/prompt_indices.txt").read_text().splitlines()
    lpips = window_scores(study, source_lines)
    rows = []
    for i, line in enumerate(source_lines):
        latents = {
            policy: load_latents(study, policy, i)
            for policy in ("native", "sage", "early_write", "native_write")
        }
        for end in (PREFIX_END, *END_FRAMES):
            # Block one has 9 decoded frames. Every subsequent 3-latent block has 12.
            block = (end + 3) // 12
            window = slice((block - 2) * 3, block * 3)
            z = {p: t[window].double().flatten() for p, t in latents.items()}
            for original, changed in CONTRASTS:
                if end == PREFIX_END and original != "early_write":
                    continue
                before_lpips = lpips[original, i, end]
                after_lpips = lpips[changed, i, end]
                rows.append(
                    dict(
                        prompt=i,
                        source_line=line,
                        end_frame=end,
                        first_block=block - 1,
                        last_block=block,
                        before=original,
                        after=changed,
                        **direction(z["native"], z[original], z[changed]),
                        before_lpips=before_lpips,
                        after_lpips=after_lpips,
                        lpips_change=after_lpips - before_lpips,
                    )
                )
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    torch.set_num_threads(2)
    analyze(parser.parse_args().study)
