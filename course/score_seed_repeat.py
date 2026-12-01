"""Score the second process seed against its own native reference using the archived scorer."""

import csv
import json
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median

import av
import lpips
import numpy as np
import torch

from scale_summary import signed_rank_p
from score_length import ENDPOINTS, N_FRAMES, fidelity, write_rows
from summarize_pilot import TIMING, video_path


WRITE = "native_write"
LAST = "native_last_denoise"
ROLES = ("native", WRITE, LAST)


def video_metadata(base, lines):
    rows = []
    for role in ROLES:
        log = (base / role / "inference.log").read_text(errors="replace")
        timings = TIMING.findall(log)
        if [int(row[0]) for row in timings] != list(range(len(lines))):
            raise ValueError(f"Incomplete or reordered timings for {role}")
        for idx, (_, seconds, peak, _) in enumerate(timings):
            filename = video_path(base, role, idx)
            with av.open(str(filename)) as container:
                stream = container.streams.video[0]
                geometry = (
                    stream.frames,
                    stream.width,
                    stream.height,
                    stream.average_rate,
                )
            if geometry != (N_FRAMES, 832, 480, 16):
                raise ValueError(f"Unexpected stream {geometry} for {filename}")
            rows.append(
                dict(
                    seed=2027,
                    prompt=idx,
                    scene=f"line-{lines[idx]}",
                    policy=role,
                    frames=N_FRAMES,
                    width=832,
                    height=480,
                    fps=16,
                    seconds=float(seconds),
                    peak_mib=float(peak),
                )
            )
    return rows


def tail_differences(rows, seed, lines):
    pairs = {}
    for row in rows:
        if int(row["end"]) != 201 or row["policy"] not in (WRITE, LAST):
            continue
        idx = int(row["prompt"])
        key = (idx, row["policy"])
        if (
            int(row["seed"]) != seed
            or not 0 <= idx < len(lines)
            or row["scene"] != f"line-{lines[idx]}"
            or key in pairs
        ):
            raise ValueError(
                f"Unmatched prompt or duplicate tail window for {key}, seed {seed}"
            )
        pairs[key] = float(row["lpips"])
    return [pairs[idx, WRITE] - pairs[idx, LAST] for idx in range(len(lines))]


def paired_summary(previous, windows, lines):
    with (previous / "summary/windows.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        first = tail_differences(csv.DictReader(handle), 2026, lines)
    second = tail_differences(windows, 2027, lines)
    rows = []
    for idx, (a, b) in enumerate(zip(first, second)):
        direction = (
            "tie"
            if a == 0 or b == 0
            else ("same" if (a < 0) == (b < 0) else "reversed")
        )
        rows.append(
            dict(
                prompt=idx,
                source_line=lines[idx],
                delta_2026=a,
                delta_2027=b,
                mean_delta=(a + b) / 2,
                direction=direction,
            )
        )
    stats = {}
    for seed, differences in ((2026, first), (2027, second)):
        stats[str(seed)] = dict(
            n=len(lines),
            median_delta=median(differences),
            write_wins=sum(d < 0 for d in differences),
            last_wins=sum(d > 0 for d in differences),
            ties=differences.count(0),
            p_two_sided=signed_rank_p(differences),
        )
    across = {
        key: sum(row["direction"] == key for row in rows)
        for key in ("same", "reversed", "tie")
    }
    across["median_of_prompt_means"] = median(row["mean_delta"] for row in rows)
    return rows, dict(
        frames=[178, 201],
        delta="native_write minus native_last_denoise",
        metric="LPIPS AlexNet 0.1 to same-seed native",
        by_seed=stats,
        across_seeds=across,
    )


@torch.inference_mode()
def main(study, previous):
    lines = (study / "provenance/prompt_indices.txt").read_text().splitlines()
    for filename in ("prompts.txt", "long.yaml", "provenance/prompt_indices.txt"):
        if (study / filename).read_bytes() != (previous / filename).read_bytes():
            raise ValueError(f"Paired input differs: {filename}")
    if len(lines) != 16 or len(set(lines)) != 16:
        raise ValueError("Expected 16 distinct source lines")
    base = study / "seed-2027"
    videos = video_metadata(base, lines)
    device = torch.device("cuda:0")
    metric = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to(device)
    print(
        f"LPIPS package {version('lpips')}; GPU {torch.cuda.get_device_name(device)}",
        flush=True,
    )
    frames, windows = [], []
    for idx, line in enumerate(lines):
        reference = video_path(base, "native", idx)
        for role in (WRITE, LAST):
            print(f"Scoring line {line}, {role}", flush=True)
            mse, perceptual = fidelity(
                reference, video_path(base, role, idx), metric, device
            )
            common = dict(seed=2027, scene=f"line-{line}", policy=role, prompt=idx)
            frames.extend(
                dict(common, frame=i + 1, mse=e, lpips=d)
                for i, (e, d) in enumerate(zip(mse, perceptual))
            )
            for end in ENDPOINTS:
                windows.append(
                    dict(
                        common,
                        end=end,
                        lpips=float(np.mean(perceptual[end - 24 : end])),
                    )
                )
    per_prompt, stats = paired_summary(previous, windows, lines)
    out = study / "summary"
    out.mkdir(exist_ok=True)
    for name, rows in (
        ("videos", videos),
        ("frames", frames),
        ("windows", windows),
        ("per_prompt", per_prompt),
    ):
        temp = out / f"{name}.tmp"
        write_rows(temp, rows)
        temp.replace(out / f"{name}.csv")
    temp = out / "paired_stats.tmp"
    temp.write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(out / "paired_stats.json")


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
