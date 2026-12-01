"""Compare saved video latents, decoded MP4 frames and paired pipeline times."""

import argparse
import csv
import re
from itertools import zip_longest
from pathlib import Path

import av
import numpy as np
import torch


TIMING = re.compile(
    r"prompt=(\d+) pipeline_seconds=([\d.]+) peak_allocated_mib=([\d.]+)"
)


def timing(folder):
    log = (folder / "inference.log").read_text(errors="replace")
    return {int(i): (float(s), float(mib)) for i, s, mib in TIMING.findall(log)}


def measure(study):
    labels = ("keep", "omit")
    groups = [timing(study / label) for label in labels]
    count = len((study / "prompts.txt").read_text().splitlines())
    if any(set(g) != set(range(count)) for g in groups):
        raise ValueError("Missing or unpaired prompt timings.")
    rows = []
    for i in range(count):
        stems = [study / label / "videos" / f"{i}-0_ema" for label in labels]
        a, b = [
            torch.load(f.with_suffix(".pt"), weights_only=True, map_location="cpu")
            for f in stems
        ]
        if not (
            a.shape == b.shape == (51, 16, 60, 104)
            and a.dtype == b.dtype == torch.bfloat16
        ):
            raise ValueError(f"Unexpected latent metadata for prompt {i}")
        equal_blocks = sum(torch.equal(x, y) for x, y in zip(a.split(3), b.split(3)))
        delta = (b.float() - a.float()).norm().item() / a.float().norm().item()
        frames_equal = 0
        max_pixel_difference = 0
        absolute_difference = 0
        frames = 0
        with (
            av.open(str(stems[0].with_suffix(".mp4"))) as first,
            av.open(str(stems[1].with_suffix(".mp4"))) as second,
        ):
            for x, y in zip_longest(first.decode(video=0), second.decode(video=0)):
                if (
                    x is None
                    or y is None
                    or (x.width, x.height, y.width, y.height) != (832, 480, 832, 480)
                ):
                    raise ValueError(f"Unpaired video frames for prompt {i}")
                diff = np.abs(
                    x.to_ndarray(format="rgb24").astype(np.int16)
                    - y.to_ndarray(format="rgb24")
                )
                frames += 1
                peak = int(diff.max())
                frames_equal += peak == 0
                max_pixel_difference = max(max_pixel_difference, peak)
                absolute_difference += int(diff.sum())
        if frames != 201:
            raise ValueError(f"Unexpected decoded length {frames}")
        (old_s, old_peak), (new_s, new_peak) = (g[i] for g in groups)
        rows.append(
            dict(
                prompt=i,
                warm=int(i > 0),
                baseline_s=old_s,
                omit_s=new_s,
                saved_s=old_s - new_s,
                baseline_peak_mib=old_peak,
                omit_peak_mib=new_peak,
                equal_latent_blocks=equal_blocks,
                latent_relative_l2=delta,
                equal_rgb_frames=frames_equal,
                frames=frames,
                max_rgb_abs_255=max_pixel_difference,
                mean_rgb_abs_255=absolute_difference / (frames * 832 * 480 * 3),
            )
        )
    out = study / "summary"
    out.mkdir(exist_ok=True)
    with (out / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    torch.set_num_threads(2)
    measure(parser.parse_args().study.resolve())
