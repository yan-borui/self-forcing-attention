"""Compare paired 201-frame trajectories and the cost of rolling a seven-block KV window."""

import argparse
import csv
import re
from pathlib import Path

import av
import torch

from measure_terminal import timing


def latents(folder, index):
    stem = folder / "videos" / f"{index}-0_ema"
    with av.open(str(stem.with_suffix(".mp4"))) as video:
        stream = video.streams.video[0]
        if (stream.frames, stream.width, stream.height, stream.average_rate) != (
            201,
            832,
            480,
            16,
        ):
            raise ValueError(f"Unexpected video metadata: {stem}")
    z = torch.load(stem.with_suffix(".pt"), weights_only=True, map_location="cpu")
    if z.shape != (51, 16, 60, 104) or z.dtype != torch.bfloat16:
        raise ValueError(f"Unexpected latent metadata: {stem}")
    return z


def roll_measurements(folder):
    log = (folder / "inference.log").read_text()
    counts = re.findall(r"prompt=(\d+) cache_roll_layer_calls=(\d+)", log)
    seconds = re.findall(r"prompt=(\d+) stage=cache_roll seconds=([\d.]+)", log)
    return {int(i): int(n) for i, n in counts}, {int(i): float(t) for i, t in seconds}


def save(file, rows):
    with file.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def compare(study):
    pairs, blocks = [], []
    for mode, suffix, prompt_file in (
        ("wall", "", "prompts.txt"),
        ("profile", "-profile", "profile-prompts.txt"),
    ):
        folders = (study / ("standard" + suffix), study / ("spare" + suffix))
        times = [timing(folder) for folder in folders]
        prompts = (study / prompt_file).read_text().splitlines()
        indices = set(range(len(prompts)))
        if any(set(measured) != indices for measured in times):
            raise ValueError(f"Missing prompt times in {mode}")
        profile = [roll_measurements(folder) for folder in folders] if suffix else []
        for i in range(len(prompts)):
            base, spare = [latents(folder, i) for folder in folders]
            equal = []
            for b, (x, y) in enumerate(
                zip(base.split(3), spare.split(3), strict=True), 1
            ):
                changed = int(torch.count_nonzero(x != y).item())
                equal.append(changed == 0)
                relative = torch.linalg.vector_norm(
                    x.double() - y.double()
                ) / torch.linalg.vector_norm(x.double())
                blocks.append(
                    dict(
                        mode=mode,
                        prompt=i,
                        block=b,
                        different_elements=changed,
                        relative_l2=relative.item(),
                    )
                )
            (old, old_mem), (new, new_mem) = (data[i] for data in times)
            row = dict(
                mode=mode,
                prompt=i,
                warm=int(i > 0),
                standard_s=old,
                spare_s=new,
                saved_s=old - new,
                standard_peak_mib=old_mem,
                spare_peak_mib=new_mem,
                peak_increase_mib=new_mem - old_mem,
                equal_blocks=sum(equal),
                first_unequal_block=next(
                    (j for j, same in enumerate(equal, 1) if not same), ""
                ),
                standard_roll_layer_calls="",
                spare_roll_layer_calls="",
                standard_roll_s="",
                spare_roll_s="",
            )
            for name, (counts, seconds) in zip(("standard", "spare"), profile):
                row[name + "_roll_layer_calls"] = counts[i]
                row[name + "_roll_s"] = seconds[i]
            pairs.append(row)
    out = study / "summary"
    out.mkdir(exist_ok=True)
    save(out / "pairs.csv", pairs)
    save(out / "blocks.csv", blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    torch.set_num_threads(2)
    compare(parser.parse_args().study.resolve())
