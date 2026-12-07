"""Pair the two fixes with the exact seed-2028 runs, including the cold sample."""

import csv
import math
import re
from pathlib import Path

import av
import numpy as np
import torch

from inspect_video import inspect

OUT = Path(__file__).resolve().parents[1] / "repairs"
ORIG = Path("/data/vae-sage2-20261207")
TIME = re.compile(
    r"prompt=(\d+) pipeline_seconds=([\d.]+) peak_allocated_mib=([\d.]+) peak_reserved_mib=([\d.]+)"
)
OP = re.compile(
    r"prompt=(\d+) role=(\w+) attention_calls=(\d+) self_attention_ms=([\d.]+)"
)
STAGE = re.compile(r"prompt=(\d+) stage=(\w+) seconds=([\d.]+)")


def read(folder):
    log = (folder / "inference.log").read_text(errors="replace")
    rows = {
        int(i): dict(seconds=float(s), peak_mib=float(p), reserved_mib=float(r))
        for i, s, p, r in TIME.findall(log)
    }
    for i, role, count, ms in OP.findall(log):
        row = rows[int(i)]
        row["attention_s"] = row.get("attention_s", 0) + float(ms) / 1000
        row["calls"] = row.get("calls", 0) + int(count)
    for i, stage, sec in STAGE.findall(log):
        rows[int(i)][stage + "_s"] = float(sec)
    return rows


def compare(old, new):
    a, b = [
        torch.load(f.with_suffix(".pt"), map_location="cpu", weights_only=True)
        for f in [old, new]
    ]
    assert a.shape == b.shape == (51, 16, 60, 104)
    chunks = [torch.equal(x, y) for x, y in zip(a.split(3), b.split(3))]
    prefix = chunks.index(False) if False in chunks else 17
    same, square = 0, 0.0
    with av.open(str(old)) as x, av.open(str(new)) as y:
        for f, g in zip(x.decode(video=0), y.decode(video=0), strict=True):
            diff = f.to_ndarray(format="rgb24").astype(np.float32) - g.to_ndarray(
                format="rgb24"
            )
            same += int(not diff.any())
            square += float(np.mean(diff * diff))
    return dict(
        equal_prefix_blocks=prefix,
        equal_frames=same,
        psnr_db=10 * math.log10(255**2 * 201 / square) if square else "inf",
    )


def main():
    with (ORIG / "summary/videos.csv").open() as f:
        verified = {
            (r["policy"], int(r["prompt"])): r
            for r in csv.DictReader(f)
            if r["seed"] == "2028"
        }
    table = []
    for label, control, n in [("sage2", "sage", 1), ("resident", "sage_tae", 4)]:
        folder = OUT / label
        rc = folder / "inference.exit"
        if not rc.exists() or rc.read_text().strip() != "0":
            continue
        original = ORIG / "seed-2028" / control
        before, after = read(original), read(folder)
        assert len(after) == n
        for i in range(n):
            row = dict(
                run=label,
                reference=control,
                index=i,
                seed=2028,
                sample="timed" if i else "cold",
            )
            assert before[i]["calls"] == after[i]["calls"] == 2550
            for k in (
                "seconds",
                "text_transfer_s",
                "attention_s",
                "denoising_s",
                "writeback_s",
                "vae_s",
                "peak_mib",
                "reserved_mib",
            ):
                assert math.isclose(before[i][k], float(verified[control, i][k]))
                row["old_" + k], row[k] = before[i][k], after[i][k]
            row["total_speedup"] = before[i]["seconds"] / after[i]["seconds"]
            row["attention_speedup"] = (
                before[i]["attention_s"] / after[i]["attention_s"]
            )
            fn = f"videos/{i}-0_ema.mp4"
            row.update(inspect(folder / fn))
            row.update(compare(original / fn, folder / fn))
            table.append(row)
            print(row)
    if table:
        with (OUT / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
