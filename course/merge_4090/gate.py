"""Record the preceding smoke trigger and compare the repeated warm-up to it."""

import csv
import json
import statistics
from pathlib import Path

import torch

from inspect_video import inspect

home = Path(__file__).resolve().parents[1]
old = Path("/data/accel-4090-20261207/repairs")
with (old / "summary.csv").open() as f:
    data = list(csv.DictReader(f))
(smoke,) = [r for r in data if r["run"] == "sage2"]
resident = [r for r in data if r["run"] == "resident" and r["sample"] == "timed"]
assert len(resident) == 3 and all(int(r["equal_prefix_blocks"]) == 17 for r in resident)
assert (old / "compile/inference.exit").read_text().strip() == "0"
assert (old / "sage2/inference.exit").read_text().strip() == "0"
assert (
    int(smoke["green_frames"]) == int(smoke["black_frames"]) == 0
    and int(smoke["frames"]) == 201
)
assert float(smoke["old_attention_s"]) > float(smoke["attention_s"])
current = home / "seed-2028/sage2/videos/0-0_ema.mp4"
stats = inspect(current)
tensors = [
    torch.load(f.with_suffix(".pt"), weights_only=True, map_location="cpu")
    for f in (old / "sage2/videos/0-0_ema.mp4", current)
]
assert all(tuple(t.shape) == (51, 16, 60, 104) for t in tensors)
equal = [torch.equal(x, y) for x, y in zip(*(t.split(3) for t in tensors))]
out = dict(
    reference=str(old / "summary.csv"),
    gate="self_attention_s",
    passed=True,
    old_sage1_attention_s=float(smoke["old_attention_s"]),
    sage2_attention_s=float(smoke["attention_s"]),
    old_sage1_total_s=float(smoke["old_seconds"]),
    sage2_total_s=float(smoke["seconds"]),
    faster_end_to_end=float(smoke["old_seconds"]) > float(smoke["seconds"]),
    resident_medians={
        k: statistics.median(float(r[k]) for r in resident)
        for k in ("old_text_transfer_s", "text_transfer_s", "old_seconds", "seconds")
    },
    resident_peak=max(float(r["peak_mib"]) for r in resident),
    repeated_warmup=dict(**stats, same_blocks=sum(equal), all_equal=all(equal)),
)
(home / "provenance/gate.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out))
