"""Apply the existing paired 201-frame evaluation to the held-out prompt list."""

import json
import sys
from pathlib import Path

import torch
from score_length import measure, models, write_rows


@torch.inference_mode()
def main(study, assets):
    out = study / "summary"
    cache = out / "clips"
    cache.mkdir(parents=True, exist_ok=True)
    lines = (study / "provenance/prompt_indices.txt").read_text().splitlines()
    device = torch.device("cuda:0")
    nets = None
    tables = {name: [] for name in ("videos", "chunks", "frames", "windows")}
    for idx, line in enumerate(lines):
        for policy in (
            "native",
            "sage",
            "native_write",
            "native_last_denoise",
            "early_write",
            "periodic_write",
        ):
            dest = cache / f"{idx}-{policy}.json"
            if not dest.exists():
                if nets is None:
                    nets = models(assets, device)
                print(f"MEASURE {line} {policy}", flush=True)
                case = measure(
                    study / "seed-2026", policy, idx, f"line-{line}", 2026, device, nets
                )
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(case, allow_nan=False))
                tmp.replace(dest)
            else:
                case = json.loads(dest.read_text())
            tables["videos"].append(case["video"])
            for name in ("chunks", "frames", "windows"):
                tables[name].extend(case[name])
    for name, rows in tables.items():
        write_rows(out / f"{name}.csv", rows)


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
