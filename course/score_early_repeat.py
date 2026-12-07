import json
import sys
from pathlib import Path

import cv2
import torch
from score_length import measure, models, write_rows


@torch.inference_mode()
def main(study, seed, assets):
    base = study / f"seed-{seed}"
    out = base / "summary"
    cache = out / "clips"
    cache.mkdir(parents=True, exist_ok=True)
    lines = (study / "provenance/prompt_indices.txt").read_text().splitlines()
    roles = ["native", "sage", "early_write"]
    if seed == 2027:
        roles.extend(["native_write", "native_last_denoise"])
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    device = torch.device("cuda:0")
    nets = models(assets, device)
    tables = {key: [] for key in ("videos", "frames", "windows", "chunks")}
    for idx, line in enumerate(lines):
        for role in roles:
            dest = cache / f"{idx}-{role}.json"
            if not dest.exists():
                print(f"MEASURE {seed} {line} {role}", flush=True)
                case = measure(base, role, idx, f"line-{line}", seed, device, nets)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(case, allow_nan=False))
                tmp.replace(dest)
            case = json.loads(dest.read_text())
            tables["videos"].append(case["video"])
            for key in ("frames", "chunks", "windows"):
                tables[key].extend(case[key])
    for key, rows in tables.items():
        write_rows(out / f"{key}.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
