"""Summarize the two strategies within each seed after full scoring."""

import csv
import sys
from pathlib import Path
from statistics import mean, median


def read_csv(filename):
    with filename.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(filename, rows):
    with filename.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(study):
    policies, pairs = [], []
    for seed in (2027, 2028):
        out = study / f"seed-{seed}" / "summary"
        videos = read_csv(out / "videos.csv")
        windows = read_csv(out / "windows.csv")
        indexed = {(r["policy"], int(r["prompt"])): r for r in videos}
        tail = {
            (r["policy"], int(r["prompt"])): float(r["lpips"])
            for r in windows
            if r["end"] == "201"
        }
        for role in dict.fromkeys(r["policy"] for r in videos):
            cases = [indexed[role, i] for i in range(16)]
            policies.append(
                dict(
                    seed=seed,
                    policy=role,
                    n=16,
                    n_warm=15,
                    warm_seconds=median(float(r["seconds"]) for r in cases[1:]),
                    peak_mib=max(float(r["peak_mib"]) for r in cases),
                    tail_lpips=median(tail[role, i] for i in range(16)),
                    subject=mean(float(r["subject"]) for r in cases),
                    imaging=mean(float(r["imaging"]) for r in cases),
                    dynamic_fraction=mean(r["dynamic"] == "True" for r in cases),
                )
            )
        for i in range(16):
            a, b = tail["sage", i], tail["early_write", i]
            pairs.append(
                dict(
                    seed=seed,
                    prompt=i,
                    scene=indexed["sage", i]["scene"],
                    sage=a,
                    early_write=b,
                    delta_early_minus_sage=b - a,
                    seconds_delta=float(indexed["early_write", i]["seconds"])
                    - float(indexed["sage", i]["seconds"]),
                )
            )
    write_csv(study / "policies.csv", policies)
    write_csv(study / "pairs.csv", pairs)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
