"""Summarize only complete, same-seed groups; retain the per-prompt evidence."""

import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean, median

ROLES = (
    "native",
    "sage",
    "native_tae",
    "sage_tae",
    "sage2",
    "sage2_early_write",
    "sage2_tae",
)
STAGES = (
    "seconds",
    "text_transfer_s",
    "denoising_s",
    "writeback_s",
    "vae_s",
    "attention_s",
    "denoise_attn_s",
    "last_denoise_attn_s",
    "write_attn_s",
)


def save(dest, rows):
    if not rows:
        return
    with dest.open("w", newline="") as handle:
        keys = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, ref):
    def optional(key):
        items = [r[key] for r in rows if r[key] is not None]
        return median(items) if items else None

    warm, controls = rows[1:], ref[1:]
    stats = {k: median(r[k] for r in warm) for k in STAGES}
    return dict(
        seed=rows[0]["seed"],
        policy=rows[0]["policy"],
        n=len(rows),
        warm_n=len(warm),
        **stats,
        speedup=median(r["seconds"] for r in controls) / stats["seconds"],
        paired_seconds_saved=median(
            b["seconds"] - a["seconds"] for a, b in zip(warm, controls)
        ),
        peak_mib=max(r["peak_mib"] for r in rows),
        tail_lpips=optional("tail_lpips"),
        tail_psnr=optional("tail_psnr"),
        subject=mean(r["subject"] for r in rows),
        imaging=mean(r["imaging"] for r in rows),
        dynamic_count=sum(r["dynamic"] for r in rows),
        same_attention_tail_lpips=optional("same_attention_tail_lpips"),
        same_attention_tail_psnr=optional("same_attention_tail_psnr"),
        black_frames=sum(r["black_frames"] for r in rows),
        green_frames=sum(r["green_frames"] for r in rows),
    )


def read_group(base, role, lines):
    clips = base / "clips"
    files = [clips / f"{i}-{role}.json" for i in range(16)]
    if not any(f.exists() for f in files):
        return []
    rows = []
    for i, fn in enumerate(files):
        case = json.loads(fn.read_text())
        r = case["video"]
        if (r["seed"], r["prompt"], r["policy"], r["scene"]) != (
            int(base.name.split("-")[1]),
            i,
            role,
            "line-" + lines[i],
        ):
            raise ValueError(f"Mismatched clip identity in {fn}")
        if (
            len(case["frames"]) != 201
            or len(case["chunks"]) != 17
            or case["windows"][-1]["end"] != 201
        ):
            raise ValueError(f"Incomplete clip in {fn}")
        rows.append(r)
    return rows


def profiles(study, videos):
    # The fallback uses the first three prompts at both lengths.
    results = []
    for role in ROLES[:4]:
        log = study / "profile-81" / role / "inference.log"
        if not log.exists():
            continue
        data = log.read_text(errors="replace")
        short = {
            int(i): dict(
                prompt=int(i), seconds=float(t), peak_mib=float(p), attention_s=0
            )
            for i, t, p in re.findall(
                r"prompt=(\d+) pipeline_seconds=([\d.]+) peak_allocated_mib=([\d.]+)",
                data,
            )
        }
        for i, stage, t in re.findall(
            r"prompt=(\d+) stage=(\w+) seconds=([\d.]+)", data
        ):
            short[int(i)][stage + "_s"] = float(t)
        for i, k, ms in re.findall(
            r"prompt=(\d+) role=(\w+) attention_calls=\d+ self_attention_ms=([\d.]+)",
            data,
        ):
            short[int(i)][k + "_attn_s"] = float(ms) / 1000
            short[int(i)]["attention_s"] += float(ms) / 1000
        long = {
            r["prompt"]: r for r in videos if r["seed"] == 2027 and r["policy"] == role
        }
        for length, group in [(81, short), (201, long)]:
            for i in range(3):
                row = group[i]
                results.append(
                    dict(
                        seed=2027,
                        policy=role,
                        frames=length,
                        prompt=i,
                        warm=i > 0,
                        **{k: row[k] for k in (*STAGES, "peak_mib")},
                    )
                )
    return results


def main(study):
    out = study / "summary"
    lines = (study / "inputs/prompt_indices.txt").read_text().splitlines()
    videos, policies = [], []
    for seed in (2028, 2027):
        groups = {
            role: read_group(study / f"seed-{seed}", role, lines) for role in ROLES
        }
        for role, rows in groups.items():
            if not rows:
                continue
            videos.extend(rows)
            policies.append(aggregate(rows, groups["native"]))
            print(seed, role, len(rows), policies[-1]["speedup"])
    save(out / "videos.csv", videos)
    save(out / "policies.csv", policies)
    save(out / "profile.csv", profiles(study, videos))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
