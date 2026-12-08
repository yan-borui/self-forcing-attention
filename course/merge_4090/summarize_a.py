"""Compare the three new runs to the archived seed-2028 controls."""

import json
from pathlib import Path
from statistics import median

import review
from summary import ROLES, STAGES, aggregate, read_group, save
from tables import pairs

HOME = Path(__file__).resolve().parents[1]
OUT = HOME / "summary"
REF = Path("/data/vae-sage2-20261207")
COMPARISONS = [
    ("sage2", "sage"),
    ("sage2_early_write", "sage2"),
    ("sage2_tae", "sage_tae"),
    ("sage2_tae", "sage2"),
    ("sage2_tae", "native_tae"),
    ("sage2", "native"),
    ("sage2_early_write", "native"),
    ("sage2_tae", "native"),
]


def collect():
    for f in ("long.yaml", "prompts.txt", "prompt_indices.txt"):
        assert (HOME / "inputs" / f).read_bytes() == (REF / "inputs" / f).read_bytes()
    for f in ("inference_payload.py", "pipeline/causal_inference.py"):
        assert (HOME / "src" / f).read_bytes() == (
            REF / "provenance/source" / f
        ).read_bytes()
    for role in ("native", "native_tae"):
        assert (
            REF / "logs" / f"seed-2028-score-{role}.exit"
        ).read_text().strip() == "0"
    indices = (HOME / "inputs/prompt_indices.txt").read_text().splitlines()
    groups = {}
    for name in ROLES:
        base = (HOME if name.startswith("sage2") else REF) / "seed-2028"
        assert (base / name / "inference.exit").read_text().strip() == "0"
        if base.parent == HOME:
            assert (base / name / "score.exit").read_text().strip() == "0"
        rows = read_group(base, name, indices)
        assert len(rows) == 16
        for r in rows:
            assert (r["denoise_calls"], r["last_denoise_calls"], r["write_calls"]) == (
                1530,
                510,
                510,
            )
            r["source"] = base.parent.name
            r["timed"] = r["prompt"] > 0
            r["dit_s"] = r["denoising_s"] + r["writeback_s"]
            r["core_s"] = r["dit_s"] + r["vae_s"]
        groups[name] = rows
    return groups


def main():
    groups = collect()
    warm = {n: rs[1:] for n, rs in groups.items()}
    records = []
    for name, rows in groups.items():
        row = aggregate(rows, groups["native"])
        row["source"] = rows[0]["source"]
        for metric in ("dit_s", "core_s", "attention_s"):
            row[metric] = median(r[metric] for r in warm[name])
            row[metric[:-2] + "_speedup"] = (
                median(r[metric] for r in warm["native"]) / row[metric]
            )
        row["dynamic_fraction"] = row["dynamic_count"] / len(rows)
        records.append(row)
        print(
            name,
            "total",
            row["seconds"],
            "core",
            row["core_s"],
            "tail",
            row["tail_lpips"],
            "peak",
            row["peak_mib"],
            "bad frames",
            row["black_frames"] + row["green_frames"],
        )
    save(OUT / "summary.csv", records)
    save(OUT / "per_video.csv", [r for rs in groups.values() for r in rs])
    tests = pairs(warm, COMPARISONS, [*STAGES, "dit_s", "core_s", "peak_mib"])
    for a, b in COMPARISONS:
        key = f"{a}_vs_{b}"
        quality = ["tail_lpips", "subject", "imaging", "dynamic"]
        if b != "native":
            quality.append("tail_psnr")
        tests[key].update(pairs(groups, [(a, b)], quality)[key])
    (OUT / "paired_stats.json").write_text(json.dumps(tests, indent=2, allow_nan=False))
    diagnostic = dict(
        same_attention_prefix=[r["same_attention_prefix"] for r in groups["sage2_tae"]],
        write_control_prefix=[
            r["write_control_prefix"] for r in groups["sage2_early_write"]
        ],
        reused=str(REF / "seed-2028"),
        new=str(HOME / "seed-2028"),
        quality_n=16,
        timing_n=15,
        tail_frames=[178, 201],
        seed=2028,
    )
    (OUT / "alignment.json").write_text(json.dumps(diagnostic, indent=2))
    print(diagnostic)
    for idx, line, title in [
        (5, 167, "Toddler and teddy bear"),
        (7, 178, "Skate park"),
    ]:
        assert groups["native"][idx]["scene"] == f"line-{line}"
        clips = {
            n: HOME / "seed-2028" / n / "videos" / f"{idx}-0_ema.mp4"
            for n in review.LABELS
        }
        review.sheet(OUT / f"2028-{line}.jpg", f"2028 / line {line}  |  {title}", clips)


if __name__ == "__main__":
    main()
