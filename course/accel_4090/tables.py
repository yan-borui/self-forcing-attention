"""Collect the published metrics and keep extra paired comparisons separate."""

import csv
import json
import math
import statistics
import sys

import numpy as np
from scipy.stats import wilcoxon

from inputs import HERE, PRESETS, SCALE_POLICIES, VAE_POLICIES

QUALITY = [
    "vbench_subject",
    "dino_tail_anchor",
    "clip_full",
    "clip_tail",
    "lpips_full",
    "lpips_tail",
    "psnr_tail",
    "sharpness_ratio",
    "motion_vitality",
    "color_drift",
]
TIMING = ["total_s", "dit_s", "denoise_s", "write_s", "vae_s", "text_s", "peak_mib"]


def rows(filename):
    with filename.open() as f:
        return list(csv.DictReader(f))


def save(filename, data):
    with filename.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def ordered(records):
    records.sort(key=lambda r: int(r["prompt_idx"]))
    assert [int(r["prompt_idx"]) for r in records] == list(range(16))
    return records


def values(records, key):
    result = np.array([float(r[key]) for r in records])
    if not np.isfinite(result).all():
        raise ValueError(key)
    return result


def pairs(groups, comparisons, metrics, ybr=False):
    result = {}
    for a, b in comparisons:
        key = f"{a}_vs_{b}"
        result[key] = {}
        for m in metrics:
            x, y = (values(groups[label], m) for label in [a, b])
            d = x - y
            if ybr:
                nz = d[np.abs(d) > 1e-12]
                p = wilcoxon(nz, alternative="two-sided").pvalue if len(nz) else 1.0
            else:
                p = (
                    wilcoxon(x, y, alternative="two-sided").pvalue
                    if np.any(abs(d) > 1e-9)
                    else 1.0
                )
            result[key][m] = dict(
                n=len(d),
                mean_a=float(x.mean()),
                mean_b=float(y.mean()),
                delta=float(d.mean()),
                p_wilcoxon=float(p),
                a_lt_b=int((d < 0).sum()),
                a_gt_b=int((d > 0).sum()),
            )
    return result


def historical():
    table, supplements = [], {}
    for stem, cohorts, roles in [
        ("vae_sage2", ["vae_sage2_2028", "vae_sage2_2027"], VAE_POLICIES),
        ("scale201", ["scale_201_2026"], SCALE_POLICIES),
    ]:
        folder = HERE / f"eval_{stem}"
        records = rows(folder / "ybr_4090_per_video.csv")
        inputs = json.loads((HERE / f"inputs/{stem}.json").read_text())
        assert len(records) == len(inputs)
        for row, source in zip(records, inputs):
            assert int(row["num_frames"]) == 201
            assert all(
                row[k] == str(source[k])
                for k in ("cohort", "seed", "policy", "prompt_idx", "video_path")
            )
        published = json.loads((folder / "ybr_4090_paired_stats.json").read_text())
        for cohort in cohorts:
            subset = [r for r in records if r["cohort"] == cohort]
            assert len({r["seed"] for r in subset}) == 1
            groups = {
                m: ordered([r for r in subset if r["policy"] == m]) for m in roles
            }
            combos = [(m, "native") for m in roles[1:]]
            tests = pairs(groups, combos, QUALITY, ybr=True)
            supplements[cohort] = tests
            for m in roles:
                rec = dict(cohort=cohort, policy=m, n=len(groups[m]))
                rec.update({k: float(values(groups[m], k).mean()) for k in QUALITY})
                for k in QUALITY:
                    p = ""
                    if m != "native":
                        test = f"{m}_vs_native"
                        p = tests[test][k]["p_wilcoxon"]
                        orig = published[cohort + "__" + test]
                        if k in orig:
                            assert round(p, 5) == orig[k]["wilcoxon_p"]
                    rec[f"p_{k}"] = p
                table.append(rec)
    save(HERE / "table1.csv", table)
    (HERE / "paired_a_extended.json").write_text(
        json.dumps(supplements, indent=2, allow_nan=False)
    )
    print(
        "A:",
        len(table),
        "groups, matched against both manifests and all original p-values",
    )


def stacked():
    folder = HERE / "eval_accel"
    records = rows(folder / "per_video_metrics.csv")
    out = rows(folder / "method_summary.csv")
    groups = {}
    for r in out:
        m = r["preset"]
        data = ordered([row for row in records if row["preset"] == m])
        times = ordered(rows(HERE / "runs" / m / "summary.csv"))
        for a, b in zip(data, times):
            assert (
                int(b["seed"]) == 2026 + int(a["prompt_idx"])
                and int(b["num_rgb_frames"]) == 201
            )
            a["text_s"] = b["text_s"]
        for k in TIMING:
            raw = values(times, k)
            if k == "peak_mib":
                assert math.isclose(raw.max(), float(r["max_peak_mib"]))
            else:
                assert math.isclose(statistics.median(raw), float(r["median_" + k]))
        for k in QUALITY:
            assert math.isclose(values(data, k).mean(), float(r[k]))
        assert math.isclose(
            float(out[0]["median_total_s"]) / float(r["median_total_s"]),
            float(r["speedup"]),
        )
        groups[m] = data
    assert list(groups) == PRESETS
    comparisons = [(m, "baseline") for m in PRESETS[1:]]
    comparisons += [
        (m, m.removesuffix("_sage")) for m in PRESETS if m.endswith("_sage")
    ]
    tests = pairs(groups, comparisons, QUALITY + TIMING)
    (folder / "paired_supplement.json").write_text(
        json.dumps(tests, indent=2, allow_nan=False)
    )
    cols = [
        "preset",
        "num_prompts",
        "dit_forwards",
        "median_total_s",
        "speedup",
        "median_fps",
        "median_text_s",
        "median_denoise_s",
        "median_write_s",
        "median_dit_s",
        "median_vae_s",
        "max_peak_mib",
        *QUALITY,
    ]
    combined = []
    b300 = rows(HERE / "provenance/b300.csv")
    for m in PRESETS:
        for device, data in [("RTX 4090", out), ("B300", b300)]:
            for row in data:
                if row["preset"] == m:
                    combined.append(dict(device=device, **{k: row[k] for k in cols}))
    save(HERE / "table2.csv", combined)
    print("B:", len(records), "videos, 7 supplementary pairs, 4 matching B300 settings")


if __name__ == "__main__":
    if sys.argv[1] == "a":
        historical()
    elif sys.argv[1] == "b":
        stacked()
