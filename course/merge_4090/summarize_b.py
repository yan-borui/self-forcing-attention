"""Join completed metric tables by (preset, prompt index) without re-scoring controls."""

import json
import math
import sys
from statistics import mean, median

import frames
import inputs
from inspect_video import inspect
from reuse import HOME, OLD, REUSE, NEW, read_csv, verify_run
from tables import TIMING, QUALITY, ordered, pairs, save

OUT = HOME / "summary"
METHODS = [*REUSE[:4], NEW[0], *REUSE[4:], NEW[1], NEW[2]]
METRICS = [*QUALITY, "psnr_full"]


def visuals():
    # Only the new videos lack full frame-by-frame color diagnostics.
    colors = read_csv(OLD / "runs/colors.csv")
    for name in NEW:
        for i in range(16):
            filename = f"{name}/prompt_{i:02}.mp4"
            colors.append(dict(filename=filename, **inspect(HOME / "runs" / filename)))
    assert len(set(r["filename"] for r in colors)) == 144
    save(OUT / "colors.csv", colors)
    print(
        "Black, green frames",
        *(sum(int(r[k]) for r in colors) for k in ("black_frames", "green_frames")),
    )
    inputs.PRESETS = METHODS
    inputs.bundle("accel")
    lookup = frames.index("accel", 144)
    assert len(lookup) == 144
    frames.NAMES.update(
        stacked_balanced_sage2="Balanced + Sage 2",
        stacked_fast_sage2="Fast + Sage 2",
        stacked_balanced_naive="No protection",
    )
    for i, title in ((5, "Toddler and teddy bear"), (7, "Skate park")):
        frames.contact("accel", lookup, METHODS, 2026 + i, i, title)


def summarize():
    prompts = inputs.prompts()
    for name in ("full", "eval"):
        assert (HOME / "logs" / f"{name}.exit").read_text().strip() == "0"
    log = (HOME / "logs/full.log").read_text()
    assert log.count("[warmup 1]") == len(NEW) and "BATCH_RUN_DONE" in log
    assert log.count("Moving DynamicSwap_WanTextEncoder") == 17 * len(NEW)
    print("Compiler recompile_limit messages", log.count("recompile_limit"))
    folders = [OLD / "eval_accel", HOME / "eval_new"]
    scores = [r for d in folders for r in read_csv(d / "per_video_metrics.csv")]
    methods = [r for d in folders for r in read_csv(d / "method_summary.csv")]
    assert (len(scores), len(methods)) == (144, 9)
    groups = {}
    summary = []
    for name in METHODS:
        folder = HOME / "runs" / name
        root = OLD if name in REUSE else HOME
        assert folder.resolve() == root / "runs" / name
        verify_run(folder, scores, prompts)
        times = ordered(read_csv(folder / "summary.csv"))
        rows = ordered([r for r in scores if r["preset"] == name])
        for r, t in zip(rows, times):
            r.update(
                seed=t["seed"],
                text_s=t["text_s"],
                source=root.name,
                core_s=float(r["dit_s"]) + float(r["vae_s"]),
            )
            assert all(float(t[k]) == float(r[k]) for k in TIMING)
        groups[name] = rows
        (agg,) = [m for m in methods if m["preset"] == name]
        for k in METRICS:
            assert math.isclose(
                mean(float(r[k]) for r in rows), float(agg[k]), abs_tol=1e-10
            )
        for k in TIMING:
            if k != "peak_mib":
                assert median(float(r[k]) for r in rows) == float(agg["median_" + k])
        assert max(float(r["peak_mib"]) for r in rows) == float(agg["max_peak_mib"])
        core = median(r["core_s"] for r in rows)
        result = dict(
            agg,
            source=root.name,
            median_core_s=core,
            core_speedup=median(r["core_s"] for r in groups["baseline"]) / core,
        )
        summary.append(result)
        print(
            name,
            agg["median_total_s"],
            agg["speedup"],
            core,
            result["core_speedup"],
            agg["lpips_tail"],
        )
    save(OUT / "per_video.csv", [r for rows in groups.values() for r in rows])
    save(OUT / "summary.csv", summary)
    comparisons = [(n, "baseline") for n in METHODS[1:]]
    for base in ("stacked_balanced", "stacked_fast"):
        comparisons.extend(
            [
                (base + "_sage", base),
                (base + "_sage2", base),
                (base + "_sage2", base + "_sage"),
            ]
        )
    comparisons.extend(
        [
            ("stacked_balanced", "stacked_balanced_naive"),
            ("stacked_fast_sage2", "stacked_balanced_sage2"),
        ]
    )
    stats = pairs(groups, comparisons, [*METRICS, *TIMING, "core_s"])
    (OUT / "paired_stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    {"visuals": visuals, "summarize": summarize}[sys.argv[1]]()
