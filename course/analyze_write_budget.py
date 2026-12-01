"""Describe BF16 workload and prompt-set sensitivity using completed runs."""

import argparse
import csv
import itertools
import json
from collections import Counter
from math import comb
from pathlib import Path
from statistics import median

POLICIES = (
    "native",
    "sage",
    "native_write",
    "native_last_denoise",
    "early_write",
    "periodic_write",
)
LAYERS = 30


# Number of BF16 phases per block, matching the deployed, one-based schedules.
def bf16_phases(policy, t):
    return {
        "native": 5,
        "sage": 0,
        "native_write": 1,
        "native_last_denoise": 1,
        "early_write": int(t <= 4),
        "periodic_write": int(t % 2 == 1),
    }[policy]


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(file, rows):
    with file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def cache_accounting(stage, videos):
    # The recorded batch has 3 latent frames per block, 1,560 tokens per frame,
    # 12 heads of width 128, and 2 bytes per BF16 element.
    tokens_per_block, heads, head_dim, element_bytes = 3 * 1560, 12, 128, 2
    phases, window = 5, 7
    block_key_bytes = tokens_per_block * heads * head_dim * element_bytes * LAYERS
    by_length = {}
    for frames in (81, 201):
        blocks = (frames + 3) // 12
        rolls = max(0, blocks - window)
        # A roll clones the retained K and V slices and assigns them back.
        retained_bytes = rolls * (window - 1) * 2 * block_key_bytes
        visible_blocks = sum(min(t, window) for t in range(1, blocks + 1))
        record = stage[frames, "sage"]
        total, centering = float(record["total_s"]), float(record["centering_s"])
        by_length[frames] = dict(
            blocks=blocks,
            rolls=rolls,
            retained_kv_payload_bytes=retained_bytes,
            roll_clone_and_assignment_written_bytes=2 * retained_bytes,
            new_kv_written_bytes=phases * blocks * 2 * block_key_bytes,
            sage_centered_keys_written_bytes=phases * visible_blocks * block_key_bytes,
            centering_only_speedup_ceiling=total / (total - centering),
        )
    return dict(
        batch=1,
        layers=LAYERS,
        tokens_per_block=tokens_per_block,
        heads=heads,
        head_dim=head_dim,
        bytes_per_element=element_bytes,
        phases_per_block=phases,
        window_blocks=window,
        self_kv_capacity_bytes=2 * window * block_key_bytes,
        single_layer_visible_key_bytes=window * block_key_bytes // LAYERS,
        max_peak_allocated_mib_201={
            p: max(float(r["peak_mib"]) for r in videos if r["policy"] == p)
            for p in POLICIES
        },
        by_frame_count=by_length,
    )


def main(results, dest):
    dest.mkdir(parents=True, exist_ok=True)
    scale = results / "scale-201-20261126/summary"
    profile = results / "profile-bottleneck-20261126/summary/stage_breakdown.csv"
    videos = read_csv(scale / "videos.csv")
    times = {(r["policy"], int(r["prompt"])): float(r["seconds"]) for r in videos}
    windows = {
        (r["policy"], int(r["prompt"]), int(r["end"])): float(r["lpips"])
        for r in read_csv(scale / "windows.csv")
    }
    cases = tuple(range(16))
    warm = cases[1:]
    assert len(times) == 16 * 6 and len(windows) == 16 * 6 * 3
    stage = {(int(r["frames"]), r["policy"]): r for r in read_csv(profile)}

    # Profile events cover only the cached self-attention call, including centering.
    delta = {
        n: float(stage[n, "native"]["write_attention_s"])
        - float(stage[n, "sage"]["write_attention_s"])
        for n in (81, 201)
    }
    saturated = (delta[201] - delta[81]) / 10
    slope = (7 * saturated - delta[81]) / 21
    intercept = saturated - 7 * slope
    model = dict(
        short_write_difference_s=delta[81],
        long_write_difference_s=delta[201],
        delta_at_7_s=saturated,
        intercept_s=intercept,
        slope_s_per_block=slope,
        amdahl={},
        cache=cache_accounting(stage, videos),
    )
    for n in (81, 201):
        native, sage = (stage[n, policy] for policy in ("native", "sage"))
        a, b = (
            sum(float(r[key]) for key in ("denoise_attention_s", "write_attention_s"))
            for r in (native, sage)
        )
        total = float(native["total_s"])
        model["amdahl"][n] = dict(
            attention_fraction=a / total,
            operator_speedup=a / b,
            fixed_rest_speedup=total / (total - a + b),
            zero_attention_ceiling=total / (total - a),
        )
    (dest / "cost_model.json").write_text(
        json.dumps(model, indent=2) + "\n", encoding="utf8"
    )

    # Use the same original cold prompt exclusion for every subset of archived runs.
    frontier_counts = Counter()
    better_early_medians = 0
    for subset in itertools.combinations(cases, 12):
        hot = tuple(i for i in subset if i != 0)
        coordinates = {
            p: (
                median(times[p, i] for i in hot),
                median(windows[p, i, 201] for i in subset),
            )
            for p in POLICIES
        }
        for p, (t, loss) in coordinates.items():
            if not any(
                t2 <= t and loss2 <= loss and (t2 < t or loss2 < loss)
                for t2, loss2 in coordinates.values()
            ):
                frontier_counts[p] += 1
        better_early_medians += coordinates["early_write"][1] < coordinates["sage"][1]

    rows = []
    for p in POLICIES:
        counts = [bf16_phases(p, t) for t in range(1, 18)]
        pairs = sum(count * min(t, 7) for t, count in enumerate(counts, 1))
        penalty = sum(
            count * (intercept + slope * min(t, 7)) for t, count in enumerate(counts, 1)
        )
        bf16_denoises = {"native": 4, "native_last_denoise": 1}.get(p, 0)
        # Each earlier write commits the last layer's K/V before its attention.
        # The terminal clean write has no reader in standalone video generation.
        unused = [
            (LAYERS if t == len(counts) else 1) * (count - bf16_denoises)
            for t, count in enumerate(counts, 1)
        ]
        rows.append(
            dict(
                policy=p,
                bf16_phases=sum(counts),
                score_pair_units=pairs,
                frac_all_pairs=pairs / 490,
                projected_attention_premium_s=penalty,
                paired_warm_pipeline_premium_s=median(
                    times[p, i] - times["sage", i] for i in warm
                ),
                frontier_in_12=frontier_counts[p],
                subsets=comb(16, 12),
                bf16_layer_calls=LAYERS * sum(counts),
                layer_calls_with_output_path=LAYERS * sum(counts) - sum(unused),
                bf16_layer_pair_units=LAYERS * pairs,
                layer_pair_units_with_output_path=LAYERS * pairs
                - sum(k * min(t, 7) for t, k in enumerate(unused, 1)),
            )
        )
    write_csv(dest / "budget.csv", rows)
    source_lines = (
        (scale.parent / "provenance/prompt_indices.txt").read_text().splitlines()
    )
    pairs = []
    for i in cases:
        for p in POLICIES[2:]:
            row = dict(prompt=i, source_line=source_lines[i], policy=p)
            for end in (81, 153, 201):
                row[f"lpips_minus_sage_{end}"] = (
                    windows[p, i, end] - windows["sage", i, end]
                )
            row["seconds_minus_sage"] = times[p, i] - times["sage", i]
            row["warm"] = i != 0
            pairs.append(row)
    write_csv(dest / "paired_effects.csv", pairs)
    print(
        f"Early-write pooled median LPIPS lower than Sage in {better_early_medians}/{comb(16, 12)} subsets."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    main(args.results, args.destination)
