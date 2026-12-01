"""Use the two archived native draws per repeated prompt as a trajectory-distance scale."""

import argparse
import csv
import math
from pathlib import Path

import cv2
import torch

from analyze_write_direction import END_FRAMES, load_latents


SCENES = (("rally", 68), ("table-tennis", 347))
POLICIES = ("sage", "native_write", "native_last_denoise")
WINDOW = 24
FRAMES = {f: end for end in END_FRAMES for f in range(end - WINDOW + 1, end + 1)}


def decoded_windows(file):
    cap = cv2.VideoCapture(str(file))
    windows = {end: [] for end in END_FRAMES}
    try:
        if not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != 201:
            raise ValueError(f"Expected a 201-frame video at {file}")
        for f in range(1, max(END_FRAMES) + 1):
            if not cap.grab():
                raise ValueError(f"Unreadable frame {f} in {file}")
            if f in FRAMES:
                ok, pixels = cap.retrieve()
                if not ok or pixels.shape != (480, 832, 3):
                    raise ValueError(f"Unexpected image at frame {f} in {file}")
                windows[FRAMES[f]].append(pixels)
    finally:
        cap.release()
    return windows


def sample(study, seed, policy, index):
    tensor = load_latents(study, policy, index, seed)
    latent = {}
    for end in END_FRAMES:
        stop = 3 * ((end + 3) // 12)
        latent[end] = tensor[stop - 6 : stop].double().flatten()
    video = study / f"seed-{seed}" / policy / "videos" / f"{index}-0_ema.mp4"
    return latent, decoded_windows(video)


def distances(first, second, end):
    a, b = first[0][end], second[0][end]
    latent_rms = torch.linalg.vector_norm(a - b).item() / math.sqrt(a.numel())
    images = zip(first[1][end], second[1][end], strict=True)
    # Channel order is immaterial for equally weighted squared differences.
    rgb_sum_sq = math.fsum(cv2.norm(x, y, cv2.NORM_L2SQR) for x, y in images)
    rgb_rms = math.sqrt(rgb_sum_sq / (WINDOW * 480 * 832 * 3)) / 255
    return latent_rms, rgb_rms


def analyze(study, dest):
    catalog = (
        Path(__file__).resolve().parents[1] / "prompts/MovieGenVideoBench_extended.txt"
    )
    source = catalog.read_text(encoding="utf-8-sig").splitlines()
    seeds = (2026, 2027)
    prompts = {
        s: (study / f"seed-{s}/prompts.txt")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        for s in seeds
    }
    with (study / "summary/windows.csv").open(encoding="utf-8-sig", newline="") as f:
        published = {
            (r["scene"], int(r["seed"]), r["policy"], int(r["end"])): r
            for r in csv.DictReader(f)
        }

    rows = []
    for scene, line in SCENES:
        text = source[line - 1]
        if any(prompts[s].count(text) != 1 for s in seeds):
            raise ValueError(
                f"Original prompt line {line} must occur exactly once in each run"
            )
        positions = {s: prompts[s].index(text) for s in seeds}
        natives = {s: sample(study, s, "native", positions[s]) for s in seeds}
        separation = {
            end: distances(natives[2026], natives[2027], end) for end in END_FRAMES
        }
        for own, other in ((2026, 2027), (2027, 2026)):
            for policy in POLICIES:
                candidate = sample(study, own, policy, positions[own])
                for end in END_FRAMES:
                    record = published[scene, own, policy, end]
                    if int(record["prompt"]) != positions[own]:
                        raise ValueError(
                            f"Prompt and archived index differ for {scene}, {own}"
                        )
                    baseline_z, baseline_rgb = separation[end]
                    same_z, same_rgb = distances(candidate, natives[own], end)
                    other_z, other_rgb = distances(candidate, natives[other], end)
                    rows.append(
                        dict(
                            scene=scene,
                            source_line=line,
                            seed=own,
                            prompt_index=positions[own],
                            other_seed=other,
                            other_prompt_index=positions[other],
                            policy=policy,
                            first_frame=end - WINDOW + 1,
                            last_frame=end,
                            native_draws_latent_rms=baseline_z,
                            matched_latent_rms=same_z,
                            other_latent_rms=other_z,
                            matched_latent_ratio=same_z / baseline_z,
                            other_latent_ratio=other_z / baseline_z,
                            native_draws_rgb_rms=baseline_rgb,
                            matched_rgb_rms=same_rgb,
                            other_rgb_rms=other_rgb,
                            matched_rgb_ratio=same_rgb / baseline_rgb,
                            other_rgb_ratio=other_rgb / baseline_rgb,
                            paired_lpips=float(record["lpips"]),
                            decoded_psnr_db=-20 * math.log10(same_rgb),
                            archived_psnr_db=float(record["psnr_db"]),
                        )
                    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    tail = [r for r in rows if r["last_frame"] == 201]
    for metric in ("latent", "rgb"):
        ratios = [r[f"matched_{metric}_ratio"] for r in tail]
        closer = sum(
            r[f"matched_{metric}_rms"] < r[f"other_{metric}_rms"] for r in tail
        )
        print(
            f"Final 24 frames, {metric}: paired/native-draw range {min(ratios):.3f} to "
            f"{max(ratios):.3f}, closer to matched native in {closer}/{len(tail)}"
        )
    psnr_variation = max(
        abs(r["decoded_psnr_db"] - r["archived_psnr_db"]) for r in rows
    )
    print(
        f"{len(rows)} windows. Maximum change from archived paired PSNR: {psnr_variation:.6g} dB"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("destination", type=Path)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    args = parser.parse_args()
    analyze(args.study, args.destination)
