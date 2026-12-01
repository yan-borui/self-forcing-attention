"""Summarize the archived per-frame LPIPS contrast and extract its paired visual examples."""

import argparse
import csv
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import fmean

import cv2
from PIL import Image, ImageDraw, ImageFont


POLICIES = ("native", "early_write", "native_write")
SAMPLE_FRAMES = (130, 137, 145, 153, 178, 185, 193, 201)
SCENES = {167: "幼儿与玩具熊", 850: "街头滑板"}
FRAME_NOTES = {
    167: "三列都保留了幼儿递饼干的动作。第 201 帧原生画面中的饼干轮廓更完整，另外两列的饼干贴近熊嘴。",
    850: "三列都可辨认黑头盔和彩色上衣。滑手的手臂姿势、滑板朝向以及道路上车辆的位置随轨迹而变。",
}


def read_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(file, rows):
    with file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def block_scores(study, lines):
    scores = defaultdict(dict)
    for row in read_rows(study / "summary/frames.csv"):
        if row["policy"] in POLICIES[1:]:
            idx = int(row["prompt"])
            if row["scene"] != f"line-{lines[idx]}" or row["seed"] != "2026":
                raise ValueError(f"Unexpected prompt or seed for {idx}")
            scores[idx, row["policy"]][int(row["frame"])] = float(row["lpips"])
    blocks = []
    for i, line in enumerate(lines):
        early, full = (scores[i, p] for p in POLICIES[1:])
        first = 1
        for block in range(1, 18):
            end = 12 * block - 3
            frames = range(first, end + 1)
            deltas = [full[f] - early[f] for f in frames]
            blocks.append(
                dict(
                    prompt=i,
                    source_line=line,
                    block=block,
                    first_frame=first,
                    last_frame=end,
                    n_frames=len(deltas),
                    early_lpips=fmean(early[f] for f in frames),
                    full_lpips=fmean(full[f] for f in frames),
                    change=fmean(deltas),
                    full_closer_frames=sum(x < 0 for x in deltas),
                    early_closer_frames=sum(x > 0 for x in deltas),
                )
            )
            first = end + 1
    return blocks


def window_support(blocks, directions):
    by_block = {(r["prompt"], r["block"]): r for r in blocks}
    support = []
    for i in sorted({r["prompt"] for r in blocks}):
        summary = dict(prompt=i, source_line=by_block[i, 1]["source_line"])
        complete_halves = True
        for end, final_block in ((153, 13), (201, 17)):
            left, right = by_block[i, final_block - 1], by_block[i, final_block]
            change = fmean((left["change"], right["change"]))
            if abs(change - float(directions[i, end]["lpips_change"])) > 1e-12:
                raise ValueError(f"Window and block averages differ for {i}, {end}")
            summary[f"change_{end}"] = change
            summary[f"first_half_{end}"] = left["change"]
            summary[f"second_half_{end}"] = right["change"]
            full_frames = left["full_closer_frames"] + right["full_closer_frames"]
            early_frames = left["early_closer_frames"] + right["early_closer_frames"]
            agreeing_frames = 0
            if change != 0:
                agreeing_frames = full_frames if change < 0 else early_frames
            summary[f"agreeing_frames_{end}"] = agreeing_frames
            complete_halves &= (
                left["change"] * change > 0 and right["change"] * change > 0
            )
        reversed_order = summary["change_153"] * summary["change_201"] < 0
        summary["window_order_reversed"] = reversed_order
        summary["majority_in_both"] = (
            reversed_order
            and summary["agreeing_frames_153"] > 12
            and summary["agreeing_frames_201"] > 12
        )
        summary["both_halves_reverse"] = reversed_order and complete_halves
        support.append(summary)
    return support


def fixed_lag_windows(blocks):
    # Both 24-frame windows consist of two full blocks after the identical prefix.
    changes = {(r["prompt"], r["block"]): r["change"] for r in blocks}
    prompts = sorted({r["prompt"] for r in blocks})
    rows = []
    for first_end in range(7, 14):
        second_end = first_end + 4
        reversed_count = 0
        for i in prompts:
            first = fmean((changes[i, first_end - 1], changes[i, first_end]))
            second = fmean((changes[i, second_end - 1], changes[i, second_end]))
            reversed_count += first * second < 0
        rows.append(
            dict(
                first_end_frame=12 * first_end - 3,
                second_end_frame=12 * second_end - 3,
                reversals=reversed_count,
                prompts=len(prompts),
            )
        )
    return rows


def extract(study, i, policy):
    video = study / "seed-2026" / policy / "videos" / f"{i}-0_ema.mp4"
    capture = cv2.VideoCapture(str(video))
    selected = {}
    try:
        if (
            not capture.isOpened()
            or round(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != 201
        ):
            raise ValueError(f"Expected a 201-frame video at {video}")
        for frame in range(1, 202):
            ok, pixels = capture.read()
            if not ok or pixels.shape != (480, 832, 3):
                raise ValueError(f"Unreadable frame {frame} in {video}")
            if frame in SAMPLE_FRAMES:
                selected[frame] = Image.fromarray(
                    cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
                )
    finally:
        capture.release()
    return selected


def case_images(study, build, i):
    clips = [extract(study, i, policy) for policy in POLICIES]
    for policy, frames in zip(POLICIES, clips):
        for end in (153, 201):
            frames[end].save(
                build / f"p{i}-{policy}-{end}.jpg", quality=95, subsampling=0
            )
    # A working contact sheet retains four fixed frames from each 24-frame window.
    tile_width, tile_height = 320, 185
    sheet = Image.new(
        "RGB", (54 + 3 * tile_width, 28 + len(SAMPLE_FRAMES) * tile_height), "white"
    )
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for col, header in enumerate(
        ("Native BF16", "First 4 writes BF16", "All writes BF16")
    ):
        draw.text((59 + col * tile_width, 4), header, fill="black", font=font)
    for row, frame in enumerate(SAMPLE_FRAMES):
        y = 28 + row * tile_height
        draw.text((6, y + 72), str(frame), fill="black", font=font)
        for col, frames in enumerate(clips):
            tile = frames[frame].resize(
                (tile_width, tile_height), Image.Resampling.LANCZOS
            )
            sheet.paste(tile, (54 + col * tile_width, y))
    sheet.save(build / f"contact-{i}.jpg", quality=92)


def prepare(study, analysis, build):
    build.mkdir(parents=True, exist_ok=True)
    lines = [
        int(s)
        for s in (study / "provenance/prompt_indices.txt").read_text().splitlines()
    ]
    directions = {
        (int(r["prompt"]), int(r["end_frame"])): r
        for r in read_rows(analysis / "write_direction.csv")
        if r["before"] == "early_write"
    }
    blocks = block_scores(study, lines)
    support = window_support(blocks, directions)
    write_rows(analysis / "write_blocks.csv", blocks)
    write_rows(analysis / "write_window_support.csv", support)
    write_rows(analysis / "write_window_offsets.csv", fixed_lag_windows(blocks))

    ranked = sorted(
        range(len(lines)), key=lambda i: float(directions[i, 201]["squared_gain"])
    )
    case_tex = []
    for i in (ranked[0], ranked[-1]):
        case_images(study, build, i)
        middle, final = directions[i, 153], directions[i, 201]
        gain = float(final["squared_gain"])
        signed, extreme = ("增加", "增幅") if gain < 0 else ("减少", "降幅")
        heading = SCENES.get(lines[i], f"提示词 {lines[i]}")
        args = [
            i,
            heading,
            lines[i],
            f"{signed} {100 * abs(gain):.2f}\\%，为 16 例中的最大{extreme}",
            *(
                f"{float(r[k]):.4f}"
                for r in (middle, final)
                for k in ("before_lpips", "after_lpips")
            ),
            FRAME_NOTES.get(lines[i], ""),
        ]
        case_tex.append("\\casepanel" + "".join("{" + str(v) + "}" for v in args))
    (build / "cases.tex").write_text(
        "\n\\clearpage\n".join(case_tex) + "\n", encoding="utf8"
    )

    heat = ["block row change"]
    for row in blocks:
        heat.append(f"{row['block']} {row['prompt'] + 1} {1000 * row['change']:.8f}")
    (build / "blocks.dat").write_text("\n".join(heat) + "\n", encoding="utf8")
    limit = 5 * ceil(max(abs(row["change"]) for row in blocks) * 1000 / 5)
    flips = sum(r["window_order_reversed"] for r in support)
    majorities = sum(r["majority_in_both"] for r in support)
    sustained = sum(r["both_halves_reverse"] for r in support)
    macros = [
        ("heatlimit", str(limit)),
        ("sourcelines", ",".join(str(s) for s in lines)),
        ("reversals", str(flips)),
        ("majorityReversals", str(majorities)),
        ("halfReversals", str(sustained)),
    ]
    (build / "figure-values.tex").write_text(
        "".join(
            "\\newcommand{\\" + name + "}{" + value + "}\n" for name, value in macros
        ),
        encoding="utf8",
    )
    print(
        f"{len(blocks)} blocks, {flips} window reversals, {majorities} with frame majorities, "
        f"{sustained} across all four halves. "
        f"Selected source lines {lines[ranked[0]]} and {lines[ranked[-1]]}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("build", type=Path)
    cv2.setNumThreads(1)
    args = parser.parse_args()
    prepare(args.study, args.analysis, args.build)
