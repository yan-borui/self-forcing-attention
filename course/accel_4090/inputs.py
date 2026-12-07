"""Build the two explicit evaluation manifests and anonymized four-frame bundles."""

import csv
import json
import random
import sys
import tarfile
from pathlib import Path

import av

HERE = Path(__file__).resolve().parents[1]
ORIGINAL = Path("/home/shinku/projects/video-inference-course")
VAES = Path("/data/vae-sage2-20261207")
SCALE = ORIGINAL / "runs/scale-201-20261126"
VAE_POLICIES = ["native", "sage", "native_tae", "sage_tae"]
SCALE_POLICIES = [
    "native",
    "sage",
    "native_write",
    "native_last_denoise",
    "early_write",
    "periodic_write",
]
PRESETS = [
    "baseline",
    "taehv_compile",
    "stacked_balanced",
    "stacked_fast",
    "stacked_balanced_sage",
    "stacked_fast_sage",
]


def prompts():
    files = [
        HERE / "inputs/ybr_prompts.txt",
        HERE / "src/accel/prompts_scale201.txt",
        VAES / "inputs/prompts.txt",
        SCALE / "prompts.txt",
    ]
    lists = [fn.read_text().splitlines() for fn in files]
    if len(lists[0]) != 16 or not all(lines == lists[0] for lines in lists):
        raise ValueError("Prompt order or contents differ")
    return lists[0]


def entry(cohort, seed, role, i, prompt, filename):
    with av.open(str(filename)) as f:
        stream = f.streams.video[0]
        if (stream.frames, stream.width, stream.height, stream.average_rate) != (
            201,
            832,
            480,
            16,
        ):
            raise ValueError(f"Unexpected stream: {filename}")
    return dict(
        cohort=cohort,
        seed=seed,
        policy=role,
        prompt_idx=i,
        prompt=prompt,
        video_path=str(filename),
    )


def build():
    text = prompts()
    for key, root, seeds, roles in [
        ("vae_sage2", VAES, [2028, 2027], VAE_POLICIES),
        ("scale201", SCALE, [2026], SCALE_POLICIES),
    ]:
        rows = []
        for seed in seeds:
            cohort = f"vae_sage2_{seed}" if key == "vae_sage2" else "scale_201_2026"
            for i, prompt in enumerate(text):
                for role in roles:
                    filename = (
                        root / f"seed-{seed}" / role / "videos" / f"{i}-0_ema.mp4"
                    )
                    rows.append(entry(cohort, seed, role, i, prompt, filename))
        (HERE / "inputs" / f"{key}.json").write_text(json.dumps(rows, indent=2))
        if key == "vae_sage2":
            (HERE / "inputs/pair.json").write_text(json.dumps(rows[:2], indent=2))
        print(key, len(rows), len({r["video_path"] for r in rows}), roles, flush=True)


def generated():
    text = prompts()
    rows = []
    for role in PRESETS:
        folder = HERE / "runs" / role
        if not (folder / "summary.csv").exists():
            continue
        for r in csv.DictReader((folder / "summary.csv").open()):
            i = int(r["prompt_idx"])
            if int(r["seed"]) != 2026 + i or text[i] != r["prompt"]:
                raise ValueError((role, i))
            rows.append(
                entry(
                    "accel_4090",
                    2026 + i,
                    role,
                    i,
                    text[i],
                    folder / f"prompt_{i:02d}.mp4",
                )
            )
    if not rows:
        raise ValueError("Missing generated videos")
    return rows


def bundle(key):
    from accel.eval_utils import extract_keyframes

    rows = (
        json.loads((HERE / "inputs/vae_sage2.json").read_text())
        if key == "vae_sage2"
        else generated()
    )
    random.Random(20261207).shuffle(rows)
    folder = HERE / f"{key}_keyframes"
    folder.mkdir(exist_ok=True)
    blind, lookup = [], []
    for i, row in enumerate(rows):
        ident = f"v{i:04d}"
        names = []
        images = extract_keyframes(Path(row["video_path"]), num_frames=4, max_width=512)
        for j, image in enumerate(images):
            name = f"{ident}_{j}.jpg"
            image.save(folder / name, quality=92, subsampling=0)
            names.append(name)
        blind.append(dict(id=ident, prompt=row["prompt"], frames=names))
        lookup.append(
            dict(
                id=ident,
                **{k: row[k] for k in ("cohort", "seed", "policy", "prompt_idx")},
            )
        )
        if (i + 1) % 16 == 0:
            print(key, i + 1, flush=True)
    (folder / "manifest_keyframes.json").write_text(json.dumps(blind, indent=2))
    with (HERE / "inputs" / f"{key}_key.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=lookup[0])
        writer.writeheader()
        writer.writerows(lookup)
    output = HERE / f"{key}_keyframes_for_32b.tar.gz"
    with tarfile.open(output, "w:gz", compresslevel=3) as tar:
        tar.add(folder / "manifest_keyframes.json", arcname="manifest_keyframes.json")
        for row in blind:
            for name in row["frames"]:
                tar.add(folder / name, arcname=name)
    print(output, len(rows), "videos", output.stat().st_size, "bytes")


if __name__ == "__main__":
    if sys.argv[1] == "manifest":
        build()
    else:
        bundle(sys.argv[1])
