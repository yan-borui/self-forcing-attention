"""Read back the blind bundles and index selected frames for visual inspection."""

import csv
import json
import sys
import tarfile

from PIL import Image, ImageDraw, ImageFont

from inputs import HERE, PRESETS, VAE_POLICIES

FONTS = "/usr/share/fonts/truetype/dejavu/"
FRAMES = (1, 68, 134, 201)
NAMES = {
    "baseline": "Wan BF16",
    "taehv_compile": "TAE + compile",
    "stacked_balanced": "Balanced",
    "stacked_fast": "Fast",
    "stacked_balanced_sage": "Balanced + Sage",
    "stacked_fast_sage": "Fast + Sage",
    "native": "Wan BF16",
    "native_tae": "TAE",
    "sage": "Sage",
    "sage_tae": "Sage + TAE",
}


def index(key, expected):
    with tarfile.open(HERE / f"{key}_keyframes_for_32b.tar.gz") as tar:
        manifest = json.load(tar.extractfile("manifest_keyframes.json"))
        assert len(manifest) == expected
        files = set()
        for item in manifest:
            assert set(item) == {"id", "prompt", "frames"} and len(item["frames"]) == 4
            files.update(item["frames"])
        assert len(files) == 4 * expected
        for member in tar:
            if member.name == "manifest_keyframes.json":
                continue
            files.remove(member.name)
            with Image.open(tar.extractfile(member)) as image:
                assert image.size == (512, 295) and image.format == "JPEG"
                image.verify()
        assert not files
    print(key, expected, "videos,", 4 * expected, "validated JPEGs")
    entries = {item["id"]: item for item in manifest}
    with (HERE / "inputs" / f"{key}_key.csv").open() as f:
        return {
            (int(r["seed"]), r["policy"], int(r["prompt_idx"])): entries[r["id"]]
            for r in csv.DictReader(f)
        }


def contact(key, cases, policies, seed, i, title):
    width, height = 352, 203
    head, left, gap = 66, 184, 4
    sheet = Image.new(
        "RGB",
        (left + (width + gap) * 4, head + (height + gap) * len(policies)),
        "#10171E",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(FONTS + "DejaVuSans.ttf", 17)
    bold = ImageFont.truetype(FONTS + "DejaVuSans-Bold.ttf", 20)
    draw.text(
        (14, 8),
        f"{title}    /    prompt {i:02}    /    seed {seed}",
        font=bold,
        fill="#F1F4F9",
    )
    for col, frame in enumerate(FRAMES):
        draw.text(
            (left + col * (width + gap), 38),
            f"Frame {frame} / 201",
            font=font,
            fill="#B9C8D3",
        )
    for j, role in enumerate(policies):
        y = head + j * (height + gap)
        draw.text((12, y + height // 2 - 10), NAMES[role], font=font, fill="#E8EDF3")
        for col, filename in enumerate(cases[seed, role, i]["frames"]):
            with Image.open(HERE / f"{key}_keyframes" / filename) as img:
                sheet.paste(
                    img.resize((width, height), Image.Resampling.LANCZOS),
                    (left + col * (width + gap), y),
                )
    dest = HERE / "frames"
    dest.mkdir(exist_ok=True)
    sheet.save(dest / f"{key}_{seed}_p{i:02}.jpg", quality=90, subsampling=0)


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "vae_sage2":
        cases = index(which, 128)
        contact(which, cases, VAE_POLICIES, 2028, 5, "Toddler and teddy bear")
    elif which == "accel":
        cases = index(which, 96)
        for i, title in [
            (5, "Toddler and teddy bear"),
            (14, "Skateboarder"),
            (15, "Dancing llama"),
        ]:
            contact(which, cases, PRESETS, 2026 + i, i, title)
