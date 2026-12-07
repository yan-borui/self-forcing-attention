"""Export time-aligned stills directly from silent experiment MP4s."""

import sys
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

LABELS = {
    "native": "BF16 + Wan",
    "native_tae": "BF16 + TAEW",
    "sage": "Sage 1 + Wan",
    "sage_tae": "Sage 1 + TAEW",
    "sage2": "Sage 2 + Wan",
    "sage2_early_write": "Sage 2 early + Wan",
    "sage2_tae": "Sage 2 + TAEW",
}


def sheet(filename, title, sources):
    numbers = (1, 51, 101, 151, 201)
    width, height = 312, 180
    left, top = 196, 61
    out = Image.new(
        "RGB", (left + width * len(numbers), top + len(sources) * (height + 4)), "white"
    )
    pen = ImageDraw.Draw(out)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    pen.text((10, 5), title, fill="#14213d", font=font)
    for col, number in enumerate(numbers):
        pen.text((left + col * width, 34), f"Frame {number}", fill="#333333", font=font)
    for row, (role, source) in enumerate(sources.items()):
        y = top + (height + 4) * row
        pen.text((10, y + 76), LABELS[role], fill="#14213d", font=font)
        with av.open(str(source)) as clip:
            stream = clip.streams.video[0]
            if (stream.width, stream.height, stream.average_rate) != (832, 480, 16):
                raise ValueError(source)
            for n, frame in enumerate(clip.decode(video=0), 1):
                if n in numbers:
                    thumb = frame.to_image().resize(
                        (width, height), Image.Resampling.LANCZOS
                    )
                    out.paste(thumb, (left + numbers.index(n) * width, y))
            if n != 201:
                raise ValueError((source, n))
    out.save(filename, quality=92, subsampling=0)


def main(study):
    out = study / "summary"
    for folder, name, desc, roles in (
        (
            "startup-vae/decode",
            "startup",
            "2028 / prompt 0 (line 17)  |  Same BF16 latent",
            ["native"],
        ),
        (
            "table-tennis",
            "2026-table-tennis",
            "2026 / table tennis  |  Archived latents, outside the 16 prompts",
            ["native", "sage"],
        ),
    ):
        clips = {
            k + suffix: study / folder / f"{k}-{decoder}.mp4"
            for k in roles
            for suffix, decoder in [("", "native"), ("_tae", "taew2_1")]
        }
        if all(f.is_file() for f in clips.values()):
            sheet(out / f"{name}.jpg", desc, clips)
    base = study / "seed-2028"
    for idx, line, desc in [(5, 167, "Toddler and teddy bear"), (7, 178, "Skate park")]:
        clips = {
            k: base / k / "videos" / f"{idx}-0_ema.mp4"
            for k in LABELS
            if (base / "clips" / f"{idx}-{k}.json").is_file()
        }
        if clips:
            sheet(out / f"2028-{line}.jpg", f"2028 / line {line}  |  {desc}", clips)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
