"""Make CPU-only masked contact sheets for the frozen prompt order."""

import csv
import random
import sys
from pathlib import Path

import av
from PIL import Image, ImageDraw


def main(study, seed):
    base = study / f"seed-{seed}"
    if seed == 2026:
        base = study.parent / "scale-201-20261126" / base.name
    out = study / "review" / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + 192)
    numbers = (1, 51, 101, 151, 201)
    rows = []
    for idx in range(16):
        roles = ["sage", "early_write"]
        rng.shuffle(roles)
        sheet = Image.new("RGB", (830, 315), "white")
        draw = ImageDraw.Draw(sheet)
        for row, role in enumerate(["native", *roles]):
            label = ["Ref", "A", "B"][row]
            draw.text((1, 20 + row * 100), f"{idx} {label}", fill="black")
            filename = base / role / "videos" / f"{idx}-0_ema.mp4"
            with av.open(str(filename)) as video:
                for n, frame in enumerate(video.decode(video=0), 1):
                    if n in numbers:
                        thumb = frame.to_image().resize(
                            (158, 91), Image.Resampling.LANCZOS
                        )
                        sheet.paste(thumb, (38 + 158 * numbers.index(n), 8 + row * 100))
            if n != 201:
                raise ValueError(filename)
            rows.append((idx, label, role))
        sheet.save(out / f"{idx:02}.jpg", quality=87)
    with (out / "key.csv").open("w", newline="") as f:
        csv.writer(f).writerows([("prompt", "label", "policy"), *rows])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
