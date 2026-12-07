"""Check decoded video and frame colors with the prior 4090 experiment thresholds."""

import csv
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image


def inspect(filename, preview=None):
    channels = []
    with av.open(str(filename)) as f:
        assert f.streams.video[0].average_rate == 16
        for i, frame in enumerate(f.decode(video=0)):
            rgb = frame.to_ndarray(format="rgb24")
            assert rgb.shape == (480, 832, 3)
            channels.append(rgb[::8, ::8].mean(axis=(0, 1)) / 255)
            if preview is not None and i in (0, 67, 133, 200):
                preview.append(
                    frame.to_image().resize((320, 185), Image.Resampling.LANCZOS)
                )
    samples = np.asarray(channels)
    assert samples.shape == (201, 3)
    r, g, b = samples.T
    lum = samples @ [0.2126, 0.7152, 0.0722]
    return dict(
        frames=len(samples),
        mean_luma=lum.mean(),
        min_luma=lum.min(),
        red=r.mean(),
        green=g.mean(),
        blue=b.mean(),
        black_frames=int((samples.max(1) < 2 / 255).sum()),
        green_frames=int(((g > 0.5) & (np.maximum(r, b) < 0.05)).sum()),
    )


def main(root, preview=False):
    results = []
    tiles = [] if preview else None
    for filename in sorted(root.glob("*/prompt_*.mp4")):
        results.append(
            dict(filename=str(filename.relative_to(root)), **inspect(filename, tiles))
        )
    with (root / "colors.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    if preview:
        sheet = Image.new("RGB", (1280, 185 * len(results)))
        for i, img in enumerate(tiles):
            sheet.paste(img, (i % 4 * 320, i // 4 * 185))
        sheet.save(root / "preview.jpg", quality=90)
    print(
        len(results),
        "videos",
        "black",
        sum(r["black_frames"] for r in results),
        "green",
        sum(r["green_frames"] for r in results),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--preview" in sys.argv)
