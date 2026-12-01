"""Measure tail LPIPS between two exports of identical latents and one BF16 reference."""

import argparse
import csv
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import av
import lpips
import numpy as np
import torch


def tail_batches(container):
    frames = container.decode(video=0)
    tail = islice(frames, 177, 201)
    for batch in iter(lambda: list(islice(tail, 6)), []):
        pixels = np.stack([f.to_ndarray(format="rgb24") for f in batch])
        if pixels.shape[1:] != (480, 832, 3):
            raise ValueError(f"Unexpected decoded frame shape {pixels.shape}")
        yield torch.from_numpy(pixels).permute(0, 3, 1, 2).float().div_(255)


@torch.inference_mode()
def measure(study, original):
    prompts = (study / "prompts.txt").read_text().splitlines()
    if prompts != (original / "prompts.txt").read_text().splitlines()[: len(prompts)]:
        raise ValueError("Reference prompt order differs.")
    metric = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().cpu()
    rows = []
    for i in range(len(prompts)):
        stem = Path("videos") / f"{i}-0_ema.mp4"
        clips = [
            original / "native" / stem,
            study / "keep" / stem,
            study / "omit" / stem,
        ]
        ref_sage = original / "sage" / stem.with_suffix(".pt")
        archived = torch.load(ref_sage, map_location="cpu", weights_only=True)
        kept = torch.load(
            clips[1].with_suffix(".pt"), map_location="cpu", weights_only=True
        )
        same = torch.equal(archived, kept)
        values = {"keep_to_omit": [], "native_to_keep": [], "native_to_omit": []}
        with ExitStack() as stack:
            containers = [stack.enter_context(av.open(str(f))) for f in clips]
            if any(c.streams.video[0].frames != 201 for c in containers):
                raise ValueError("Expected three 201-frame videos.")
            for native, keep, omit in zip(
                *(tail_batches(c) for c in containers), strict=True
            ):
                for name, (a, b) in zip(
                    values, ((keep, omit), (native, keep), (native, omit))
                ):
                    values[name].extend(metric(a, b, normalize=True).flatten().tolist())
        if not all(len(x) == 24 for x in values.values()):
            raise ValueError(f"Missing tail frames for prompt {i}")
        means = {k: sum(v) / len(v) for k, v in values.items()}
        rows.append(
            dict(
                prompt=i,
                start_frame=178,
                end_frame=201,
                keep_matches_archived_sage_latent=same,
                **means,
                delta_to_native=means["native_to_omit"] - means["native_to_keep"],
            )
        )
    dest = study / "summary" / "decoded_fidelity.csv"
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    measure(args.study, args.original)
