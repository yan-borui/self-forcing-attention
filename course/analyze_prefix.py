"""Find the first unequal block in archived 201-frame paired latent trajectories.

Run under the study environment: python analyze_prefix.py STUDY > prefix_pairs.csv
Only reads the saved CPU tensors. No model or CUDA device is used.
"""

import argparse
import csv
import sys
from pathlib import Path

import torch


# Blocks are one-based. The expected index is a lower bound on the first change.
PAIRS = (
    ("native_write", "early_write", 6),
    ("native_write", "periodic_write", 3),
    ("early_write", "periodic_write", 3),
    ("native_write", "sage", 2),
    ("sage", "native_last_denoise", 1),
)


def main(study):
    torch.set_num_threads(2)
    source_lines = (study / "provenance/prompt_indices.txt").read_text().splitlines()
    policies = sorted({policy for a, b, _ in PAIRS for policy in (a, b)})
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "prompt",
            "source_line",
            "policy_a",
            "policy_b",
            "earliest_possible_block",
            "first_unequal_block",
            "equal_prefix_blocks",
        )
    )
    for idx, line in enumerate(source_lines):
        blocks = {}
        for policy in policies:
            filename = study / "seed-2026" / policy / "videos" / f"{idx}-0_ema.pt"
            z = torch.load(filename, weights_only=True, map_location="cpu")
            if tuple(z.shape) != (51, 16, 60, 104) or z.dtype != torch.bfloat16:
                raise ValueError(f"{filename}: {z.shape}, {z.dtype}")
            blocks[policy] = z.split(3)
        for a, b, lower_bound in PAIRS:
            prefix = 0
            for x, y in zip(blocks[a], blocks[b]):
                if not torch.equal(x, y):
                    break
                prefix += 1
            first = prefix + 1 if prefix < len(blocks[a]) else None
            writer.writerow((idx, line, a, b, lower_bound, first, prefix))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    main(parser.parse_args().study)
