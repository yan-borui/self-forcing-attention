"""Directly exercise one compiled Wan block with a strided, live HND cache view."""

import json
from importlib.metadata import version

import torch

from accel.fast_runtime import FastCausalBlock
from wan.modules.causal_model import CausalWanAttentionBlock


@torch.no_grad()
def main():
    torch.manual_seed(2026)
    assert version("sageattention") == "1.0.6"
    src = (
        CausalWanAttentionBlock(
            "t2v_cross_attn", 1536, 8960, 12, 12, 3, cross_attn_norm=True
        )
        .eval()
        .to(device="cuda", dtype=torch.bfloat16)
    )
    block = FastCausalBlock(src, attn_backend="sage")
    compiled = torch.compile(block, mode="default", dynamic=True)
    size = 1560 * 3

    def noise(*dims):
        return torch.randn(*dims, device="cuda", dtype=torch.bfloat16)

    k, v = (noise(1, 12, size * 4, 128) for _ in range(2))
    prefix = [buf[:, :, :size].clone() for buf in (k, v)]
    angles = torch.rand(1, size, 1, 64, device="cuda")
    output, k_new, v_new = compiled(
        noise(1, size, 1536),
        noise(1, 3, 6, 1536),
        angles.cos(),
        angles.sin(),
        k[:, :, : size * 2],
        v[:, :, : size * 2],
        noise(1, 12, 512, 128),
        noise(1, 12, 512, 128),
    )
    flags = {
        "past_k_unchanged": torch.equal(prefix[0], k[:, :, :size]),
        "past_v_unchanged": torch.equal(prefix[1], v[:, :, :size]),
        "current_k_written": torch.equal(k_new, k[:, :, size : size * 2]),
        "current_v_written": torch.equal(v_new, v[:, :, size : size * 2]),
        "finite": bool(torch.isfinite(output).all()),
    }
    print(
        json.dumps(
            dict(
                flags,
                history_tokens=size,
                backend=block.attn_backend,
                unique_graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"],
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
        )
    )
    if (
        not all(flags.values())
        or not torch._dynamo.utils.counters["stats"]["unique_graphs"]
    ):
        raise RuntimeError("The compiled single-block Sage cache check failed")


if __name__ == "__main__":
    main()
