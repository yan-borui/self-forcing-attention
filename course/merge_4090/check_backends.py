"""Check each installed Sage backend on a compiled Wan block and a live cache view."""

import json
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

import sageattention
import torch
from accel.fast_runtime import FastCausalBlock
from wan.modules.causal_model import CausalWanAttentionBlock


@torch.no_grad()
def check(backend):
    expected = {"sage": "1.0.6", "sage2": "2.2.0"}[backend]
    assert version("sageattention") == expected
    attention = import_module("wan.modules.attention")
    available = [
        i for i in (2, 3, 4) if getattr(attention, f"FLASH_ATTN_{i}_AVAILABLE")
    ]
    assert available == [2] and torch.cuda.get_device_capability() == (8, 9)
    torch.manual_seed(2026)
    src = (
        CausalWanAttentionBlock(
            "t2v_cross_attn", 1536, 8960, 12, 12, 3, cross_attn_norm=True
        )
        .eval()
        .to(device="cuda", dtype=torch.bfloat16)
    )
    block = FastCausalBlock(src, attn_backend=backend)
    compiled = torch.compile(block, dynamic=True, mode="default")
    size = 1560 * 3

    def noise(*dims):
        return torch.randn(*dims, dtype=torch.bfloat16, device="cuda")

    k, v = [noise(1, 12, 4 * size, 128) for _ in range(2)]
    history = [x[:, :, :size].clone() for x in (k, v)]
    phase = torch.rand(1, size, 1, 64, device="cuda")
    y, k_new, v_new = compiled(
        noise(1, size, 1536),
        noise(1, 3, 6, 1536),
        phase.cos(),
        phase.sin(),
        k[:, :, : 2 * size],
        v[:, :, : 2 * size],
        noise(1, 12, 512, 128),
        noise(1, 12, 512, 128),
    )
    flags = dict(
        past_k_unchanged=torch.equal(k[:, :, :size], history[0]),
        past_v_unchanged=torch.equal(v[:, :, :size], history[1]),
        current_k_written=torch.equal(k[:, :, size : 2 * size], k_new),
        current_v_written=torch.equal(v[:, :, size : 2 * size], v_new),
        finite=bool(torch.isfinite(y).all()),
    )
    result = dict(
        backend=backend,
        version=expected,
        file=sageattention.__file__,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(),
        flash_available=available,
        flash_attn=version("flash-attn"),
        history_tokens=size,
        **flags,
        unique_graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"],
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    print(json.dumps(result))
    assert all(flags.values()) and result["unique_graphs"] > 0
    out = Path(__file__).resolve().parents[1] / "provenance" / f"{backend}_kv.json"
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    check(sys.argv[1])
