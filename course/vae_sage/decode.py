"""Decode saved latents on the experiment GPU. No sampling or attention is timed here."""

import json
import os
import sys
import time
from pathlib import Path

import torch
from torchvision.io import write_video

from utils.wan_wrapper import WanVAEWrapper
from variant import TAEW2_1Wrapper


@torch.no_grad()
def decode(decoder, dest, clips):
    model = (
        WanVAEWrapper()
        if decoder == "native"
        else TAEW2_1Wrapper(os.environ["TAEW_WEIGHTS"])
    )
    model = model.eval().to("cuda", dtype=torch.bfloat16)
    dest.mkdir(parents=True, exist_ok=True)
    for filename in clips:
        z = torch.load(filename, weights_only=True, map_location="cpu").unsqueeze(0)
        if tuple(z.shape) != (1, 51, 16, 60, 104) or z.dtype != torch.bfloat16:
            raise ValueError((filename, z.shape, z.dtype))
        z = z.cuda()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        pixels = model.decode_to_pixel(z, use_cache=False)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**20
        if pixels.shape != (1, 201, 3, 480, 832) or not pixels.isfinite().all():
            raise ValueError(f"Invalid pixels from {decoder}: {pixels.shape}")
        lo, hi = torch.aminmax(pixels)
        if lo < -1 or hi > 1:
            raise ValueError((lo, hi))
        rgb = pixels[0].mul_(0.5).add_(0.5)
        channels = rgb.mean(dim=(2, 3))
        luma = channels @ channels.new_tensor([0.2126, 0.7152, 0.0722])
        info = dict(
            source=str(filename),
            decoder=decoder,
            seconds=seconds,
            peak_mib=peak,
            latent=list(z.shape),
            dtype=str(z.dtype),
            rgb_shape=list(pixels.shape),
            decoder_range=[lo.item(), hi.item()],
            rgb_range=[rgb.min().item(), rgb.max().item()],
            mean_rgb=channels.mean(0).tolist(),
            mean_luma=luma.mean().item(),
            min_luma=luma.min().item(),
            max_luma=luma.max().item(),
        )
        stem = dest / f"{filename.parents[1].name}-{decoder}"
        stem.with_suffix(".json").write_text(
            json.dumps(info, indent=2, allow_nan=False)
        )
        print(json.dumps(info), flush=True)
        write_video(
            str(stem.with_suffix(".mp4")), rgb.permute(0, 2, 3, 1).cpu() * 255, fps=16
        )
        model.model.clear_cache()
        del z, rgb, pixels


if __name__ == "__main__":
    decode(sys.argv[1], Path(sys.argv[2]), [Path(s) for s in sys.argv[3:]])
