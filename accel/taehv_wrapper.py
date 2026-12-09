"""Drop-in TAEHV lightweight VAE decoder wrapper matching WanVAEWrapper API."""

import os
from typing import Optional
import torch
import torch.nn as nn

from taehv import MemBlock, TAEHV


class TAEHVWrapper(nn.Module):
    """Wraps TAEHV (`taew2_1.pth`) with exact Wan2.1 201-frame alignment.

    Wan2.1 VAE maps `T` latent frames -> `1 + (T - 1) * 4` RGB frames (e.g., 51 -> 201).
    TAEHV maps `T` latent frames -> `T * 4` RGB frames (e.g., 51 -> 204), where the
    first `frames_to_trim = 3` frames are causal warm-up padding. Slicing `[:, 3:]`
    restores exact frame-for-frame alignment with Wan2.1 VAE (verified: PSNR=32.51 dB,
    LPIPS=0.0301 vs wrong tail trim `[:, :-3]` PSNR=19.92 dB, LPIPS=0.0950).
    """

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/taew2_1.pth",
        parallel: bool = True,
        compile_decoder: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.parallel = parallel
        self.dtype = dtype
        weights = os.environ.get("TAEW_WEIGHTS", checkpoint_path)
        self.taehv = TAEHV(checkpoint_path=weights).eval().requires_grad_(False)
        del self.taehv.encoder
        self.frames_to_trim = self.taehv.frames_to_trim  # 3 for (True, True) temporal upscale
        assert self.frames_to_trim == 3
        if device is not None:
            self.taehv.to(device=device, dtype=dtype)
        else:
            self.taehv.to(dtype=dtype)

        self._decode_fn = self._window
        if compile_decoder:
            self._decode_fn = torch.compile(self._window, mode="default")

    def _window(self, latent, history):
        # Preserve the causal input of each MemBlock across time windows.
        n = latent.shape[0]
        x = latent.flatten(0, 1)
        updated = {}
        for i, layer in enumerate(self.taehv.decoder):
            if isinstance(layer, MemBlock):
                sequence = x.reshape(n, -1, *x.shape[1:])
                prev = history[i] if history else torch.zeros_like(sequence[:, :1])
                past = torch.cat((prev, sequence[:, :-1]), 1)
                updated[i] = sequence[:, -1:].clone()
                x = layer(x, past.flatten(0, 1))
            else:
                x = layer(x)
        return self.taehv.postprocess_output_frames(x.reshape(n, -1, *x.shape[1:])), updated

    def decode_to_pixel(self, latent: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        """Decode latents [B, T_lat, 16, H, W] -> RGB in [-1, 1], shape [B, 4*T_lat-3, 3, 8H, 8W].

        Returns [-1, 1] to stay drop-in compatible with `WanVAEWrapper.decode_to_pixel`,
        which callers map to [0, 1] via `(video * 0.5 + 0.5).clamp(0, 1)`.
        """
        x = latent.to(dtype=self.dtype)
        outputs, history = [], {}
        for window in x.split(3, dim=1):
            decoded, history = self._decode_fn(window, history)
            outputs.append(decoded)
        rgb_01 = torch.cat(outputs, dim=1)
        if self.frames_to_trim > 0 and rgb_01.shape[1] > self.frames_to_trim:
            rgb_01 = rgb_01[:, self.frames_to_trim :]
        rgb_m11 = rgb_01.float().clamp_(0.0, 1.0).mul_(2.0).sub_(1.0)
        assert rgb_m11.shape[1] == 4 * x.shape[1] - 3
        return rgb_m11
