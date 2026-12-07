"""Drop-in TAEHV lightweight VAE decoder wrapper matching WanVAEWrapper API."""

from typing import Optional
import torch
import torch.nn as nn

from demo_utils.taehv import TAEHV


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
        self.taehv = TAEHV(checkpoint_path=checkpoint_path).eval().requires_grad_(False)
        self.frames_to_trim = self.taehv.frames_to_trim  # 3 for (True, True) temporal upscale
        if device is not None:
            self.taehv.to(device=device, dtype=dtype)
        else:
            self.taehv.to(dtype=dtype)

        self._decode_fn = self.taehv.decode_video
        if compile_decoder:
            self._decode_fn = torch.compile(self.taehv.decode_video, mode="default")

    def decode_to_pixel(self, latent: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        """Decode latents [B, T_lat, 16, H, W] -> RGB in [-1, 1], shape [B, 4*T_lat-3, 3, 8H, 8W].

        Returns [-1, 1] to stay drop-in compatible with `WanVAEWrapper.decode_to_pixel`,
        which callers map to [0, 1] via `(video * 0.5 + 0.5).clamp(0, 1)`.
        """
        x = latent.to(dtype=self.dtype)
        rgb_01 = self._decode_fn(x, parallel=self.parallel, show_progress_bar=False)
        if self.frames_to_trim > 0 and rgb_01.shape[1] > self.frames_to_trim:
            rgb_01 = rgb_01[:, self.frames_to_trim :]
        rgb_m11 = rgb_01.float().clamp_(0.0, 1.0).mul_(2.0).sub_(1.0)
        return rgb_m11
