"""Self-contained video I/O, independent quality evaluators (DINOv1/OpenCLIP), and VLM judge helpers."""

import json
import re
from pathlib import Path
from typing import Dict, List

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import wilcoxon

DEFAULT_VLM_PATH = (
    "/efs/huggingface/models/"
    "Qwen__Qwen3-VL-32B-Instruct@0cfaf48183f594c314753d30a4c4974bc75f3ccb"
)


def read_mp4_rgb(path: Path) -> torch.Tensor:
    """Decode an MP4 file into a float32 RGB tensor of shape `[T, 3, H, W]` in `[0, 1]`."""
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            arr = frame.to_ndarray(format="rgb24")
            frames.append(torch.from_numpy(arr).permute(2, 0, 1))
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return torch.stack(frames, dim=0).float() / 255.0


def extract_keyframes(video_path: Path, num_frames: int = 4, max_width: int = 512) -> List[Image.Image]:
    """Sample `num_frames` uniformly spaced RGB PIL images from start to end of a video."""
    frames = []
    with av.open(str(video_path)) as container:
        for f in container.decode(video=0):
            frames.append(f.to_image())
    n = len(frames)
    if n == 0:
        raise RuntimeError(f"Empty video: {video_path}")
    indices = [int(round(i * (n - 1) / max(1, num_frames - 1))) for i in range(num_frames)]
    out = []
    for idx in indices:
        im = frames[idx]
        if im.width > max_width:
            h = int(round(im.height * max_width / im.width))
            im = im.resize((max_width, h), Image.Resampling.LANCZOS)
        out.append(im)
    return out


def parse_json_scores(text: str) -> Dict[str, object]:
    """Extract structured 1–5 VLM judge ratings from model JSON output."""
    cleaned = text.strip()
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        raise ValueError(f"No JSON object found in VLM output: {cleaned[:300]}")
    obj = json.loads(m.group(0))
    keys = [
        "subject_consistency",
        "attribute_adherence",
        "motion_naturalness",
        "visual_quality",
        "overall",
    ]
    res: Dict[str, object] = {k: float(obj[k]) for k in keys}
    res["reason"] = str(obj.get("reason", ""))[:200]
    return res


def paired_wilcoxon(rows_a: List[dict], rows_b: List[dict], metric: str) -> dict:
    """Two-sided paired Wilcoxon signed-rank test aligned on `prompt_index`."""
    map_a = {int(r["prompt_index"]): float(r[metric]) for r in rows_a}
    map_b = {int(r["prompt_index"]): float(r[metric]) for r in rows_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    diffs = [map_a[i] - map_b[i] for i in common]
    wins = sum(1 for d in diffs if d > 0)
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    pval = float(wilcoxon(nonzero, alternative="two-sided")[1]) if nonzero else 1.0
    return {
        "n": len(common),
        "mean_a": round(float(np.mean([map_a[i] for i in common])), 4),
        "mean_b": round(float(np.mean([map_b[i] for i in common])), 4),
        "mean_diff": round(float(np.mean(diffs)), 4),
        "wins_a": int(wins),
        "wilcoxon_p": round(pval, 5),
    }


class IndependentEvaluator:
    """Reference-free DINOv1 ViT-B/16 (subject) and OpenCLIP ViT-L/14 (semantics) evaluator."""

    def __init__(
        self,
        device: torch.device,
        clip_model: str = "ViT-L-14",
        clip_pretrained: str = "openai",
        dino_model: str = "facebook/dino-vitb16",
    ):
        self.device = device
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        import open_clip
        from transformers import AutoModel

        self.clip_model, _, _ = open_clip.create_model_and_transforms(
            clip_model, pretrained=clip_pretrained
        )
        self.clip_model = self.clip_model.to(device=device, dtype=self.dtype).eval()
        self.clip_tokenizer = open_clip.get_tokenizer(clip_model)
        self.clip_text_cache: Dict[str, torch.Tensor] = {}

        self.dino_model = AutoModel.from_pretrained(dino_model).to(device=device, dtype=self.dtype).eval()

        self.clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
        self.dino_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.dino_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_text(self, prompt: str) -> torch.Tensor:
        if prompt not in self.clip_text_cache:
            tok = self.clip_tokenizer([prompt]).to(self.device)
            feat = self.clip_model.encode_text(tok).float()
            self.clip_text_cache[prompt] = F.normalize(feat, dim=-1)
        return self.clip_text_cache[prompt]

    @torch.no_grad()
    def encode_clip_frames(self, frames: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
        feats = []
        size = self.clip_model.visual.image_size
        if not isinstance(size, (tuple, list)):
            size = (size, size)
        for i in range(0, frames.shape[0], batch_size):
            x = frames[i : i + batch_size].to(self.device)
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
            x = (x - self.clip_mean) / self.clip_std
            f = self.clip_model.encode_image(x.to(self.dtype)).float()
            feats.append(F.normalize(f, dim=-1))
        return torch.cat(feats, dim=0)

    @torch.no_grad()
    def encode_dino_frames(self, frames: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
        feats = []
        for i in range(0, frames.shape[0], batch_size):
            x = frames[i : i + batch_size].to(self.device)
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - self.dino_mean) / self.dino_std
            out = self.dino_model(pixel_values=x.to(self.dtype))
            f = out.last_hidden_state[:, 0].float()
            feats.append(F.normalize(f, dim=-1))
        return torch.cat(feats, dim=0)

    @torch.no_grad()
    def evaluate_video(self, video_path: Path, prompt: str) -> Dict[str, float]:
        rgb = read_mp4_rgb(video_path)
        t_total = rgb.shape[0]
        sample_idx = list(range(0, t_total, 4))
        if sample_idx[-1] != t_total - 1:
            sample_idx.append(t_total - 1)
        sampled = rgb[sample_idx]

        # 1. DINOv1 Subject Consistency & Tail Anchor
        dino_f = self.encode_dino_frames(sampled)
        sim_to_first = (dino_f[1:] * dino_f[0:1]).sum(dim=-1)
        sim_to_prev = (dino_f[1:] * dino_f[:-1]).sum(dim=-1)
        vbench_subject = float((0.5 * (sim_to_first + sim_to_prev)).mean().item())

        tail_n = max(4, len(sample_idx) // 4)
        early_anchor = F.normalize(dino_f[:tail_n].mean(dim=0, keepdim=True), dim=-1)
        dino_tail_anchor = float((dino_f[-tail_n:] * early_anchor).sum(dim=-1).mean().item())

        # 2. OpenCLIP ViT-L/14 Text-Video Alignment
        txt_f = self.encode_text(prompt)
        clip_f = self.encode_clip_frames(sampled)
        clip_sims = (clip_f * txt_f).sum(dim=-1)
        n_s = len(sample_idx)
        clip_full = float(clip_sims.mean().item())
        clip_tail = float(clip_sims[-max(1, n_s // 4) :].mean().item())

        return {
            "num_frames": int(t_total),
            "vbench_subject": vbench_subject,
            "dino_tail_anchor": dino_tail_anchor,
            "clip_full": clip_full,
            "clip_tail": clip_tail,
        }
