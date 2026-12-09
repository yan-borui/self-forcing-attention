"""Main experiment runner for Self Forcing Full-Stack Acceleration + Quality Preservation."""

import argparse
import csv
import json
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av
import torch
from omegaconf import OmegaConf

from pipeline.causal_inference import CausalInferencePipeline
from demo_utils.memory import DynamicSwapInstaller
from accel.pipeline_accel import AcceleratedCausalPipeline, build_presets


def save_mp4(path: Path, video_tchw_01: torch.Tensor, fps: int = 16) -> None:
    """Save `[T, 3, H, W]` float tensor in [0, 1] to H.264 MP4 via PyAV."""
    vid = (video_tchw_01.detach().float().clamp(0, 1) * 255.0).round().to(torch.uint8)
    arr = vid.permute(0, 2, 3, 1).contiguous().cpu().numpy()  # [T, H, W, 3]
    _, h, w, _ = arr.shape
    with av.open(str(path), mode="w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "veryfast"}
        for frame_rgb in arr:
            frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def load_base_pipeline(config_path: str, checkpoint_path: str, device: torch.device) -> CausalInferencePipeline:
    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default_config.yaml"),
        OmegaConf.load(config_path),
    )
    cfg.num_frame_per_block = 3
    cfg.model_kwargs = OmegaConf.create({"local_attn_size": 21})
    pipe = CausalInferencePipeline(cfg, device=device)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    pipe.generator.load_state_dict(state_dict["generator_ema"])
    pipe.text_encoder.to(device="cpu", dtype=torch.bfloat16).eval()
    DynamicSwapInstaller.install_model(pipe.text_encoder, device=device)
    pipe.generator.to(device=device, dtype=torch.bfloat16).eval()
    pipe.vae.to(device=device, dtype=torch.bfloat16).eval()
    return pipe


def main():
    presets = build_presets()
    parser = argparse.ArgumentParser(description="Run Self Forcing Acceleration Study")
    parser.add_argument("--preset", type=str, required=True, choices=sorted(presets.keys()))
    parser.add_argument("--config_path", type=str, default="configs/self_forcing_dmd.yaml")
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/self_forcing_dmd.pt")
    parser.add_argument("--data_path", type=str, default="accel/prompts_scale201.txt")
    parser.add_argument("--max_prompts", type=int, default=0, help="0 means all prompts")
    parser.add_argument("--num_output_frames", type=int, default=51, help="51 latents -> 201 RGB frames")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup_runs", type=int, default=1, help="Warm-up full runs before timed prompts")
    parser.add_argument("--attn_backend", type=str, default=None, choices=["sdpa", "sage"], help="Override FastCausalBlock attention backend")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--save_latents", action="store_true")
    parser.add_argument("--no_save_video", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = [line.strip() for line in Path(args.data_path).read_text().splitlines() if line.strip()]
    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]

    device = torch.device("cuda")
    cfg = presets[args.preset]
    if args.attn_backend is not None:
        cfg.attn_backend = args.attn_backend
    print(f"=== Running preset: {cfg.name} | prompts={len(prompts)} | frames={args.num_output_frames} ===", flush=True)
    print(json.dumps(asdict(cfg), indent=2), flush=True)

    base_pipe = load_base_pipeline(args.config_path, args.checkpoint_path, device)
    accel_pipe = AcceleratedCausalPipeline(base_pipe, cfg, device)

    # Warm-up (critical for torch.compile & FA4/cuDNN JIT so timed prompts reflect steady-state latency!)
    for w_idx in range(args.warmup_runs):
        print(f"Warmup {w_idx + 1}/{args.warmup_runs}...", flush=True)
        _, _, w_stats = accel_pipe.inference(
            prompt=prompts[0],
            num_output_frames=args.num_output_frames,
            seed=args.seed + 9999 + w_idx,
            return_latents=False,
        )
        print(f"  Warmup {w_idx + 1} done: total={w_stats['total_s']:.3f}s (dit={w_stats['dit_s']:.3f}s, vae={w_stats['vae_s']:.3f}s)", flush=True)

    rows = []
    for p_idx, prompt in enumerate(prompts):
        p_seed = args.seed + p_idx
        video, latents, stats = accel_pipe.inference(
            prompt=prompt,
            num_output_frames=args.num_output_frames,
            seed=p_seed,
            return_latents=args.save_latents,
        )
        vid_path = out_dir / f"prompt_{p_idx:02d}.mp4"
        if not args.no_save_video:
            save_mp4(vid_path, video[0], fps=16)
        if args.save_latents and latents is not None:
            torch.save(latents.cpu(), out_dir / f"prompt_{p_idx:02d}_latents.pt")

        row = {
            "prompt_idx": p_idx,
            "seed": p_seed,
            "video_path": str(vid_path),
            "prompt": prompt,
            **stats,
        }
        rows.append(row)
        print(
            f"[{cfg.name}] prompt {p_idx:02d}/{len(prompts)-1:02d} | "
            f"total={stats['total_s']:.3f}s ({stats['fps']:.1f} FPS) | "
            f"text={stats['text_s']:.3f}s denoise={stats['denoise_s']:.3f}s "
            f"write={stats['write_s']:.3f}s vae={stats['vae_s']:.3f}s | "
            f"fwds={stats['dit_forwards']} peak={stats['peak_mib']:.0f} MiB",
            flush=True,
        )

    # Write per-prompt CSV
    csv_path = out_dir / "summary.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # Aggregate summary JSON
    med_total = statistics.median(r["total_s"] for r in rows)
    mean_total = statistics.mean(r["total_s"] for r in rows)
    agg = {
        "preset": cfg.name,
        "config": asdict(cfg),
        "num_prompts": len(rows),
        "num_output_frames": args.num_output_frames,
        "num_rgb_frames": rows[0]["num_rgb_frames"],
        "dit_forwards": rows[0]["dit_forwards"],
        "denoise_forwards": rows[0]["denoise_forwards"],
        "write_forwards": rows[0]["write_forwards"],
        "median_total_s": med_total,
        "mean_total_s": mean_total,
        "median_fps": rows[0]["num_rgb_frames"] / med_total,
        "median_text_s": statistics.median(r["text_s"] for r in rows),
        "median_denoise_s": statistics.median(r["denoise_s"] for r in rows),
        "median_write_s": statistics.median(r["write_s"] for r in rows),
        "median_dit_s": statistics.median(r["dit_s"] for r in rows),
        "median_vae_s": statistics.median(r["vae_s"] for r in rows),
        "max_peak_mib": max(r["peak_mib"] for r in rows),
    }
    (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2))
    print(
        f"=== DONE {cfg.name}: median_total={med_total:.3f}s ({agg['median_fps']:.1f} FPS) | "
        f"dit={agg['median_dit_s']:.3f}s (denoise={agg['median_denoise_s']:.3f}s, write={agg['median_write_s']:.3f}s) | "
        f"vae={agg['median_vae_s']:.3f}s | peak={agg['max_peak_mib']:.0f} MiB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
