"""Run multiple acceleration presets sequentially in one process (loading Wan2.1 weights once)."""

import argparse
import csv
import gc
import json
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from accel.pipeline_accel import AcceleratedCausalPipeline, build_presets
from accel.run_accel_study import load_base_pipeline, save_mp4


def main():
    presets_map = build_presets()
    parser = argparse.ArgumentParser(description="Batch-run multiple Self Forcing acceleration presets")
    parser.add_argument("--presets", type=str, required=True, help="Comma-separated preset names")
    parser.add_argument("--config_path", type=str, default="configs/self_forcing_dmd.yaml")
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/self_forcing_dmd.pt")
    parser.add_argument("--data_path", type=str, default="accel/prompts_scale201.txt")
    parser.add_argument("--max_prompts", type=int, default=0)
    parser.add_argument("--num_output_frames", type=int, default=51)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup_runs", type=int, default=1)
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--no_save_video", action="store_true")
    args = parser.parse_args()

    preset_names = [x.strip() for x in args.presets.split(",") if x.strip()]
    for name in preset_names:
        if name not in presets_map:
            raise ValueError(f"Unknown preset '{name}'. Available: {sorted(presets_map.keys())}")

    prompts = [line.strip() for line in Path(args.data_path).read_text().splitlines() if line.strip()]
    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    print(f"Loading Wan2.1 + Self Forcing weights once for {len(preset_names)} presets x {len(prompts)} prompts...", flush=True)
    base_pipe = load_base_pipeline(args.config_path, args.checkpoint_path, device)

    all_aggs = []
    for name in preset_names:
        out_dir = out_root / name
        agg_path = out_dir / "aggregate.json"
        if args.skip_existing and agg_path.exists():
            print(f"[SKIP] {name} already finished at {agg_path}", flush=True)
            all_aggs.append(json.loads(agg_path.read_text()))
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = presets_map[name]
        print(f"\n================ PRESET: {name} ================", flush=True)

        # Reset Dynamo cache between presets so compiled graphs don't cross-pollute or exhaust cache limit
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

        accel_pipe = AcceleratedCausalPipeline(base_pipe, cfg, device)

        for w_idx in range(args.warmup_runs):
            _, _, w_stats = accel_pipe.inference(
                prompt=prompts[0],
                num_output_frames=args.num_output_frames,
                seed=args.seed + 9999 + w_idx,
                return_latents=False,
            )
            print(
                f"  [warmup {w_idx+1}] total={w_stats['total_s']:.3f}s "
                f"(dit={w_stats['dit_s']:.3f}s, vae={w_stats['vae_s']:.3f}s, fwds={w_stats['dit_forwards']})",
                flush=True,
            )

        rows = []
        for p_idx, prompt in enumerate(prompts):
            p_seed = args.seed + p_idx
            video, _, stats = accel_pipe.inference(
                prompt=prompt,
                num_output_frames=args.num_output_frames,
                seed=p_seed,
                return_latents=False,
            )
            vid_path = out_dir / f"prompt_{p_idx:02d}.mp4"
            if not args.no_save_video:
                save_mp4(vid_path, video[0], fps=16)
            del video

            rows.append(
                {
                    "prompt_idx": p_idx,
                    "seed": p_seed,
                    "video_path": str(vid_path),
                    "prompt": prompt,
                    **stats,
                }
            )
            print(
                f"  [{name}] p{p_idx:02d}: total={stats['total_s']:.3f}s ({stats['fps']:.1f} FPS) | "
                f"text={stats['text_s']:.3f}s denoise={stats['denoise_s']:.3f}s "
                f"write={stats['write_s']:.3f}s vae={stats['vae_s']:.3f}s | peak={stats['peak_mib']:.0f} MiB",
                flush=True,
            )

        csv_path = out_dir / "summary.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        med_total = statistics.median(r["total_s"] for r in rows)
        agg = {
            "preset": name,
            "config": asdict(cfg),
            "num_prompts": len(rows),
            "num_output_frames": args.num_output_frames,
            "num_rgb_frames": rows[0]["num_rgb_frames"],
            "dit_forwards": rows[0]["dit_forwards"],
            "denoise_forwards": rows[0]["denoise_forwards"],
            "write_forwards": rows[0]["write_forwards"],
            "median_total_s": med_total,
            "mean_total_s": statistics.mean(r["total_s"] for r in rows),
            "median_fps": rows[0]["num_rgb_frames"] / med_total,
            "median_text_s": statistics.median(r["text_s"] for r in rows),
            "median_denoise_s": statistics.median(r["denoise_s"] for r in rows),
            "median_write_s": statistics.median(r["write_s"] for r in rows),
            "median_dit_s": statistics.median(r["dit_s"] for r in rows),
            "median_vae_s": statistics.median(r["vae_s"] for r in rows),
            "max_peak_mib": max(r["peak_mib"] for r in rows),
        }
        agg_path.write_text(json.dumps(agg, indent=2))
        all_aggs.append(agg)
        print(
            f"  >>> {name}: median={med_total:.3f}s ({agg['median_fps']:.1f} FPS) | "
            f"dit={agg['median_dit_s']:.3f}s vae={agg['median_vae_s']:.3f}s fwds={agg['dit_forwards']}",
            flush=True,
        )

        # Free fast_model/kv caches before next preset
        del accel_pipe
        base_pipe.kv_cache1 = None
        base_pipe.crossattn_cache = None
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    (out_root / "batch_timing_summary.json").write_text(json.dumps(all_aggs, indent=2))
    print("\nBATCH_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
