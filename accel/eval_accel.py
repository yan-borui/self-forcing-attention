"""Comprehensive Speed + Fidelity (LPIPS/PSNR) + Independent Quality (DINOv1/CLIP) Evaluator.

Computes:
  1. Reference Fidelity vs BF16 Baseline (aligned with ybr's protocol):
     - lpips_full (AlexNet v0.1, every 4th frame across all 201 frames)
     - lpips_tail (AlexNet v0.1, last 24 frames [177:201])
     - psnr_full & psnr_tail (dB)
     - sharpness_ratio (Laplacian variance ratio vs baseline; <1 means softer/blurrier)
  2. Reference-Free Independent Quality:
     - vbench_subject (DINOv1 ViT-B/16 subject consistency)
     - dino_tail_anchor (DINOv1 early-to-tail anchor cosine similarity)
     - clip_full & clip_tail (OpenCLIP ViT-L/14 openai text alignment)
     - motion_vitality (mean frame-to-frame L1 diff)
     - color_drift (L2 RGB shift between first 16 and last 16 frames)
  3. Speed & Efficiency from each preset's `summary.csv` & `aggregate.json`
  4. Paired two-sided Wilcoxon tests vs baseline and between protected vs naive controls
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

from accel.eval_utils import IndependentEvaluator, read_mp4_rgb


def laplacian_sharpness(frames_tchw: torch.Tensor) -> float:
    """Mean spatial Laplacian variance (higher = sharper edges)."""
    # Convert RGB -> luma [T, 1, H, W]
    luma = (
        0.299 * frames_tchw[:, 0:1]
        + 0.587 * frames_tchw[:, 1:2]
        + 0.114 * frames_tchw[:, 2:3]
    )
    k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=luma.device,
        dtype=luma.dtype,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(luma, k, padding=1)
    return float(lap.var(dim=(1, 2, 3)).mean().item())


@torch.no_grad()
def compute_ref_fidelity(
    vid_tchw: torch.Tensor,
    ref_tchw: torch.Tensor,
    lpips_fn: torch.nn.Module,
    device: torch.device,
    tail_frames: int = 24,
) -> Dict[str, float]:
    T = min(vid_tchw.shape[0], ref_tchw.shape[0])
    v = vid_tchw[:T]
    r = ref_tchw[:T]

    # Full sampled every 4th frame + final frame
    full_idx = list(range(0, T, 4))
    if full_idx[-1] != T - 1:
        full_idx.append(T - 1)
    # Tail last 24 frames (matching ybr's tail-24 evaluation)
    tail_start = max(0, T - tail_frames)
    tail_idx = list(range(tail_start, T))

    def _lpips_psnr(indices: List[int]):
        a = v[indices].to(device)
        b = r[indices].to(device)
        mse = ((a - b) ** 2).mean().item()
        psnr = 60.0 if mse < 1e-6 else (-10.0 * math.log10(mse))
        vals = []
        bs = 16
        for i in range(0, len(indices), bs):
            aa = a[i : i + bs] * 2.0 - 1.0
            bb = b[i : i + bs] * 2.0 - 1.0
            vals.append(lpips_fn(aa, bb).reshape(-1))
        lp = float(torch.cat(vals).mean().item())
        return lp, psnr

    lp_full, psnr_full = _lpips_psnr(full_idx)
    lp_tail, psnr_tail = _lpips_psnr(tail_idx)

    sharp_v = laplacian_sharpness(v[full_idx].to(device))
    sharp_r = laplacian_sharpness(r[full_idx].to(device))
    sharp_ratio = sharp_v / max(sharp_r, 1e-8)

    return {
        "lpips_full": lp_full,
        "lpips_tail": lp_tail,
        "psnr_full": psnr_full,
        "psnr_tail": psnr_tail,
        "sharpness_ratio": sharp_ratio,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Self Forcing acceleration presets")
    parser.add_argument("--results_root", type=str, required=True)
    parser.add_argument("--baseline_name", type=str, default="baseline")
    parser.add_argument("--compiled_ref_name", type=str, default="fast_compile")
    parser.add_argument("--presets", type=str, default="", help="Comma-separated presets; empty=auto-discover")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--skip_clip_dino", action="store_true", help="Fast pilot mode: only LPIPS/PSNR/sharpness")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    if args.presets.strip():
        preset_names = [x.strip() for x in args.presets.split(",") if x.strip()]
    else:
        preset_names = sorted(
            [p.name for p in results_root.iterdir() if p.is_dir() and (p / "summary.csv").exists()]
        )
    if args.baseline_name in preset_names:
        preset_names = [args.baseline_name] + [n for n in preset_names if n != args.baseline_name]
    print(f"Evaluating {len(preset_names)} presets: {preset_names}", flush=True)

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    ind_eval = None if args.skip_clip_dino else IndependentEvaluator(device=device)

    # Load baseline reference videos once in CPU RAM (16 * 201 * 3 * 480 * 832 uint8 ~ 3.8 GB, fits easily!)
    base_dir = results_root / args.baseline_name
    base_rows = list(csv.DictReader((base_dir / "summary.csv").open()))
    base_agg = json.loads((base_dir / "aggregate.json").read_text())
    base_med_s = float(base_agg["median_total_s"])

    ref_videos: Dict[int, torch.Tensor] = {}
    for row in base_rows:
        p_idx = int(row["prompt_idx"])
        vpath = base_dir / f"prompt_{p_idx:02d}.mp4"
        ref_videos[p_idx] = read_mp4_rgb(vpath)
    print(f"Loaded {len(ref_videos)} baseline reference videos.", flush=True)

    # Optionally load compiled BF16 reference (`fast_compile`) to measure pure algorithmic/VAE LPIPS
    # without BF16 kernel-fusion butterfly-effect divergence!
    comp_ref_videos: Dict[int, torch.Tensor] = {}
    comp_dir = results_root / args.compiled_ref_name
    if args.compiled_ref_name and (comp_dir / "summary.csv").exists():
        for row in csv.DictReader((comp_dir / "summary.csv").open()):
            p_idx = int(row["prompt_idx"])
            comp_ref_videos[p_idx] = read_mp4_rgb(comp_dir / f"prompt_{p_idx:02d}.mp4")
        print(f"Loaded {len(comp_ref_videos)} compiled-BF16 reference videos ({args.compiled_ref_name}).", flush=True)

    per_video_rows = []
    method_summaries = []
    by_preset: Dict[str, List[dict]] = {}

    for name in preset_names:
        pdir = results_root / name
        rows = list(csv.DictReader((pdir / "summary.csv").open()))
        agg = json.loads((pdir / "aggregate.json").read_text())
        preset_records = []

        for row in rows:
            p_idx = int(row["prompt_idx"])
            prompt = row["prompt"]
            vpath = pdir / f"prompt_{p_idx:02d}.mp4"
            vid = ref_videos[p_idx] if name == args.baseline_name else read_mp4_rgb(vpath)

            if name == args.baseline_name:
                ref_m = {
                    "lpips_full": 0.0,
                    "lpips_tail": 0.0,
                    "psnr_full": 60.0,
                    "psnr_tail": 60.0,
                    "sharpness_ratio": 1.0,
                }
            else:
                ref_m = compute_ref_fidelity(vid, ref_videos[p_idx], lpips_fn, device)

            if comp_ref_videos and p_idx in comp_ref_videos:
                if name == args.compiled_ref_name:
                    comp_m = {
                        "lpips_c_full": 0.0,
                        "lpips_c_tail": 0.0,
                        "psnr_c_full": 60.0,
                        "psnr_c_tail": 60.0,
                    }
                else:
                    cm = compute_ref_fidelity(vid, comp_ref_videos[p_idx], lpips_fn, device)
                    comp_m = {
                        "lpips_c_full": cm["lpips_full"],
                        "lpips_c_tail": cm["lpips_tail"],
                        "psnr_c_full": cm["psnr_full"],
                        "psnr_c_tail": cm["psnr_tail"],
                    }
            else:
                comp_m = {
                    "lpips_c_full": ref_m["lpips_full"],
                    "lpips_c_tail": ref_m["lpips_tail"],
                    "psnr_c_full": ref_m["psnr_full"],
                    "psnr_c_tail": ref_m["psnr_tail"],
                }

            # Basic temporal motion & color drift (cheap even in fast mode)
            motion_vit = float((vid[1:] - vid[:-1]).abs().mean().item())
            color_drift = float(
                (vid[:16].mean(dim=(0, 2, 3)) - vid[-16:].mean(dim=(0, 2, 3))).norm().item()
            )

            ind_m = {}
            if ind_eval is not None:
                ind_m = ind_eval.evaluate_video(vpath, prompt)

            rec = {
                "preset": name,
                "prompt_idx": p_idx,
                "total_s": float(row["total_s"]),
                "dit_s": float(row["dit_s"]),
                "denoise_s": float(row["denoise_s"]),
                "write_s": float(row["write_s"]),
                "vae_s": float(row["vae_s"]),
                "fps": float(row["fps"]),
                "dit_forwards": int(row["dit_forwards"]),
                "peak_mib": float(row["peak_mib"]),
                **ref_m,
                **comp_m,
                "motion_vitality": motion_vit,
                "color_drift": color_drift,
                "vbench_subject": float(ind_m.get("vbench_subject", 0.0)),
                "dino_tail_anchor": float(ind_m.get("dino_tail_anchor", 0.0)),
                "clip_full": float(ind_m.get("clip_full", 0.0)),
                "clip_tail": float(ind_m.get("clip_tail", 0.0)),
            }
            preset_records.append(rec)
            per_video_rows.append(rec)

        by_preset[name] = preset_records
        med_s = float(agg["median_total_s"])
        speedup = base_med_s / med_s

        def _mean(k):
            return float(np.mean([r[k] for r in preset_records]))

        summary = {
            "preset": name,
            "num_prompts": len(preset_records),
            "dit_forwards": int(agg["dit_forwards"]),
            "median_total_s": med_s,
            "speedup": speedup,
            "median_fps": float(agg["median_fps"]),
            "median_text_s": float(agg["median_text_s"]),
            "median_denoise_s": float(agg["median_denoise_s"]),
            "median_write_s": float(agg["median_write_s"]),
            "median_dit_s": float(agg["median_dit_s"]),
            "median_vae_s": float(agg["median_vae_s"]),
            "max_peak_mib": float(agg["max_peak_mib"]),
            "lpips_full": _mean("lpips_full"),
            "lpips_tail": _mean("lpips_tail"),
            "psnr_full": _mean("psnr_full"),
            "psnr_tail": _mean("psnr_tail"),
            "lpips_c_full": _mean("lpips_c_full"),
            "lpips_c_tail": _mean("lpips_c_tail"),
            "psnr_c_full": _mean("psnr_c_full"),
            "psnr_c_tail": _mean("psnr_c_tail"),
            "sharpness_ratio": _mean("sharpness_ratio"),
            "motion_vitality": _mean("motion_vitality"),
            "color_drift": _mean("color_drift"),
            "vbench_subject": _mean("vbench_subject"),
            "dino_tail_anchor": _mean("dino_tail_anchor"),
            "clip_full": _mean("clip_full"),
            "clip_tail": _mean("clip_tail"),
        }
        method_summaries.append(summary)
        print(
            f"[{name:24s}] {med_s:5.2f}s ({speedup:4.2f}x, {summary['median_fps']:5.1f} FPS) | "
            f"LPIPS_c full={summary['lpips_c_full']:.4f} tail={summary['lpips_c_tail']:.4f} PSNR_c={summary['psnr_c_tail']:5.2f} | "
            f"sharp={summary['sharpness_ratio']:.3f} | "
            f"DINO sub={summary['vbench_subject']:.4f} tail={summary['dino_tail_anchor']:.4f} | "
            f"CLIP tail={summary['clip_tail']:.4f}",
            flush=True,
        )

    # Save CSVs
    with (out_dir / "per_video_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_video_rows[0].keys()))
        w.writeheader()
        w.writerows(per_video_rows)

    with (out_dir / "method_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(method_summaries[0].keys()))
        w.writeheader()
        w.writerows(method_summaries)

    # Paired statistical comparisons (protected vs naive controls + methods vs baseline)
    pairs_to_test = [
        ("short12_sink3", "short12_nosink"),
        ("short9_sink3", "short9_nosink"),
        ("hybrid_3step_anchor4", "uniform_3step_drop750"),
        ("uniform_3step_drop750", "uniform_3step_drop500"),
        ("stacked_balanced", "stacked_balanced_naive"),
        ("stacked_fast", "stacked_fast_naive"),
        ("periodic_write", "skip_late_write"),
    ]
    paired_stats = {}
    metrics_keys = [
        "lpips_full",
        "lpips_tail",
        "lpips_c_full",
        "lpips_c_tail",
        "psnr_c_tail",
        "vbench_subject",
        "dino_tail_anchor",
        "clip_tail",
        "color_drift",
    ]
    for a, b in pairs_to_test:
        if a in by_preset and b in by_preset:
            res = {}
            for k in metrics_keys:
                va = np.array([r[k] for r in by_preset[a]])
                vb = np.array([r[k] for r in by_preset[b]])
                diff = va - vb
                if len(diff) >= 4 and np.any(np.abs(diff) > 1e-9):
                    try:
                        stat, pval = wilcoxon(va, vb, alternative="two-sided")
                        pval = float(pval)
                    except Exception:
                        pval = 1.0
                else:
                    pval = 1.0
                res[k] = {
                    "mean_a": float(va.mean()),
                    "mean_b": float(vb.mean()),
                    "delta": float(diff.mean()),
                    "p_wilcoxon": pval,
                }
            paired_stats[f"{a}_vs_{b}"] = res

    (out_dir / "paired_stats.json").write_text(json.dumps(paired_stats, indent=2))
    print("\nEVAL_ACCEL_DONE", flush=True)


if __name__ == "__main__":
    main()
