"""Evaluate RTX 4090 videos from the `ybr` branch using the exact `accel/` quality & blind 32B VLM protocol.

Applies the identical independent metrics used in `accel/eval_accel.py` & `accel/eval_vlm_accel.py`:
  - Reference-free objective metrics:
      * DINOv1 ViT-B/16 (`vbench_subject`, `dino_tail_anchor`)
      * OpenCLIP ViT-L/14 (`clip_full`, `clip_tail`)
      * Temporal `motion_vitality` & `color_drift`
  - Reference fidelity vs same-(cohort, seed, prompt) `native` video (when available):
      * LPIPS AlexNet v0.1 (`lpips_full`, `lpips_tail` on last 24 frames)
      * PSNR (`psnr_tail`) and `sharpness_ratio`
  - Blind `Qwen3-VL-32B-Instruct` VLM-as-a-Judge (4 chronological keyframes, 1-5 rubric, zero labels)

Supports two inputs:
  1. `--manifest <manifest.json>`: explicit list of `{cohort, seed, policy, prompt_idx, prompt, video_path}`
     (used for the 4090 `.mp4` videos committed in `origin/ybr`).
  2. `--ybr_run_dir <dir>`: auto-discovers `ybr` batch directories such as `vae-sage2-20261207`,
     `scale-201-20261126`, or `early-repeat-20261205` containing `prompts.txt` and `<policy>/videos/*.mp4`.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import lpips
import numpy as np
import torch
from scipy.stats import wilcoxon

from accel.eval_accel import compute_ref_fidelity
from accel.eval_utils import (
    DEFAULT_VLM_PATH,
    IndependentEvaluator,
    extract_keyframes,
    parse_json_scores,
    read_mp4_rgb,
)


VLM_RUBRIC = (
    "You are a strict video generation quality judge. You are given 4 chronological keyframes "
    "(from start to end) of a generated long video for the prompt below.\n"
    "Grade each dimension strictly from 1 (very bad) to 5 (excellent):\n"
    "1. subject_consistency: Does the main subject keep the same identity/appearance from frame 1 to frame 4?\n"
    "2. attribute_adherence: Do prompt-specified details (e.g. clothing colors, object types, counts, setting) "
    "remain faithful through the final frame (frame 4)? Deduct heavily if colors or subjects drift.\n"
    "3. motion_naturalness: Do the 4 frames show meaningful, natural temporal progression and action? "
    "Give 1-2 if the video looks nearly frozen/static across frames.\n"
    "4. visual_quality: Are the late frames sharp and clean, free from color oversaturation, neon shift, blur, or severe artifacts?\n"
    "5. overall: Holistic score (1-5).\n"
    "Respond ONLY with a single valid JSON object with keys: "
    '{"subject_consistency": int, "attribute_adherence": int, "motion_naturalness": int, '
    '"visual_quality": int, "overall": int, "reason": "one brief sentence"}.'
)


def discover_ybr_run_dir(run_dir: Path, cohort_name: Optional[str] = None) -> List[dict]:
    """Auto-discover `ybr` directory layouts: `<run>/<seed>/<policy>/videos/{i}-0_ema.mp4` or `<run>/<policy>/videos/...`."""
    cohort = cohort_name or run_dir.name
    root_prompts_file = run_dir / "prompts.txt"
    root_prompts = (
        [l.strip() for l in root_prompts_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        if root_prompts_file.exists()
        else []
    )
    entries = []
    for mp4 in sorted(run_dir.rglob("*.mp4")):
        m = re.match(r"^(\d+)-0_(?:ema|regular)\.mp4$", mp4.name)
        if not m:
            continue
        pidx = int(m.group(1))
        rel_parts = mp4.relative_to(run_dir).parts
        # Expected: [seed-XXXX, policy, videos, file.mp4] or [policy, videos, file.mp4]
        if len(rel_parts) >= 4 and rel_parts[-2] == "videos":
            seed_str = rel_parts[0]
            policy = "/".join(rel_parts[1:-2])
            seed_prompts_file = run_dir / seed_str / "prompts.txt"
        elif len(rel_parts) >= 3 and rel_parts[-2] == "videos":
            seed_str = "default"
            policy = "/".join(rel_parts[:-2])
            seed_prompts_file = root_prompts_file
        else:
            continue
        prompts = (
            [l.strip() for l in seed_prompts_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            if seed_prompts_file.exists()
            else root_prompts
        )
        if pidx >= len(prompts):
            continue
        entries.append(
            {
                "cohort": cohort,
                "seed": seed_str,
                "policy": policy,
                "prompt_idx": pidx,
                "prompt": prompts[pidx],
                "video_path": str(mp4),
            }
        )
    return entries


def main():
    parser = argparse.ArgumentParser(description="Evaluate ybr 4090 videos under accel/ DINO/CLIP + 32B VLM rubric")
    parser.add_argument("--manifest", type=str, default="", help="JSON list of video entries")
    parser.add_argument("--ybr_run_dir", type=str, default="", help="Auto-discover ybr run directory")
    parser.add_argument("--cohort_name", type=str, default="", help="Optional cohort label for --ybr_run_dir")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, default=DEFAULT_VLM_PATH)
    parser.add_argument("--skip_vlm", action="store_true")
    parser.add_argument("--num_keyframes", type=int, default=4)
    args = parser.parse_args()

    if args.manifest:
        entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    elif args.ybr_run_dir:
        entries = discover_ybr_run_dir(Path(args.ybr_run_dir), args.cohort_name or None)
    else:
        raise ValueError("Provide either --manifest or --ybr_run_dir")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    print(f"Evaluating {len(entries)} ybr 4090 videos...", flush=True)

    # 1. Objective metrics (DINOv1 + OpenCLIP ViT-L/14 + LPIPS/PSNR vs native + Motion + Color Drift)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    ind_eval = IndependentEvaluator(device=device)

    # Index native reference videos by (cohort, seed, prompt_idx)
    native_cache: Dict[Tuple[str, str, int], torch.Tensor] = {}
    for e in entries:
        if e["policy"] in ("native", "BF16_Wan", "native-native"):
            key = (e["cohort"], str(e["seed"]), int(e["prompt_idx"]))
            native_cache[key] = read_mp4_rgb(Path(e["video_path"]))

    obj_rows: List[dict] = []
    for i, e in enumerate(entries):
        vpath = Path(e["video_path"])
        vid = read_mp4_rgb(vpath)
        key = (e["cohort"], str(e["seed"]), int(e["prompt_idx"]))

        if e["policy"] in ("native", "BF16_Wan", "native-native"):
            ref_m = {
                "lpips_full": 0.0,
                "lpips_tail": 0.0,
                "psnr_full": 60.0,
                "psnr_tail": 60.0,
                "sharpness_ratio": 1.0,
            }
        elif key in native_cache:
            ref_m = compute_ref_fidelity(vid, native_cache[key], lpips_fn, device)
        else:
            ref_m = {
                "lpips_full": float("nan"),
                "lpips_tail": float("nan"),
                "psnr_full": float("nan"),
                "psnr_tail": float("nan"),
                "sharpness_ratio": float("nan"),
            }

        motion_vit = float((vid[1:] - vid[:-1]).abs().mean().item())
        w_col = min(16, vid.shape[0] // 2)
        color_drift = float(
            (vid[:w_col].mean(dim=(0, 2, 3)) - vid[-w_col:].mean(dim=(0, 2, 3))).norm().item()
        )
        ind_m = ind_eval.evaluate_video(vpath, e["prompt"])

        rec = {
            "cohort": e["cohort"],
            "seed": str(e["seed"]),
            "policy": e["policy"],
            "prompt_idx": int(e["prompt_idx"]),
            "num_frames": int(vid.shape[0]),
            "video_path": str(e["video_path"]),
            **ref_m,
            "motion_vitality": motion_vit,
            "color_drift": color_drift,
            "vbench_subject": float(ind_m["vbench_subject"]),
            "dino_tail_anchor": float(ind_m["dino_tail_anchor"]),
            "clip_full": float(ind_m["clip_full"]),
            "clip_tail": float(ind_m["clip_tail"]),
        }
        obj_rows.append(rec)
        if (i + 1) % 10 == 0 or (i + 1) == len(entries):
            print(f"  [OBJ {i+1:02d}/{len(entries)}] {e['cohort']}/{e['seed']}/{e['policy']}/p{e['prompt_idx']}", flush=True)

    # Free DINO/CLIP/LPIPS before loading 32B VLM
    del lpips_fn, ind_eval, native_cache
    torch.cuda.empty_cache()

    # 2. Blind Qwen3-VL-32B-Instruct evaluation (identical rubric & keyframe sampling as accel/eval_vlm_accel.py)
    vlm_dims = ["subject_consistency", "attribute_adherence", "motion_naturalness", "visual_quality", "overall"]
    if not args.skip_vlm:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        print(f"Loading local Qwen3-VL-32B-Instruct from {args.model_path}...", flush=True)
        processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).to("cuda").eval()

        for i, (e, rec) in enumerate(zip(entries, obj_rows)):
            imgs = extract_keyframes(Path(e["video_path"]), num_frames=args.num_keyframes)
            content = [{"type": "image", "image": im} for im in imgs]
            content.append({"type": "text", "text": f"{VLM_RUBRIC}\n\nPrompt: {e['prompt']}"})
            messages = [{"role": "user", "content": content}]
            text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text_in], images=imgs, padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=180, do_sample=False)
            trimmed = gen_ids[:, inputs.input_ids.shape[1] :]
            out_txt = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
            try:
                scores = parse_json_scores(out_txt)
            except Exception as exc:
                print(f"[WARN] VLM parse error on #{i}: {exc}", flush=True)
                scores = {d: 0.0 for d in vlm_dims}
                scores["reason"] = f"PARSE_ERR: {out_txt[:100]}"
            for d in vlm_dims:
                rec[f"vlm_{d}"] = scores[d]
            rec["vlm_reason"] = scores["reason"]
            if (i + 1) % 10 == 0 or (i + 1) == len(entries):
                print(
                    f"  [VLM {i+1:02d}/{len(entries)}] {rec['cohort']}/{rec['policy']} "
                    f"qual={rec['vlm_visual_quality']} overall={rec['vlm_overall']}",
                    flush=True,
                )

    # Save per-video CSV
    with (out_dir / "ybr_4090_per_video.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(obj_rows[0].keys()))
        w.writeheader()
        w.writerows(obj_rows)

    # Aggregate summary by (cohort, policy)
    groups: Dict[Tuple[str, str], List[dict]] = {}
    for r in obj_rows:
        groups.setdefault((r["cohort"], r["policy"]), []).append(r)

    summary_rows = []
    num_cols = [
        "lpips_full",
        "lpips_tail",
        "psnr_tail",
        "sharpness_ratio",
        "motion_vitality",
        "color_drift",
        "vbench_subject",
        "dino_tail_anchor",
        "clip_full",
        "clip_tail",
    ] + ([f"vlm_{d}" for d in vlm_dims] if not args.skip_vlm else [])

    for (cohort, policy), recs in sorted(groups.items()):
        s = {"cohort": cohort, "policy": policy, "n": len(recs), "num_frames": recs[0]["num_frames"]}
        for c in num_cols:
            vals = [float(x[c]) for x in recs if not math.isnan(float(x[c]))]
            if c.startswith("vlm_"):
                vals = [v for v in vals if v > 0]
            s[c] = round(float(np.mean(vals)), 4) if vals else float("nan")
        summary_rows.append(s)

    with (out_dir / "ybr_4090_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Paired Wilcoxon tests vs `native` within each cohort
    paired_out = {}
    cohorts = sorted({r["cohort"] for r in obj_rows})
    for cohort in cohorts:
        c_rows = [r for r in obj_rows if r["cohort"] == cohort]
        by_pol: Dict[str, Dict[Tuple[str, int], dict]] = {}
        for r in c_rows:
            by_pol.setdefault(r["policy"], {})[(r["seed"], r["prompt_idx"])] = r
        if "native" not in by_pol:
            continue
        native_map = by_pol["native"]
        for pol, pmap in sorted(by_pol.items()):
            if pol == "native":
                continue
            common = sorted(set(native_map.keys()) & set(pmap.keys()))
            if len(common) < 4:
                continue
            p_res = {}
            test_cols = ["vbench_subject", "dino_tail_anchor", "clip_tail", "color_drift"] + (
                ["vlm_subject_consistency", "vlm_attribute_adherence", "vlm_visual_quality", "vlm_overall"]
                if not args.skip_vlm
                else []
            )
            for c in test_cols:
                va = np.array([float(pmap[k][c]) for k in common])
                vb = np.array([float(native_map[k][c]) for k in common])
                diff = va - vb
                nz = diff[np.abs(diff) > 1e-12]
                pval = float(wilcoxon(nz, alternative="two-sided")[1]) if len(nz) > 0 else 1.0
                p_res[c] = {
                    "n": len(common),
                    "mean_policy": round(float(va.mean()), 4),
                    "mean_native": round(float(vb.mean()), 4),
                    "delta": round(float(diff.mean()), 4),
                    "wilcoxon_p": round(pval, 5),
                }
            paired_out[f"{cohort}__{pol}_vs_native"] = p_res

    (out_dir / "ybr_4090_paired_stats.json").write_text(json.dumps(paired_out, indent=2), encoding="utf-8")

    print("\n=== YBR 4090 VIDEO EVALUATION SUMMARY ===", flush=True)
    for s in summary_rows:
        vlm_str = (
            f" | VLM subj={s['vlm_subject_consistency']:.3f} attr={s['vlm_attribute_adherence']:.3f} "
            f"mot={s['vlm_motion_naturalness']:.3f} qual={s['vlm_visual_quality']:.3f} overall={s['vlm_overall']:.3f}"
            if not args.skip_vlm
            else ""
        )
        print(
            f"{s['cohort']:18s} | {s['policy']:20s} (n={s['n']:2d}, {s['num_frames']:3d}f) | "
            f"LPIPS_t={s['lpips_tail']:.4f} DINO_sub={s['vbench_subject']:.4f} DINO_t={s['dino_tail_anchor']:.4f} "
            f"CLIP_t={s['clip_tail']:.4f}{vlm_str}",
            flush=True,
        )
    print("YBR_4090_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
