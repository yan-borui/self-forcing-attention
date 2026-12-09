"""Blind VLM-as-a-Judge evaluator (Qwen3-VL-32B-Instruct) for Acceleration + Quality Preservation."""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from accel.eval_utils import DEFAULT_VLM_PATH, extract_keyframes, paired_wilcoxon, parse_json_scores


def main():
    parser = argparse.ArgumentParser(description="Blind 32B VLM judge for acceleration presets")
    parser.add_argument("--run_root", type=str, required=True)
    parser.add_argument("--presets", type=str, required=True, help="Comma-separated preset names")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, default=DEFAULT_VLM_PATH)
    parser.add_argument("--num_keyframes", type=int, default=4)
    args = parser.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    preset_names = [x.strip() for x in args.presets.split(",") if x.strip()]
    print(f"Loading local Qwen3-VL-32B-Instruct from {args.model_path} for {len(preset_names)} presets...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to("cuda").eval()

    run_root = Path(args.run_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rubric = (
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

    per_video = []
    by_method: Dict[str, List[dict]] = {}

    for method in preset_names:
        mdir = run_root / method
        scsv = mdir / "summary.csv"
        if not scsv.exists():
            print(f"[WARN] Skipping missing {method}", flush=True)
            continue
        with scsv.open(encoding="utf-8", newline="") as f:
            srows = list(csv.DictReader(f))

        m_rows = []
        for r in srows:
            pidx = int(r["prompt_idx"])
            prompt = r["prompt"]
            vpath = mdir / f"prompt_{pidx:02d}.mp4"

            imgs = extract_keyframes(vpath, num_frames=args.num_keyframes)
            content = [{"type": "image", "image": im} for im in imgs]
            content.append({"type": "text", "text": f"{rubric}\n\nPrompt: {prompt}"})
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
                print(f"[WARN] Parse failed for {method} #{pidx}: {exc}", flush=True)
                scores = {
                    "subject_consistency": 0.0,
                    "attribute_adherence": 0.0,
                    "motion_naturalness": 0.0,
                    "visual_quality": 0.0,
                    "overall": 0.0,
                    "reason": f"PARSE_ERR: {out_txt[:100]}",
                }

            rec = {"method": method, "prompt_index": pidx}
            rec.update(scores)
            per_video.append(rec)
            m_rows.append(rec)
        by_method[method] = m_rows
        valid = [x for x in m_rows if x["overall"] > 0]
        ov = float(np.mean([x["overall"] for x in valid])) if valid else 0.0
        vq = float(np.mean([x["visual_quality"] for x in valid])) if valid else 0.0
        sc = float(np.mean([x["subject_consistency"] for x in valid])) if valid else 0.0
        print(f"[VLM DONE] {method:24s} (n={len(valid)}): subj={sc:.3f} qual={vq:.3f} overall={ov:.3f}", flush=True)

    with (out_dir / "vlm_per_video.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_video[0].keys()))
        writer.writeheader()
        writer.writerows(per_video)

    dims = ["subject_consistency", "attribute_adherence", "motion_naturalness", "visual_quality", "overall"]
    summary = []
    for method, rows in by_method.items():
        valid = [r for r in rows if r["overall"] > 0]
        s = {"method": method, "n": len(valid)}
        for d in dims:
            s[d] = round(float(np.mean([r[d] for r in valid])), 4) if valid else 0.0
        summary.append(s)

    with (out_dir / "vlm_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    pairs = [
        ("taehv_compile", "baseline"),
        ("fast_compile", "baseline"),
        ("short12_sink3", "short12_nosink"),
        ("short9_sink3", "short9_nosink"),
        ("hybrid_3step_anchor4", "uniform_3step_drop750"),
        ("stacked_quality", "baseline"),
        ("stacked_balanced", "baseline"),
        ("stacked_balanced", "stacked_balanced_naive"),
        ("stacked_fast", "baseline"),
        ("stacked_fast", "stacked_fast_naive"),
    ]
    paired = {}
    for a, b in pairs:
        if a in by_method and b in by_method:
            paired[f"{a}__vs__{b}"] = {d: paired_wilcoxon(by_method[a], by_method[b], d) for d in dims}
    (out_dir / "vlm_paired_stats.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")

    print("\n=== VLM-as-a-Judge (Qwen3-VL-32B) Summary ===", flush=True)
    for s in summary:
        print(
            f"{s['method']:26s} | subj={s['subject_consistency']:.3f} | attr={s['attribute_adherence']:.3f} | "
            f"motion={s['motion_naturalness']:.3f} | qual={s['visual_quality']:.3f} | overall={s['overall']:.3f}",
            flush=True,
        )
    print("VLM_ACCEL_DONE", flush=True)


if __name__ == "__main__":
    main()
