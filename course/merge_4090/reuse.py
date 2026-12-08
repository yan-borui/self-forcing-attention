"""Validate the six matching runs before referencing any older result."""

import csv
import json
import math
import tarfile
from pathlib import Path

import av

HOME = Path(__file__).resolve().parents[1]
OLD = Path("/data/accel-4090-20261207")
SOURCE = Path("/data/vae-sage2-20261207")
REUSE = [
    "baseline",
    "taehv_compile",
    "stacked_balanced",
    "stacked_balanced_sage",
    "stacked_fast",
    "stacked_fast_sage",
]
NEW = ["stacked_balanced_sage2", "stacked_fast_sage2", "stacked_balanced_naive"]


def read_csv(fn):
    with fn.open() as f:
        return list(csv.DictReader(f))


def verify_run(folder, scores, prompts):
    name = folder.name
    aggregate = json.loads((folder / "aggregate.json").read_text())
    cfg = aggregate["config"]
    fast = name.startswith("stacked_fast")
    stacked = name.startswith("stacked")
    naive = name.endswith("naive")
    backend = (
        "sage2"
        if name.endswith("_sage2")
        else "sage"
        if name.endswith("_sage")
        else "sdpa"
    )
    expected = dict(
        name=name,
        use_taehv=name != "baseline",
        compile_taehv=name != "baseline",
        fast_runtime=name != "baseline",
        compile_dit=name != "baseline",
        fp8_mode="none",
        local_attn_size=9 if fast else 12 if stacked else 21,
        sink_size=3 if stacked and not naive else 0,
        attn_backend=backend,
        anchor_chunks=4 if stacked and not naive else 0,
        denoising_steps_anchor=[1000, 500, 250] if naive else [1000, 750, 500, 250],
        denoising_steps_late=[1000, 500, 250] if stacked else [1000, 750, 500, 250],
        write_policy="periodic_late"
        if stacked
        else "full"
        if name == "baseline"
        else "skip_terminal",
        step_window_anchor=None,
        step_window_late=None,
        step_sink_frames=0,
    )
    assert all(cfg[k] == v for k, v in expected.items()), name
    assert (
        aggregate["num_prompts"],
        aggregate["num_output_frames"],
        aggregate["num_rgb_frames"],
    ) == (16, 51, 201)
    stats = read_csv(folder / "summary.csv")
    assert len(stats) == 16 and sum(s["preset"] == name for s in scores) == 16
    for i, r in enumerate(stats):
        fn = folder / f"prompt_{i:02d}.mp4"
        assert Path(r["video_path"]).resolve() == fn.resolve() and (
            int(r["prompt_idx"]),
            int(r["seed"]),
            r["prompt"],
        ) == (i, 2026 + i, prompts[i])
        assert int(r["num_rgb_frames"]) == 201 and r["preset"] == name
        with av.open(str(fn)) as f:
            stream = f.streams.video[0]
            assert (
                stream.width,
                stream.height,
                stream.frames,
                stream.average_rate,
            ) == (832, 480, 201, 16)
        (score,) = [
            s for s in scores if s["preset"] == name and int(s["prompt_idx"]) == i
        ]
        assert all(math.isfinite(float(v)) for k, v in score.items() if k != "preset")
        assert all(
            float(r[k]) == float(score[k])
            for k in ["total_s", "dit_s", "vae_s", "peak_mib"]
        )
    return cfg


def audit():
    src = HOME / "src"
    with tarfile.open(OLD / "inputs/accel.tar") as tar:
        for filename in (
            "accel/eval_utils.py",
            "accel/eval_accel.py",
            "accel/prompts_scale201.txt",
        ):
            assert (src / filename).read_bytes() == tar.extractfile(filename).read()
    for name in (
        "accel/fast_runtime.py",
        "accel/pipeline_accel.py",
        "accel/taehv_wrapper.py",
        "accel/run_batch.py",
        "accel/run_accel_study.py",
        "utils/wan_wrapper.py",
        "wan/modules/attention.py",
    ):
        assert (src / name).read_bytes() == (OLD / "src" / name).read_bytes()
    for file in ("full", "eval_b", "colors_b", "sage_check", "kv_boundary"):
        assert (OLD / "logs" / (file + ".exit")).read_text().strip() == "0"
    log = (OLD / "logs/full.log").read_text()
    assert log.count("[warmup 1]") == 6 and "--warmup_runs 1" in log
    assert log.count("Moving DynamicSwap_WanTextEncoder") == 102
    assert "recompile_limit" not in log and "BATCH_RUN_DONE" in log
    assert (
        "k_attn - k_attn.mean(dim=2, keepdim=True)"
        in (src / "accel/fast_runtime.py").read_text()
    )
    assert "smooth_k=False" in (src / "accel/fast_runtime.py").read_text()
    assert (
        "DynamicSwapInstaller.install_model"
        in (src / "accel/run_accel_study.py").read_text()
    )
    prompts = (src / "accel/prompts_scale201.txt").read_text().splitlines()
    assert (
        len(prompts) == 16
        and prompts == (SOURCE / "inputs/prompts.txt").read_text().splitlines()
    )
    scores = read_csv(OLD / "eval_accel/per_video_metrics.csv")
    colors = read_csv(OLD / "runs/colors.csv")
    assert len(scores) == len(colors) == 96 and all(
        int(r["black_frames"]) == int(r["green_frames"]) == 0 for r in colors
    )
    refs = {
        m: dict(
            source=str(OLD / "runs" / m),
            warmup_runs=1,
            matched=16,
            config=verify_run(OLD / "runs" / m, scores, prompts),
        )
        for m in REUSE
    }
    for m in REUSE:
        dest = HOME / "runs" / m
        if not dest.exists():
            dest.symlink_to(OLD / "runs" / m, target_is_directory=True)
        assert dest.is_symlink() and dest.resolve() == OLD / "runs" / m
    info = dict(
        team_revision="95525ef",
        prior_revision="03ac864",
        archive=str(OLD),
        offload="DynamicSwapInstaller",
        eval_source=str(OLD / "eval_accel"),
        seed="2026+i",
        frames=201,
        resolution=[832, 480],
        fps=16,
        t5="BF16, meta initialization; DynamicSwap per layer",
        taew="3 latent frames/window with layer history; trim only first 3 RGB frames",
        reused=refs,
        new=NEW,
    )
    (HOME / "provenance/reuse.json").write_text(json.dumps(info, indent=2))
    print(
        "Verified 96 videos, scores, timings, input order, seeds and six warm-ups",
        flush=True,
    )


if __name__ == "__main__":
    audit()
