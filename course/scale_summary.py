import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import av

POLICIES = (
    "native",
    "sage",
    "native_write",
    "native_last_denoise",
    "early_write",
    "periodic_write",
)


def signed_rank_p(differences):
    """Exact two-sided sign permutation, omitting zeros and averaging tied ranks."""
    ordered = sorted((d for d in differences if d), key=abs)
    counts = {0: 1}
    positive = 0
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and abs(ordered[start]) == abs(ordered[end]):
            end += 1
        doubled_rank = start + 1 + end
        for value in ordered[start:end]:
            if value > 0:
                positive += doubled_rank
            next_counts = counts.copy()
            for total, ways in counts.items():
                shifted = total + doubled_rank
                next_counts[shifted] = next_counts.get(shifted, 0) + ways
            counts = next_counts
        start = end
    total_rank = max(counts)
    distance = abs(2 * positive - total_rank)
    extreme = sum(
        n for rank, n in counts.items() if abs(2 * rank - total_rank) >= distance
    )
    return extreme / sum(counts.values())


def read(dest):
    with dest.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def selected_frames(filename, numbers):
    with av.open(str(filename)) as video:
        return {
            i: f.to_image()
            for i, f in enumerate(video.decode(video=0), 1)
            if i in numbers
        }


def strip(
    base,
    idx,
    dest,
    roles=("native", "sage", "native_write"),
    numbers=(1, 81, 153, 177, 189, 201),
):
    w, h = 320, 184
    sheet = Image.new("RGB", (145 + w * len(numbers), 30 + h * len(roles)), "white")
    draw = ImageDraw.Draw(sheet)
    for j, n in enumerate(numbers):
        draw.text((150 + j * w, 8), f"Frame {n}", fill="black")
    for j, role in enumerate(roles):
        draw.text((4, 30 + j * h + 20), role, fill="black")
        frames = selected_frames(base / role / "videos" / f"{idx}-0_ema.mp4", numbers)
        for col, n in enumerate(numbers):
            sheet.paste(frames[n].resize((w, h)), (145 + col * w, 30 + j * h))
    sheet.save(dest)


def savefig(fig, dest):
    for ext in ("png", "pdf"):
        fig.savefig(dest.with_suffix("." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(study):
    out = study / "summary"
    videos = read(out / "videos.csv")
    win = read(out / "windows.csv")
    lines = (study / "provenance/prompt_indices.txt").read_text().splitlines()
    n = len(lines)
    tail = {
        (r["policy"], int(r["prompt"])): float(r["lpips"])
        for r in win
        if r["end"] == "201"
    }
    baseline = median(
        float(r["seconds"])
        for r in videos
        if r["policy"] == "native" and int(r["prompt"]) > 0
    )
    rows = []
    for policy in POLICIES:
        group = [r for r in videos if r["policy"] == policy]
        assert sorted(int(r["prompt"]) for r in group) == list(range(n))
        timing = median(float(r["seconds"]) for r in group if int(r["prompt"]) > 0)
        rows.append(
            dict(
                policy=policy,
                n=n,
                n_warm=n - 1,
                warm_seconds=timing,
                speedup=baseline / timing,
                tail_lpips=median(tail[policy, i] for i in range(n)),
                subject=mean(float(r["subject"]) for r in group),
                imaging=mean(float(r["imaging"]) for r in group),
                peak_mib=max(float(r["peak_mib"]) for r in group),
            )
        )
    front = [
        r
        for r in rows
        if not any(
            q["speedup"] >= r["speedup"]
            and q["tail_lpips"] <= r["tail_lpips"]
            and (q["speedup"] > r["speedup"] or q["tail_lpips"] < r["tail_lpips"])
            for q in rows
        )
    ]
    for r in rows:
        r["pareto"] = r in front
    with (out / "policies.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tests = []
    for a, b in (
        ("native_write", "native_last_denoise"),
        ("native_write", "sage"),
        ("periodic_write", "sage"),
        ("early_write", "sage"),
    ):
        ds = [tail[a, i] - tail[b, i] for i in range(n)]
        p = signed_rank_p(ds)
        tests.append(
            dict(
                first=a,
                second=b,
                n=n,
                median_difference=median(ds),
                wins=sum(d < 0 for d in ds),
                ties=ds.count(0),
                win_rate=sum(d < 0 for d in ds) / n,
                p=p,
            )
        )
    high = 0.0
    for j, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        high = max(high, min(1.0, t["p"] * (len(tests) - j)))
        t["p_holm"] = high
    (out / "paired_stats.json").write_text(
        json.dumps(
            {"metric": "201-frame tail-24 LPIPS; lower wins", "tests": tests}, indent=2
        )
    )
    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    for r in rows:
        ax.scatter(r["speedup"], r["tail_lpips"], label=r["policy"], s=45)
    frontier = sorted(front, key=lambda r: r["speedup"])
    ax.plot(
        [r["speedup"] for r in frontier],
        [r["tail_lpips"] for r in frontier],
        ":",
        color=".5",
        label="Pareto frontier",
        zorder=0,
    )
    ax.legend(fontsize=8)
    ax.set(
        xlabel="Warm pipeline speedup",
        ylabel="Median final 24-frame LPIPS to native (lower is closer)",
    )
    savefig(fig, out / "pareto")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    for ax, (key, label) in zip(
        axes.flat,
        (
            ("lpips", "LPIPS"),
            ("latent_l2", "Relative latent L2"),
            ("psnr_db", "PSNR (dB)"),
            ("subject", "Subject consistency"),
            ("imaging", "Imaging quality"),
        ),
    ):
        for p in POLICIES:
            if key == "psnr_db" and p == "native":
                continue
            ax.plot(
                [81, 153, 201],
                [
                    median(
                        float(r[key])
                        for r in win
                        if r["policy"] == p and int(r["end"]) == e
                    )
                    for e in (81, 153, 201)
                ],
                "o-",
                label=p,
                ms=3,
            )
        ax.set(xticks=[81, 153, 201], xlabel="Window endpoint (frame)", ylabel=label)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    savefig(fig, out / "length_trends")
    order = sorted(
        range(n), key=lambda i: tail["sage", i] - tail["native_write", i], reverse=True
    )
    prev = out / "previews"
    prev.mkdir(exist_ok=True)
    picks = []
    for i in order[:3] + order[-2:]:
        gain = tail["sage", i] - tail["native_write", i]
        picks.append(dict(prompt=i, source_line=int(lines[i]), lpips_reduction=gain))
        strip(study / "seed-2026", i, prev / f"line-{lines[i]}.png")
    (prev / "selection.json").write_text(json.dumps(picks, indent=2))
    lines_out = [
        "# 201 帧扩样对照",
        "",
        f"从 MovieGenVideoBench_extended 预先选择 {n} 条新提示词，覆盖服装颜色、双主体和持续运动。每条均使用种子 2026，六种策略完全配对。质量覆盖全部提示词，速度取每种策略后 {n - 1} 条的中位数。201 帧，832×480，4 步，7 块滑窗。",
        "",
    ]
    for t in tests:
        lines_out.append(
            f"- {t['first']} 相对 {t['second']} 的末段 LPIPS 配对中位差 {t['median_difference']:+.5f}，胜 {t['wins']}/{n}，双侧 Wilcoxon p={t['p']:.4g}，Holm 校正 p={t['p_holm']:.4g}。"
        )
    t = tests[0]
    lines_out += [
        "",
        (
            "扩样支持写回保护比末次去噪保护更接近原生轨迹。"
            if t["p_holm"] < 0.05 and t["median_difference"] < 0
            else "本批数据未确立写回保护显著优于末次去噪保护。"
        ),
        "以热样本速度和相对原生的末段 LPIPS 衡量，样本内前沿为 "
        + "、".join(r["policy"] for r in frontier)
        + "。",
        "",
        "属性评测缺少离线 CLIP、OpenCLIP 或 SigLIP 图文权重，跳过。主体一致性和成像质量分别衡量视觉特征稳定性和画质，均不能直接判断服装颜色与提示词是否吻合。LPIPS 衡量与 BF16 参照的距离。结论限于本批有意筛选的提示词和单一种子。",
        "",
        "[逐策略汇总](summary/policies.csv) · [配对统计](summary/paired_stats.json) · [样例选取记录](summary/previews/selection.json)",
    ]
    (study / "README.md").write_text("\n".join(lines_out) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
