"""Build the course presentation media and report tables from measured runs."""

import csv
import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

import av
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont

ROLES = ("native", "sage", "native_write")


def read(file):
    with file.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def figure(fig, dest):
    for ext in ("pdf", "png"):
        fig.savefig(dest.with_suffix("." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_video(base, idx, roles, records, dest, probe=False):
    inputs = [av.open(str(base / p / "videos" / f"{idx}-0_ema.mp4")) for p in roles]
    times = {
        r["policy"]: float(r["seconds"]) for r in records if int(r["prompt"]) == idx
    }
    font = ImageFont.truetype(findfont("DejaVu Sans"), 24)
    target = dest.with_suffix(".part.mp4")
    with av.open(str(target), "w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=16)
        stream.width = 640 * len(roles)
        stream.height = 440
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "veryfast", "threads": "3"}
        for i, items in enumerate(
            itertools.zip_longest(*(c.decode(video=0) for c in inputs)), 1
        ):
            canvas = Image.new("RGB", (stream.width, stream.height), (20, 24, 31))
            draw = ImageDraw.Draw(canvas)
            for j, (role, frame) in enumerate(zip(roles, items)):
                canvas.paste(
                    frame.to_image().resize((640, 370), Image.Resampling.LANCZOS),
                    (640 * j, 40),
                )
                draw.text(
                    (640 * j + 10, 4),
                    f"{role}   {times[role]:.2f} s   {times['native'] / times[role]:.2f}x",
                    font=font,
                )
            label = f"Frame {i:03}/201"
            if probe and 10 <= i <= 21:
                label += "     Block 2: Sage history write after this block"
            if probe and i >= 94:
                label += "     Block 9 onward: block 2 outside KV window"
            draw.text((10, 410), label, font=font)
            for pkt in stream.encode(av.VideoFrame.from_image(canvas)):
                container.mux(pkt)
        assert i == 201
        for pkt in stream.encode():
            container.mux(pkt)
    for c in inputs:
        c.close()
    with av.open(str(target)) as check:
        s = check.streams.video[0]
        assert (
            s.codec_context.name == "h264"
            and s.frames == 201
            and s.format.name == "yuv420p"
            and s.average_rate == 16
        )
    target.replace(dest)


def latex(headers, rows):
    esc = lambda x: str(x).replace("_", r"\_")
    tail = r" \\"
    return "\n".join(
        [
            "```latex",
            r"\begin{tabular}{" + "l" + "r" * (len(headers) - 1) + "}",
            r"\hline",
            " & ".join(headers) + tail,
            r"\hline",
            *[" & ".join(map(esc, row)) + tail for row in rows],
            r"\hline",
            r"\end{tabular}",
            "```",
        ]
    )


def main(root):
    out = root / "course/report_assets"
    vids = out / "videos"
    figs = out / "figures"
    vids.mkdir(exist_ok=True, parents=True)
    figs.mkdir(exist_ok=True)
    runs = root / "runs"
    pilot = runs / "pilot-20261123-194819"
    long = runs / "length-201-20261124"
    profile = runs / "profile-bottleneck-20261126"
    scale = runs / "scale-201-20261126"
    vs = read(long / "summary/videos.csv")
    chunks = read(long / "summary/chunks.csv")
    old = [r for r in vs if r["seed"] == "2027"]
    idx = int(next(r["prompt"] for r in old if r["scene"] == "table-tennis"))
    make_video(long / "seed-2027", idx, ROLES, old, vids / "table-tennis.mp4")
    probe = [r for r in chunks if r["policy"] == "probe"]
    case = max(
        (r for r in probe if r["chunk"] == "17"), key=lambda r: float(r["relative_l2"])
    )
    make_video(
        long / "seed-2026",
        int(case["prompt"]),
        ("native", "probe"),
        [r for r in vs if r["seed"] == "2026"],
        vids / "single-write.mp4",
        True,
    )
    kv = [r for r in read(pilot / "summary/kv.csv") if r["backend"] == "sage"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for t in ("k", "v"):
        group = [r for r in kv if r["tensor"] == t]
        axes[0].plot(
            [int(r["layer"]) for r in group],
            [100 * float(r["relative_l2"]) for r in group],
            label=t.upper(),
        )
    axes[0].set(xlabel="Transformer layer", ylabel="Current write relative L2 (%)")
    axes[0].legend()
    curve = [
        100 * median(float(r["relative_l2"]) for r in probe if int(r["chunk"]) == i)
        for i in range(1, 18)
    ]
    axes[1].plot(range(1, 18), curve, "o-", ms=3)
    for x in (2, 9):
        axes[1].axvline(x, ls=":", color=".5")
    axes[1].set(
        xlabel="Generated block",
        ylabel="Median latent relative L2 (%)",
        xticks=[1, 2, 5, 7, 9, 13, 17],
    )
    figure(fig, figs / "fig2-write-propagation")
    if len(sys.argv) > 2 and sys.argv[2] == "historical":
        return
    picks = json.loads((scale / "summary/previews/selection.json").read_text())
    best = picks[0]
    newidx = best["prompt"]
    make_video(
        scale / "seed-2026",
        newidx,
        ROLES,
        read(scale / "summary/videos.csv"),
        vids / "new-example.mp4",
    )
    for ext in ("png", "pdf"):
        shutil.copyfile(
            profile / f"summary/stage_breakdown.{ext}", figs / f"fig1-stages.{ext}"
        )
    pol = read(scale / "summary/policies.csv")
    stats = json.loads((scale / "summary/paired_stats.json").read_text())["tests"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    for r in pol:
        axs[0].scatter(float(r["speedup"]), float(r["tail_lpips"]), label=r["policy"])
    fr = sorted(
        (r for r in pol if r["pareto"] == "True"), key=lambda r: float(r["speedup"])
    )
    axs[0].plot(
        [float(r["speedup"]) for r in fr],
        [float(r["tail_lpips"]) for r in fr],
        ":",
        color=".5",
        zorder=0,
    )
    axs[0].set(xlabel="Pipeline speedup", ylabel="Final 24-frame LPIPS")
    axs[0].legend(fontsize=8)
    axs[1].barh(range(len(stats)), [r["win_rate"] for r in stats])
    axs[1].set_yticks(
        range(len(stats)),
        [r["first"] + " vs\n" + r["second"] for r in stats],
        fontsize=8,
    )
    axs[1].set(xlim=(0, 1), xlabel="Paired LPIPS win fraction")
    axs[1].axvline(0.5, ls=":", color="gray")
    figure(fig, figs / "fig3-speed-quality")
    fig, axes = plt.subplots(6, 3, figsize=(10, 10.8), layout="constrained")
    for row, (base, prompt, scene) in enumerate(
        (
            (long / "seed-2027", idx, "Table tennis"),
            (scale / "seed-2026", newidx, "Line " + str(best["source_line"])),
        )
    ):
        for j, role in enumerate(ROLES):
            with av.open(str(base / role / "videos" / f"{prompt}-0_ema.mp4")) as c:
                for n, frame in enumerate(c.decode(video=0), 1):
                    if n in (1, 177, 201):
                        ax = axes[3 * row + j, (1, 177, 201).index(n)]
                        ax.imshow(frame.to_image())
                        ax.set_xticks([])
                        ax.set_yticks([])
                        if n == 1:
                            ax.set_ylabel(scene + "\n" + role, fontsize=8)
                        if row == j == 0:
                            ax.set_title(f"Frame {n}")
                        elif row == 0 and j == 0:
                            ax.set_title(f"Frame {n}")
    figure(fig, figs / "fig4-keyframes")
    stages = read(profile / "summary/stage_breakdown.csv")
    baseline = {
        r["frames"]: float(r["total_s"]) for r in stages if r["policy"] == "native"
    }
    table1 = [
        [
            r["frames"],
            r["policy"],
            f"{float(r['total_s']):.3f}",
            f"{baseline[r['frames']] / float(r['total_s']):.3f}",
            f"{float(r['denoise_attention_s']) + float(r['write_attention_s']):.3f}",
            f"{float(r['vae_s']):.3f}",
        ]
        for r in stages
    ]
    table2 = []
    for layer in (1, 2, 15, 30):
        pair = {
            r["tensor"]: 100 * float(r["relative_l2"])
            for r in kv
            if int(r["layer"]) == layer
        }
        table2.append(["KV", layer, f"{pair['k']:.3f}", f"{pair['v']:.3f}", "--"])
    for block in (2, 3, 7, 9, 13, 17):
        table2.append(["Latent", block, "--", "--", f"{curve[block - 1]:.3f}"])
    table3 = []
    for r in pol:
        ref = "native_last_denoise" if r["policy"] == "native_write" else "sage"
        t = next(
            (v for v in stats if v["first"] == r["policy"] and v["second"] == ref), None
        )
        table3.append(
            [
                r["policy"],
                f"{float(r['speedup']):.3f}",
                f"{float(r['tail_lpips']):.4f}",
                f"{float(r['subject']):.4f}",
                ref if t else "--",
                f"{t['wins']}/{t['n']}" if t else "--",
                f"{t['p']:.4g}" if t else "--",
            ]
        )
    extra = next(
        t for t in stats if t["first"] == "native_write" and t["second"] == "sage"
    )
    table3.append(
        [
            "native_write",
            "--",
            "--",
            "--",
            "sage",
            f"{extra['wins']}/{extra['n']}",
            f"{extra['p']:.4g}",
        ]
    )
    sections = [
        "# 展示与报告数据",
        "",
        f"Self Forcing 四步推理，冻结权重，单卡 RTX 4090。扩样含 {pol[0]['n']} 条配对提示词。视频为 16 fps，计时包含文本和 VAE，排除模型加载及编码写盘。",
        "",
        "## 表 1　计时剖析",
        "",
        "耗时取两条热提示词的均值，单位秒。加速比使用同长度原生总耗时作分子。各策略开启相同的分阶段计时。",
        latex(["Frames", "Policy", "Total", "Speedup", "Self-attn.", "VAE"], table1),
        "来源：`runs/profile-bottleneck-20261126/summary/stage_breakdown.csv`。",
        "",
        "## 表 2　一次写回干预",
        "",
        "KV 列给出同输入下当前块 K、V 的相对 L2（%）。潜变量列给出四条提示词的跨块中位数（%）。第 2 块执行干预，第 9 块原条目滑出缓存。",
        latex(["Measure", "Layer/block", "K", "V", "Latent"], table2),
        "来源：`runs/pilot-20261123-194819/summary/kv.csv`、`runs/length-201-20261124/summary/chunks.csv`。",
        "",
        "## 表 3　扩样速度与质量",
        "",
        "LPIPS 为末 24 帧相对原生的距离。检验为配对双侧 Wilcoxon，表中为原始 p 值，校正值见 JSON。",
        latex(
            ["Policy", "Speedup", "LPIPS", "Subject", "Against", "Wins", "$p$"], table3
        ),
        "来源：`runs/scale-201-20261126/summary/policies.csv`、`runs/scale-201-20261126/summary/paired_stats.json`。",
        "",
        f"演示视频分别使用乒乓球种子 2027、干预后第 17 块相对潜变量 L2 最大的 {case['scene']}、写回保护末段 LPIPS 改善最大的扩样第 {best['source_line']} 行。所有单例速度由对应 summary/videos.csv 的逐例耗时计算。",
    ]
    if (figs / "write-windows.pdf").is_file():
        sections.extend(
            [
                "",
                "逐块 LPIPS 热图和幼儿、滑板的同帧对照可用于解释窗口排序反转。两例按末段潜变量平方误差的最大增幅和降幅选取。[三页图版](figures/write-windows.pdf) · [逐例记录与原视频](../../results/write-analysis/README.md)",
            ]
        )
    sections.extend(
        [
            "",
            "## 建议纳入版本控制的文件",
            "",
            "- 推理实现的变更、单卡启动脚本、评测与制图脚本。",
            "- 两组实验的 README、提示词及行号、配置、实现补丁、环境记录和汇总 CSV、JSON、图表。",
            "- 本目录的演示 MP4、出版用 PNG/PDF 和数据摘要。",
            "",
            "远端 runs 下的原始视频和潜变量保留在实验目录。远端工作树的 runs 路径未配置 LFS 过滤器。本地 ybr 的 results/**/*.pt 使用 Git LFS，已跟踪的 58 个历史潜变量均为 LFS 指针。本次提交建议清单仅列生成素材及其复现依据。",
        ]
    )
    (out / "RESULTS_DIGEST.md").write_text("\n".join(sections) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
