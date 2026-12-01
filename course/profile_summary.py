"""Summarize synchronized pipeline timing and nested CUDA event intervals."""

import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

POLICIES = ("native", "sage", "native_write", "native_last_denoise")
STAGES = (
    "text_transfer",
    "denoise_attention",
    "denoise_other",
    "write_attention",
    "write_other",
    "vae",
    "other",
)


def write(dest, rows):
    with dest.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def measurements(dest):
    log = (dest / "inference.log").read_text(errors="replace")
    cases = {
        int(i): {"total": float(t)}
        for i, t in re.findall(r"prompt=(\d+) pipeline_seconds=([\d.]+)", log)
    }
    for i, name, sec in re.findall(r"prompt=(\d+) stage=(\w+) seconds=([\d.]+)", log):
        cases[int(i)][name] = float(sec)
    for i, role, ms in re.findall(
        r"prompt=(\d+) role=(\w+) attention_calls=\d+ self_attention_ms=([\d.]+)", log
    ):
        cases[int(i)][role] = float(ms) / 1000
    assert set(cases) == {0, 1, 2}, (dest, cases.keys())
    return [cases[i] for i in (1, 2)]


def plot(rows, dest):
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    lower = [0.0] * len(rows)
    for name in STAGES:
        vals = [r[name + "_s"] for r in rows]
        ax.bar(range(len(rows)), vals, bottom=lower, label=name.replace("_", " "))
        lower = [a + b for a, b in zip(lower, vals)]
    ax.set_xticks(
        range(len(rows)),
        [
            str(r["frames"]) + "f\n" + r["policy"].replace("native_", "BF16\n")
            for r in rows
        ],
        fontsize=8,
    )
    ax.set_ylabel("Warm pipeline time (s)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(dest.with_suffix("." + ext), dpi=300)
    plt.close(fig)


def main(study):
    out = study / "summary"
    out.mkdir(exist_ok=True)
    rows = []
    for n in (21, 51):
        for policy in POLICIES:
            cases = measurements(study / f"{n}-{policy}")
            for c in cases:
                c["denoise_attention"] = c["denoise"] + c["last_denoise"]
                c["denoise_other"] = c["denoising"] - c["denoise_attention"]
                c["write_attention"] = c["write"]
                c["write_other"] = c["writeback"] - c["write"]
                c["other"] = c["total"] - sum(
                    c[k] for k in ("text_transfer", "denoising", "writeback", "vae")
                )
            row = dict(
                frames=4 * n - 3,
                policy=policy,
                warm_n=2,
                total_s=mean(c["total"] for c in cases),
            )
            for k in (*STAGES, "centering"):
                row[k + "_s"] = mean(c.get(k, 0.0) for c in cases)
                row[k + "_pct"] = 100 * row[k + "_s"] / row["total_s"]
            row["centering_pct_attention"] = (
                100
                * row["centering_s"]
                / (row["denoise_attention_s"] + row["write_attention_s"])
            )
            rows.append(row)
    write(out / "stage_breakdown.csv", rows)
    plot(rows, out / "stage_breakdown.png")
    check = json.loads((study / "latent_check.json").read_text())
    ablation = []
    for label in ("original", "buffer"):
        dest = study / ("latency-" + label)
        ablation.append(
            dict(
                implementation=label,
                relative_l2_to_original=0
                if label == "original"
                else check["relative_l2"],
                equal=True if label == "original" else check["equal"],
                warm_median_s=median(c["total"] for c in measurements(dest))
                if (dest / "success").exists()
                else None,
            )
        )
    write(out / "k_centering_ablation.csv", ablation)
    lines = [
        "# 分阶段计时",
        "",
        "同卡、同种子、相同前三条提示词，每种配置第一条预热，表中取后两条均值。总时间从提示词编码到 VAE 解码，含低显存搬运，排除模型加载和视频写盘。CUDA 事件覆盖缓存自注意力调用，中心化是其子集。其他项包含初始化及计时边界开销。",
        "",
    ]
    for n, a, b in ((81, rows[0], rows[1]), (201, rows[4], rows[5])):
        lines.append(
            f"{n} 帧原生耗时 {a['total_s']:.3f} 秒，全 Sage 耗时 {b['total_s']:.3f} 秒，加速 {a['total_s'] / b['total_s']:.3f}×。全 Sage 的去噪、写回自注意力合计 {b['denoise_attention_s'] + b['write_attention_s']:.3f} 秒，VAE 占 {b['vae_pct']:.2f}%，K 中心化占整段 {b['centering_pct']:.2f}%、占缓存自注意力 {b['centering_pct_attention']:.2f}%。"
        )
        lines.append("")
    runs = study.parent

    def records(name):
        with (runs / name).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f))

    old_short = records("pilot-20261123-194819/summary/videos.csv")
    old_long = records("length-201-20261124/summary/videos.csv")
    for frames, historical, offset in ((81, old_short, 0), (201, old_long, 4)):
        times = []
        for policy in ("native", "sage"):
            times.append(
                mean(
                    float(r["seconds"])
                    for r in historical
                    if r["policy"] == policy
                    and r.get("seed", "2026") == "2026"
                    and int(r["prompt"]) in (1, 2)
                )
            )
        old = times[0] - times[1]
        new = rows[offset]["total_s"] - rows[offset + 1]["total_s"]
        lines.append(
            f"在两次实验共同的两条热提示词上，{frames} 帧旧记录的原生/全 Sage 为 {times[0]:.3f}/{times[1]:.3f} 秒，即 {times[0] / times[1]:.3f}×。本轮节约 {new:.3f} 秒，和旧记录节约的 {old:.3f} 秒相差 {new - old:+.3f} 秒。"
        )
    lines.extend(
        [
            "",
            "下列分解量化本轮实测的长度效应。历史记录缺少同期完整分段，跨次差额无法唯一归因到具体模块。",
            "",
        ]
    )
    for k in STAGES:
        a, b, c, d = rows[0], rows[1], rows[4], rows[5]
        short = (a[k + "_s"] - b[k + "_s"]) / a["total_s"] * 100
        long = (c[k + "_s"] - d[k + "_s"]) / c["total_s"] * 100
        lines.append(
            f"- {k} 对节约原生总耗时的贡献从 {short:.2f} 到 {long:.2f} 个百分点，变化 {long - short:+.2f} 个百分点。"
        )
    lines.extend(
        [
            "",
            "旧实验热样本给出 1.40× 与 1.18×。上面分解的是本次插入 CUDA 事件后的配对复测，历史运行缺少逐阶段记录，不能把两轮差额全部归因到某个算子。",
            "",
        ]
    )
    if check["equal"]:
        a, b = [r["warm_median_s"] for r in ablation]
        lines.append(
            f"预分配缓冲区与原版首条潜变量逐元素一致。关闭事件计时后，两条热样本中位数分别为原版 {a:.4f} 秒、复用 {b:.4f} 秒，原版/复用为 {a / b:.4f}×。样本量为 2，扩样比较沿用原版，以保持与首轮的可比性。"
        )
    else:
        lines.append(
            f"缓冲区复用的潜变量相对 L2 为 {check['relative_l2']:.8g}。未通过逐元素一致门槛，保留原版。"
        )
    lines += [
        "",
        "轻量 VAE 缺少离线权重，跳过。原 Wan 解码器按时间块维护内部缓存，本轮沿用其解码设置。",
        "",
        "[逐阶段数据](summary/stage_breakdown.csv) · [缓冲区对照](summary/k_centering_ablation.csv)",
    ]
    (study / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
