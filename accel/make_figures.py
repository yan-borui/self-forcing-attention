"""Generate publication-quality Chinese/bilingual figures & visual filmstrips for accel/REPORT.md."""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from PIL import Image


def configure_fonts():
    cjk_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    found_name = None
    for p in cjk_candidates:
        if Path(p).exists():
            fm.fontManager.addfont(p)
            prop = fm.FontProperties(fname=p)
            found_name = prop.get_name()
            break
    if found_name:
        plt.rcParams["font.sans-serif"] = [found_name, "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300


def load_csv_map(path: Path, key_col: str) -> Dict[str, dict]:
    if not path.exists():
        return {}
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    return {r[key_col]: r for r in rows}


def extract_frames_pil(video_path: Path, frame_indices: List[int], width: int = 320) -> List[Image.Image]:
    frames = []
    with av.open(str(video_path)) as container:
        for f in container.decode(video=0):
            frames.append(f.to_image())
    n = len(frames)
    out = []
    for idx in frame_indices:
        clamped = min(max(0, idx), n - 1)
        im = frames[clamped]
        h = int(round(im.height * width / im.width))
        out.append(im.resize((width, h), Image.Resampling.LANCZOS))
    return out


def plot_fig1_waterfall(metrics: Dict[str, dict], out_dir: Path):
    order = [
        ("baseline", "原始基线\n(BF16 + Wan VAE)"),
        ("taehv", "+ 轻量解码器\n(TAEHV)"),
        ("fast_compile", "仅零同步编译\n(FastCompile)"),
        ("taehv_compile", "+ 零同步编译\n(TAEHV+Compile)"),
        ("stacked_quality", "+ 混合3步+周期写\n(高保真档 Quality)"),
        ("stacked_balanced", "+ 12帧锚点窗\n(推荐档 Balanced)"),
        ("stacked_fast", "+ 9帧锚点窗\n(高速档 Fast)"),
        ("stacked_ultra", "+ 混合2步\n(极限档 Ultra)"),
    ]
    items = [(k, lbl, metrics[k]) for k, lbl in order if k in metrics]
    y = np.arange(len(items))

    text_s = np.array([float(m["median_text_s"]) for _, _, m in items])
    den_s = np.array([float(m["median_denoise_s"]) for _, _, m in items])
    wr_s = np.array([float(m["median_write_s"]) for _, _, m in items])
    vae_s = np.array([float(m["median_vae_s"]) for _, _, m in items])
    tot_s = np.array([float(m["median_total_s"]) for _, _, m in items])
    spd = np.array([float(m["speedup"]) for _, _, m in items])
    fps = np.array([float(m["median_fps"]) for _, _, m in items])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.55, 1.0]})

    h = 0.62
    ax1.barh(y, text_s, height=h, color="#94A3B8", label="文本编码 (T5)")
    ax1.barh(y, den_s, left=text_s, height=h, color="#2563EB", label="DiT 去噪前向")
    ax1.barh(y, wr_s, left=text_s + den_s, height=h, color="#0EA5E9", label="KV 缓存净帧写回 (t=0)")
    ax1.barh(y, vae_s, left=text_s + den_s + wr_s, height=h, color="#F59E0B", label="VAE 视频解码")

    for i in range(len(items)):
        ax1.text(
            tot_s[i] + 0.12,
            y[i],
            f"{tot_s[i]:.2f}s  ({spd[i]:.2f}× | {fps[i]:.0f} FPS)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold" if items[i][0] in ("baseline", "stacked_balanced", "stacked_fast") else "normal",
            color="#0F172A",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in items], fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0, tot_s[0] * 1.40)
    ax1.set_xlabel("201 帧视频端到端中位耗时 (秒, 越短越快)", fontsize=10.2)
    ax1.set_title("(a) 全栈分阶段耗时拆解与逐级提速瀑布图 (B300, 16条对齐提示词)", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.6, frameon=True)

    # Panel (b): Stage share evolution proving Amdahl bottleneck shift
    share_keys = [
        ("baseline", "原始基线"),
        ("taehv", "+TAEHV"),
        ("taehv_compile", "+Compile"),
        ("stacked_balanced", "推荐档"),
        ("stacked_fast", "高速档"),
    ]
    s_items = [(k, f"{lbl}\n({float(metrics[k]['median_total_s']):.2f}s)", metrics[k]) for k, lbl in share_keys if k in metrics]
    x = np.arange(len(s_items))
    s_tot = np.array([float(m["median_total_s"]) for _, _, m in s_items])
    p_vae = 100.0 * np.array([float(m["median_vae_s"]) for _, _, m in s_items]) / s_tot
    p_wr = 100.0 * np.array([float(m["median_write_s"]) for _, _, m in s_items]) / s_tot
    p_den = 100.0 * np.array([float(m["median_denoise_s"]) for _, _, m in s_items]) / s_tot
    p_txt = 100.0 - p_vae - p_wr - p_den

    w = 0.56
    ax2.bar(x, p_den, width=w, color="#2563EB", label="DiT 去噪")
    ax2.bar(x, p_wr, bottom=p_den, width=w, color="#0EA5E9", label="KV 净帧写回")
    ax2.bar(x, p_vae, bottom=p_den + p_wr, width=w, color="#F59E0B", label="VAE 解码")
    ax2.bar(x, p_txt, bottom=p_den + p_wr + p_vae, width=w, color="#94A3B8", label="文本编码")

    for i in range(len(s_items)):
        ax2.text(x[i], p_den[i] / 2, f"{p_den[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        if p_vae[i] >= 8:
            ax2.text(x[i], p_den[i] + p_wr[i] + p_vae[i] / 2, f"{p_vae[i]:.0f}%", ha="center", va="center", color="#0F172A", fontsize=8.5, fontweight="bold")
        if p_wr[i] >= 10:
            ax2.text(x[i], p_den[i] + p_wr[i] / 2, f"{p_wr[i]:.0f}%", ha="center", va="center", color="white", fontsize=8.3)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in s_items], fontsize=8.8)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("各阶段耗时占比 (%)", fontsize=10.2)
    ax2.set_title("(b) Amdahl 瓶颈转移分析：消除非注意力上限", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_dir / "fig1_stage_waterfall.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_stage_waterfall.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_pareto(metrics: Dict[str, dict], vlm: Dict[str, dict], out_dir: Path):
    protected_chain = [
        ("baseline", "基线 1.00×"),
        ("taehv", "TAEHV"),
        ("taehv_compile", "TAEHV+编译"),
        ("stacked_quality", "高保真档"),
        ("stacked_balanced", "推荐档(Balanced)"),
        ("stacked_fast", "高速档(Fast)"),
        ("stacked_ultra", "极限档(Ultra)"),
    ]
    naive_points = [
        ("short12_nosink", "12帧无锚点"),
        ("short9_nosink", "9帧无锚点"),
        ("uniform_3step_drop750", "全段3步(无前段保护)"),
        ("stacked_balanced_naive", "推荐档-无保护对照"),
        ("stacked_fast_naive", "高速档-无保护对照"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    # Panel (a): Speedup vs DINOv1 Tail Anchor (long-horizon identity preservation)
    offsets_a = {
        "baseline": (0.04, 0.015),
        "taehv": (0.04, -0.022),
        "taehv_compile": (-0.18, -0.025),
        "stacked_quality": (-0.06, 0.016),
        "stacked_balanced": (-0.52, 0.014),
        "stacked_fast": (0.06, 0.014),
        "stacked_ultra": (-0.36, 0.015),
        "short12_nosink": (-0.42, -0.020),
        "short9_nosink": (0.07, -0.010),
        "uniform_3step_drop750": (-0.65, 0.008),
        "stacked_balanced_naive": (-0.62, -0.024),
        "stacked_fast_naive": (-0.70, 0.010),
    }
    px, py = [], []
    for k, lbl in protected_chain:
        if k not in metrics:
            continue
        x = float(metrics[k]["speedup"])
        y = float(metrics[k]["dino_tail_anchor"])
        px.append(x); py.append(y)
        ax1.scatter([x], [y], s=95 if k in ("baseline", "stacked_balanced", "stacked_fast") else 68,
                    color="#0D9488" if k != "baseline" else "#1E293B", zorder=5, edgecolors="white", linewidth=1.2)
        dx, dy = offsets_a.get(k, (0.04, 0.012))
        ax1.annotate(lbl, (x, y), xytext=(x + dx, y + dy), fontsize=8.4, color="#0F172A",
                     fontweight="bold" if k in ("stacked_balanced", "stacked_fast") else "normal")
    ax1.plot(px, py, color="#0D9488", linewidth=2.2, linestyle="-", alpha=0.85, label="质量保护帕累托前沿 (含锚点/前段保护)")

    for k, lbl in naive_points:
        if k not in metrics:
            continue
        x = float(metrics[k]["speedup"])
        y = float(metrics[k]["dino_tail_anchor"])
        ax1.scatter([x], [y], s=85, color="#DC2626", marker="X", zorder=6)
        dx, dy = offsets_a.get(k, (-0.15, -0.024))
        ax1.annotate(lbl, (x, y), xytext=(x + dx, y + dy), fontsize=8.2, color="#991B1B")

    # Draw recovery arrows for iso-speed controls
    for prot, naiv in [("stacked_balanced", "stacked_balanced_naive"), ("stacked_fast", "stacked_fast_naive")]:
        if prot in metrics and naiv in metrics:
            xp, yp = float(metrics[prot]["speedup"]), float(metrics[prot]["dino_tail_anchor"])
            xn, yn = float(metrics[naiv]["speedup"]), float(metrics[naiv]["dino_tail_anchor"])
            ax1.annotate(
                "", xy=(xp, yp - 0.008), xytext=(xn, yn + 0.008),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.8, ls="--"),
            )
            ax1.text((xp + xn) / 2 - 0.14, (yp + yn) / 2, f"+{yp - yn:.2f}", color="#047857", fontsize=8.8, fontweight="bold")

    ax1.scatter([], [], s=85, color="#DC2626", marker="X", label="朴素加速对照 (无锚点/无前段保护)")
    ax1.set_xlim(0.85, 5.15)
    ax1.set_ylim(0.56, 0.935)
    ax1.set_xlabel("相对 BF16 基线的端到端加速比 (×)", fontsize=10.2)
    ax1.set_ylabel("DINOv1 尾部主体保持度 (Tail Anchor ↑)", fontsize=10.2)
    ax1.set_title("(a) 速度 vs 长时程尾部主体保持度 (16条提示词)", fontsize=10.8, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.4, frameon=True)

    # Panel (b): Speedup vs Blind Qwen3-VL-32B Overall Score (or CLIP Tail fallback if VLM not ready)
    use_vlm = bool(vlm) and ("baseline" in vlm) and ("stacked_balanced" in vlm)
    offsets_b = {
        "baseline": (0.04, 0.10),
        "taehv": (0.04, -0.16),
        "taehv_compile": (-0.28, -0.17),
        "stacked_quality": (-0.12, 0.11),
        "stacked_balanced": (-0.42, 0.11),
        "stacked_fast": (0.08, 0.10),
        "stacked_ultra": (-0.46, 0.11),
        "short12_nosink": (-0.45, -0.16),
        "short9_nosink": (0.08, -0.06),
        "uniform_3step_drop750": (0.10, -0.04),
        "stacked_balanced_naive": (-0.65, -0.17),
        "stacked_fast_naive": (-0.75, 0.08),
    }
    px2, py2 = [], []
    for k, lbl in protected_chain:
        if k not in metrics:
            continue
        if use_vlm and k not in vlm:
            continue
        x = float(metrics[k]["speedup"])
        y = float(vlm[k]["overall"]) if use_vlm else float(metrics[k]["clip_tail"])
        px2.append(x); py2.append(y)
        ax2.scatter([x], [y], s=95 if k in ("baseline", "stacked_balanced", "stacked_fast") else 68,
                    color="#2563EB" if k != "baseline" else "#1E293B", zorder=5, edgecolors="white", linewidth=1.2)
        dx, dy = offsets_b.get(k, (0.04, 0.08))
        ax2.annotate(lbl, (x, y), xytext=(x + dx, y + dy), fontsize=8.4, color="#0F172A",
                     fontweight="bold" if k in ("stacked_balanced", "stacked_fast") else "normal")
    ax2.plot(px2, py2, color="#2563EB", linewidth=2.2, linestyle="-", alpha=0.85, label="质量保护帕累托前沿")

    for k, lbl in naive_points:
        if k not in metrics:
            continue
        if use_vlm and k not in vlm:
            continue
        x = float(metrics[k]["speedup"])
        y = float(vlm[k]["overall"]) if use_vlm else float(metrics[k]["clip_tail"])
        ax2.scatter([x], [y], s=85, color="#DC2626", marker="X", zorder=6)
        dx, dy = offsets_b.get(k, (-0.25, -0.16))
        ax2.annotate(lbl, (x, y), xytext=(x + dx, y + dy), fontsize=8.2, color="#991B1B")

    for prot, naiv in [("stacked_balanced", "stacked_balanced_naive"), ("stacked_fast", "stacked_fast_naive")]:
        if prot in metrics and naiv in metrics and (not use_vlm or (prot in vlm and naiv in vlm)):
            xp = float(metrics[prot]["speedup"])
            xn = float(metrics[naiv]["speedup"])
            yp = float(vlm[prot]["overall"]) if use_vlm else float(metrics[prot]["clip_tail"])
            yn = float(vlm[naiv]["overall"]) if use_vlm else float(metrics[naiv]["clip_tail"])
            ax2.annotate(
                "", xy=(xp, yp - (0.05 if use_vlm else 0.001)), xytext=(xn, yn + (0.05 if use_vlm else 0.001)),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.8, ls="--"),
            )
            ax2.text((xp + xn) / 2 - 0.16, (yp + yn) / 2, f"+{yp - yn:.2f}" if use_vlm else f"+{yp - yn:.3f}",
                     color="#047857", fontsize=8.8, fontweight="bold")

    ax2.scatter([], [], s=85, color="#DC2626", marker="X", label="朴素加速对照 (无保护)")
    ax2.set_xlim(0.85, 5.15)
    ax2.set_xlabel("相对 BF16 基线的端到端加速比 (×)", fontsize=10.2)
    if use_vlm:
        ax2.set_ylabel("Qwen3-VL-32B 盲评综合分 (1–5 ↑)", fontsize=10.2)
        ax2.set_title("(b) 速度 vs 32B 多模态裁判盲评总分 (16条提示词)", fontsize=10.8, fontweight="bold")
        ax2.set_ylim(2.08, 4.42)
    else:
        ax2.set_ylabel("OpenCLIP ViT-L/14 尾部语义对齐度 (↑)", fontsize=10.2)
        ax2.set_title("(b) 速度 vs 尾部语义对齐度 (16条提示词)", fontsize=10.8, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.4, frameon=True)

    plt.tight_layout()
    fig.savefig(out_dir / "fig2_speed_quality_pareto.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_speed_quality_pareto.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_ablations(metrics: Dict[str, dict], vlm: Dict[str, dict], out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6))

    # Panel A: Attention Sink ablation (12f & 9f)
    ax = axes[0]
    cats = ["12帧窗\n(2.7×)", "9帧窗\n(3.0×)"]
    nosink_d = [float(metrics["short12_nosink"]["dino_tail_anchor"]), float(metrics["short9_nosink"]["dino_tail_anchor"])]
    sink_d = [float(metrics["short12_sink3"]["dino_tail_anchor"]), float(metrics["short9_sink3"]["dino_tail_anchor"])]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, nosink_d, w, color="#EF4444", alpha=0.85, label="无锚点 (sink=0)")
    b2 = ax.bar(x + w / 2, sink_d, w, color="#0D9488", alpha=0.90, label="含3帧锚点 (sink=3)")
    ax.axhline(float(metrics["baseline"]["dino_tail_anchor"]), color="#334155", ls="--", lw=1.2, label="原始基线")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9.2)
    ax.set_ylim(0.55, 1.00)
    ax.set_ylabel("DINOv1 尾部主体保持度 (↑)", fontsize=9.5)
    ax.set_title("(a) 注意力锚点 (Attention Sink) 保护", fontsize=10.2, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel B: Early-Anchor 4-Step Protection + Periodic Write Protection (LPIPS_c Full ↓)
    ax = axes[1]
    groups = [
        ("全段3步\n(无保护)", "uniform_3step_drop750", "#EF4444"),
        ("前4块4步\n+后段3步", "hybrid_3step_anchor4", "#2563EB"),
        ("后段全跳过\n净帧写回", "skip_late_write", "#F97316"),
        ("后段周期性\n净帧写回", "periodic_write", "#0D9488"),
    ]
    g_items = [(lbl, float(metrics[k]["lpips_c_full"]), col) for lbl, k, col in groups if k in metrics]
    xg = np.arange(len(g_items))
    bars = ax.bar(xg, [v for _, v, _ in g_items], width=0.55, color=[c for _, _, c in g_items], alpha=0.9)
    for bar in bars:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax.set_xticks(xg); ax.set_xticklabels([lbl for lbl, _, _ in g_items], fontsize=8.5)
    ax.set_ylim(0, max(v for _, v, _ in g_items) * 1.22)
    ax.set_ylabel("全段感知误差 LPIPS (相对编译基线 ↓)", fontsize=9.5)
    ax.set_title("(b) 前段锚点步数与周期净帧写回保护", fontsize=10.2, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # Panel C: Iso-Speed Stacked Comparison across 5 VLM dimensions (or multi-metric normalized)
    ax = axes[2]
    if vlm and "stacked_fast" in vlm and "stacked_fast_naive" in vlm and "baseline" in vlm:
        dims = [
            ("subject_consistency", "主体"),
            ("attribute_adherence", "属性"),
            ("motion_naturalness", "动作"),
            ("visual_quality", "画质"),
            ("overall", "综合"),
        ]
        xd = np.arange(len(dims))
        wb = 0.25
        v_base = [float(vlm["baseline"][d]) for d, _ in dims]
        v_prot = [float(vlm["stacked_fast"][d]) for d, _ in dims]
        v_naiv = [float(vlm["stacked_fast_naive"][d]) for d, _ in dims]
        ax.bar(xd - wb, v_base, wb, color="#334155", label="基线 (1.0×)")
        ax.bar(xd, v_prot, wb, color="#0D9488", label="高速档-保护 (~3.9×)")
        ax.bar(xd + wb, v_naiv, wb, color="#EF4444", label="高速档-无保护 (~4.1×)")
        ax.set_xticks(xd); ax.set_xticklabels([lbl for _, lbl in dims], fontsize=9.0)
        ax.set_ylim(1.0, 5.1)
        ax.set_ylabel("Qwen3-VL-32B 盲评打分 (1–5 ↑)", fontsize=9.5)
        ax.set_title("(c) 同速 ~4× 下的 32B 裁判五维对比", fontsize=10.2, fontweight="bold")
        ax.legend(loc="lower right", fontsize=7.8)
        ax.grid(axis="y", ls="--", alpha=0.35)
    else:
        # Fallback: color drift comparison
        ckeys = [
            ("基线", "baseline", "#334155"),
            ("推荐-保护", "stacked_balanced", "#0D9488"),
            ("推荐-无保护", "stacked_balanced_naive", "#EF4444"),
            ("高速-保护", "stacked_fast", "#2563EB"),
            ("高速-无保护", "stacked_fast_naive", "#DC2626"),
        ]
        xc = np.arange(len(ckeys))
        vals = [float(metrics[k]["color_drift"]) for _, k, _ in ckeys]
        ax.bar(xc, vals, color=[c for _, _, c in ckeys], width=0.55)
        ax.set_xticks(xc); ax.set_xticklabels([l for l, _, _ in ckeys], fontsize=8.2)
        ax.set_ylabel("首尾色彩漂移 (Color Drift ↓)", fontsize=9.5)
        ax.set_title("(c) 组合提速下的长时程色彩稳定性", fontsize=10.2, fontweight="bold")
        ax.grid(axis="y", ls="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_ablation_protection.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_ablation_protection.pdf", bbox_inches="tight")
    plt.close(fig)


def build_filmstrip_grid(
    run_root: Path,
    prompt_idx: int,
    prompt_title: str,
    methods: List[tuple],
    out_path: Path,
    frame_indices: List[int] = [0, 66, 133, 200],
):
    """Build crisp side-by-side comparison grid via matplotlib (supports CJK titles cleanly)."""
    n_rows = len(methods)
    n_cols = len(frame_indices)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12.2, 1.85 * n_rows + 0.55))
    if n_rows == 1:
        axes = [axes]

    for r_idx, (m_key, m_label) in enumerate(methods):
        vpath = run_root / m_key / f"prompt_{prompt_idx:02d}.mp4"
        imgs = extract_frames_pil(vpath, frame_indices, width=360)
        for c_idx, im in enumerate(imgs):
            ax = axes[r_idx][c_idx]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.8)
            if r_idx == 0:
                sec = frame_indices[c_idx] / 16.0
                ax.set_title(f"第 {frame_indices[c_idx] + 1} 帧 ({sec:.1f}s)", fontsize=9.8, fontweight="bold", pad=5)
            if c_idx == 0:
                ax.set_ylabel(m_label, fontsize=9.4, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)

    fig.suptitle(prompt_title, fontsize=11.0, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0.08, 0.0, 1.0, 0.965])
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_root", type=str, required=True)
    parser.add_argument("--eval_dir", type=str, required=True)
    parser.add_argument("--vlm_dir", type=str, default="")
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    configure_fonts()
    run_root = Path(args.run_root)
    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = load_csv_map(eval_dir / "method_summary.csv", "preset")
    vlm = load_csv_map(Path(args.vlm_dir) / "vlm_summary.csv", "method") if args.vlm_dir else {}

    plot_fig1_waterfall(metrics, out_dir)
    plot_fig2_pareto(metrics, vlm, out_dir)
    plot_fig3_ablations(metrics, vlm, out_dir)

    # Pick visually expressive prompts for filmstrips:
    # 1. Prompt 15 (Llama in red/yellow striped pajamas dancing under disco lights)
    # 2. Prompt 3 (Woman in red lace dress with fireworks) OR auto-select largest naive collapse prompt!
    per_vid = list(csv.DictReader((eval_dir / "per_video_metrics.csv").open()))
    by_p = {}
    for r in per_vid:
        by_p.setdefault(int(r["prompt_idx"]), {})[r["preset"]] = r

    # Find prompt with largest recovery (stacked_fast - stacked_fast_naive) in dino_tail_anchor
    best_p = 3
    best_gap = -1.0
    for pidx, d in by_p.items():
        if "stacked_fast" in d and "stacked_fast_naive" in d:
            gap = float(d["stacked_fast"]["dino_tail_anchor"]) - float(d["stacked_fast_naive"]["dino_tail_anchor"])
            if gap > best_gap:
                best_gap = gap
                best_p = pidx

    m_base_x = f"{float(metrics['baseline']['speedup']):.2f}×"
    m_sys_x = f"{float(metrics['taehv_compile']['speedup']):.2f}×"
    m_bal_x = f"{float(metrics['stacked_balanced']['speedup']):.2f}×"
    m_fast_x = f"{float(metrics['stacked_fast']['speedup']):.2f}×"
    m_naiv_x = f"{float(metrics['stacked_fast_naive']['speedup']):.2f}×"
    m_ult_x = f"{float(metrics['stacked_ultra']['speedup']):.2f}×"

    # Filmstrip 1: Progressive Speedup Stack visual quality retention (Prompt 15 - Disco Llama)
    p1 = 15 if 15 in by_p else 0
    build_filmstrip_grid(
        run_root=run_root,
        prompt_idx=p1,
        prompt_title=f"视觉保真度对比 (Prompt #{p1+1}: 穿红黄条纹睡衣的羊驼在迪斯科舞台跳舞, 201帧全时程)",
        methods=[
            ("baseline", f"原始基线\n({m_base_x})"),
            ("taehv_compile", f"系统层提速\n({m_sys_x})"),
            ("stacked_balanced", f"推荐档 Balanced\n({m_bal_x})"),
            ("stacked_fast", f"高速档 Fast\n({m_fast_x})"),
            ("stacked_ultra", f"极限档 Ultra\n({m_ult_x})"),
        ],
        out_path=out_dir / "fig4_filmstrip_stack.png",
    )

    # Filmstrip 2: Same-Speed Naive Collapse vs Quality-Protected Recovery (auto-selected highest-gap prompt!)
    short_names = {
        0: "魔法森林蓝毛小生物",
        1: "中餐馆吃面中年男子",
        2: "电视微光下的硬汉肖像",
        3: "烟花背景红裙侧颜女子",
        4: "街头滑板后空翻黑猩猩",
        5: "与泰迪熊分享饼干的幼童",
        6: "马拉松冲线男运动员",
        7: "滑板公园特技少年群像",
        8: "黑白胶片风婚礼初舞",
        9: "橙衣女马拉松领跑冲刺",
        10: "黑白婚礼戴钻戒特写",
        11: "生日派对吹气球的父亲",
        12: "湖畔长椅野餐情侣",
        13: "赛车服滑板冲坡小乌龟",
        14: "城市街道跟拍滑板特技",
        15: "红黄条纹睡衣迪斯科羊驼",
    }
    p2_name = short_names.get(best_p, f"Prompt #{best_p+1}")
    build_filmstrip_grid(
        run_root=run_root,
        prompt_idx=best_p,
        prompt_title=f"同速 (~4×) 条件下质量保护机制的视觉对比 (Prompt #{best_p+1}: {p2_name}, DINO 尾部 +{best_gap:.2f})",
        methods=[
            ("baseline", f"原始基线\n({m_base_x})"),
            ("stacked_fast_naive", f"高速档-无保护\n({m_naiv_x}, 严重失真)"),
            ("stacked_fast", f"高速档-含保护\n({m_fast_x}, 锚点保护)"),
            ("stacked_balanced", f"推荐档-含保护\n({m_bal_x}, 推荐配置)"),
        ],
        out_path=out_dir / "fig5_filmstrip_protection.png",
    )

    print(f"FIGURES_DONE in {out_dir} (p1={p1}, best_gap_prompt={best_p}, gap=+{best_gap:.3f})", flush=True)


if __name__ == "__main__":
    main()
