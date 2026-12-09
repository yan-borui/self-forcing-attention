# Self Forcing 全栈推理加速与质量保持模块 (`accel/`)

本目录包含 Self Forcing（Wan2.1-T2V-1.3B 4 步 DMD EMA）长视频生成（201 帧 / 51 潜在帧，480×832）的全栈推理加速、质量保持、评测及报告生成代码。全部实现自包含、零外部模块依赖，与 `ybr` 分支的 `course/` 目录完全解耦。

完整实验分析与图表请参见 [REPORT.md](REPORT.md) 与 [REPORT.pdf](REPORT.pdf)。

## 目录结构

```text
accel/
├── __init__.py                 # 公共接口导出
├── taehv_wrapper.py            # 轻量视频解码器 TAEHV (taew2_1.pth) 封装与首部 3 帧精确对齐
├── fast_runtime.py             # 零同步编译 Runtime (预计算 float32 RoPE / BHSD 原地 KV / FP8 / SageAttention 接口)
├── pipeline_accel.py           # AccelConfig、20+ 实验预设注册表与统一加速推理管线
├── prompts_scale201.txt        # 与 ybr 分支 scale-201 完全对齐的 16 条长视频提示词
├── run_accel_study.py          # 单配置推理与分阶段 CUDA 事件计时入口
├── run_batch.py                # 多配置单次载入批量实验入口
├── eval_utils.py               # 自包含视频解码、DINOv1 / OpenCLIP 评测与 VLM 评分解析工具
├── eval_accel.py               # LPIPS / PSNR / 锐度 / 色彩漂移 / DINOv1 / OpenCLIP 与 Wilcoxon 检验
├── eval_vlm_accel.py           # 独立 Qwen3-VL-32B-Instruct 盲评脚本（B300 accel/ 批次）
├── eval_ybr_videos.py          # 同口径评测 ybr 分支 4090 视频脚本（支持 --manifest 与 --ybr_run_dir）
├── make_figures.py             # 瀑布图、帕累托图、消融柱状图与多帧视觉对比图生成脚本
├── build_report_pdf.py         # Markdown -> A4 PDF 编译脚本 (WeasyPrint)
├── REPORT.md / REPORT.pdf      # 正式实验报告（Markdown 与 A4 PDF）
└── results/                    # 16 提示词 × 20 配置的实测汇总/逐例 CSV、4090 补评及论文级图表
    ├── batch_timing_summary.json
    ├── eval/                   # method_summary.csv, per_video_metrics.csv, paired_stats.json
    ├── vlm_eval/               # vlm_summary.csv, vlm_per_video.csv, vlm_paired_stats.json
    ├── ybr_4090_eval/          # ybr_4090_per_video.csv, ybr_4090_summary.csv, ybr_4090_paired_stats.json
    └── figures/                # fig1..fig5
```

## 推荐预设配置（B300, 16 条对齐提示词 × 201 帧）

| 预设名称 | 耗时 (s) | 加速比 | 帧率 (FPS) | DINO 尾部 ↑ | CLIP 尾部 ↑ | 32B 盲评画质 ↑ | 32B 盲评综合 ↑ | 适用场景 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `baseline` | 7.20 | 1.00× | 27.9 | 0.858 | 0.280 | 3.938 | 3.688 | 原始 BF16 + Wan2.1 VAE 基准 |
| `taehv_compile` | 3.24 | 2.22× | 62.0 | 0.842 | 0.275 | 3.500 | 3.438 | 纯系统与解码器底座（无算法近似） |
| `stacked_quality` | 2.50 | 2.88× | 80.4 | 0.862 | 0.277 | 4.125 | 3.812 | 保留完整 21 帧窗口的高保真配置 |
| **`stacked_balanced`** | **2.03** | **3.54×** | **98.9** | **0.891** | **0.281** | **4.188** | **4.062** | **默认推荐（速度与质量综合最优）** |
| **`stacked_fast`** | **1.85** | **3.89×** | **108.5** | **0.900** | **0.281** | **4.188** | **3.812** | **高速高吞吐（约 4× 加速）** |
| `stacked_ultra` | 1.51 | 4.77× | 133.2 | 0.882 | 0.284 | 3.938 | 3.688 | 极限吞吐（后段 2 步去噪） |

## 复现命令

### 1. 运行单个预设

```bash
python accel/run_accel_study.py \
  --preset stacked_balanced \
  --checkpoint_path checkpoints/self_forcing_dmd.pt \
  --data_path accel/prompts_scale201.txt \
  --num_output_frames 51 \
  --output_dir outputs/stacked_balanced
```

### 2. 批量运行全套 20 组消融与帕累托实验

```bash
PRESETS="baseline,taehv,fast_compile,taehv_compile,fp8_row,fp8_ffn,short12_nosink,short12_sink3,short9_nosink,short9_sink3,uniform_3step_drop750,hybrid_3step_anchor4,periodic_write,skip_late_write,stacked_quality,stacked_balanced,stacked_balanced_naive,stacked_fast,stacked_fast_naive,stacked_ultra"

python accel/run_batch.py \
  --presets "$PRESETS" \
  --data_path accel/prompts_scale201.txt \
  --num_output_frames 51 \
  --output_root outputs/study_16p \
  --skip_existing
```

### 3. 客观指标评测、32B 裁判盲评与图表/PDF 生成

```bash
# LPIPS / PSNR / 锐度 / 色彩漂移 / DINOv1 / OpenCLIP + Wilcoxon 检验
python accel/eval_accel.py \
  --results_root outputs/study_16p \
  --presets "$PRESETS" \
  --output_dir outputs/study_16p/eval

# 独立 Qwen3-VL-32B-Instruct 盲评
python accel/eval_vlm_accel.py \
  --run_root outputs/study_16p \
  --presets "baseline,taehv,fast_compile,taehv_compile,short12_nosink,short12_sink3,short9_nosink,short9_sink3,uniform_3step_drop750,hybrid_3step_anchor4,stacked_quality,stacked_balanced,stacked_balanced_naive,stacked_fast,stacked_fast_naive,stacked_ultra" \
  --output_dir outputs/study_16p/vlm_eval

# 生成论文级图表与多帧对比图
python accel/make_figures.py \
  --run_root outputs/study_16p \
  --eval_dir outputs/study_16p/eval \
  --vlm_dir outputs/study_16p/vlm_eval \
  --out_dir accel/results/figures

# 编译 A4 PDF 报告
python accel/build_report_pdf.py accel/REPORT.md accel/REPORT.pdf
```

## 与 `ybr` 分支（RTX 4090 SageAttention）的整合与口径说明

1. **SageAttention 正交叠加**：`FastCausalBlock` 与 `AccelConfig` 已预留 `attn_backend="sage"` 接口（CLI 支持 `--attn_backend sage`）。在安装有 `sageattention` 的 RTX 4090 环境下，可直接将 `ybr` 分支的 `Sage 1` 与本模块的 `TAEHV` + 锚点短窗 + 前段保护混合步数正交叠加。
2. **4090 侧同口径补评一键入口**：仓库 `accel/results/ybr_4090_eval/` 已包含对 `origin/ybr` 全部 62 段归档 4090 视频的同口径 DINOv1 / OpenCLIP / 32B 盲评结果。对于未入库的 4090 批次（如 `vae-sage2-20261207` 128 段视频或全量 `scale-201`），可直接运行：

```bash
python accel/eval_ybr_videos.py \
  --ybr_run_dir /path/to/vae-sage2-20261207 \
  --output_dir outputs/ybr_vae_sage_eval
```

3. **随机种子口径差异**：`ybr` 分支采用单进程启动时设种一次并顺序抽样 16 条提示词；本模块采用逐条确定性设种（`seed = 2026 + i`）叠加按 `(chunk, next_raw_t)` 绑定的步间噪声种子（保证 3 步与 4 步在重合时间步共享相同噪声）。跨分支对比时均以各自同卡 BF16 基线作配对参照。
