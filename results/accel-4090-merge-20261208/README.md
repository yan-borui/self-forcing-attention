# RTX 4090 上的全栈加速与 SageAttention

2026 年 12 月 8 日，单卡 RTX 4090。**高速档 + Sage 2 最快，201 帧中位数为 11.303 秒，相对原生 46.000 秒加速 4.070 倍。** 均衡档 + Sage 2 用 11.911 秒，保留了更接近原生的画面。两组相差 0.609 秒，整段配对 p=0.0577。高速档的全段 LPIPS 比均衡档高 0.0215，16 条里有 15 条更高，p=0.00336。

[九组摘要](summary/summary.csv) · [144 条配对数据](summary/per_video.csv) · [双侧 Wilcoxon](summary/paired_stats.json) · [复用清单](provenance/reuse.json) · [生成日志](logs/full.log) · [评分日志](logs/eval.log)

## 耗时与显存

与 `origin/accel@95525ef` 对齐。各组均用同一四步 Self Forcing EMA，BF16，51 个潜帧，201 帧 RGB，832×480，16 fps。逐组先用第 0 条提示词和独立种子 12025 生成一次完整预热，随后 16 条按索引 $i$ 使用种子 $2026+i$。各时间列按 CUDA 事件计时，取 16 条中位数。整段含文本及卸载、DiT、VAE 和管线内开销，排除加载、预热、初始噪声生成、写盘及评分。核心按每条 `dit_s + vae_s` 取中位数。DiT 含去噪和写回。倍数分别取相同计时范围的原生中位数除以该组中位数。峰值为 16 条中 PyTorch 已分配量的最大值。

| 配置 | 前向 | 整段 s | 倍数 | 文本 s | 去噪 s | 写回 s | DiT s | VAE s | 核心 s | 核心倍数 | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 85 | 46.000 | 1.000 | 7.401 | 21.233 | 5.236 | 26.467 | 12.157 | 38.623 | 1.000 | 13311 |
| `taehv_compile` | 84 | 25.895 | 1.776 | 3.498 | 17.905 | 4.111 | 22.019 | 0.376 | 22.394 | 1.725 | 11645 |
| `stacked_balanced` | 65 | 15.774 | 2.916 | 2.610 | 10.866 | 1.913 | 12.777 | 0.376 | 13.153 | 2.936 | 9177 |
| `stacked_balanced_sage` | 65 | 13.452 | 3.420 | 2.458 | 9.032 | 1.594 | 10.627 | 0.376 | 11.004 | 3.510 | 9177 |
| `stacked_balanced_sage2` | 65 | 11.911 | 3.862 | 2.050 | 8.057 | 1.427 | 9.484 | 0.376 | 9.860 | 3.917 | 9177 |
| `stacked_fast` | 65 | 14.063 | 3.271 | 2.371 | 9.603 | 1.712 | 11.315 | 0.376 | 11.690 | 3.304 | 8354 |
| `stacked_fast_sage` | 65 | 12.416 | 3.705 | 2.372 | 8.205 | 1.465 | 9.670 | 0.376 | 10.047 | 3.844 | 8354 |
| `stacked_fast_sage2` | 65 | 11.303 | 4.070 | 2.190 | 7.400 | 1.328 | 8.728 | 0.376 | 9.104 | 4.243 | 8354 |
| `stacked_balanced_naive` | 59 | 14.554 | 3.161 | 2.357 | 10.276 | 1.554 | 11.830 | 0.376 | 12.205 | 3.164 | 9177 |

- **均衡档。** Sage 2 相对 SDPA 加速 1.324 倍，相对 Sage 1 加速 1.129 倍。对 Sage 1，15/16 条整段更快，p=0.00131。核心平均少 1.146 秒，16/16 条更快，p=0.000031。文本阶段也平均少 0.676 秒，p=0.0110。
- **高速档。** Sage 2 相对 SDPA 加速 1.244 倍，相对 Sage 1 加速 1.099 倍。对 Sage 1，14/16 条整段更快，p=0.0131。核心平均少 0.940 秒，16/16 条更快，p=0.000031。
- **卸载。** 九组均以 DynamicSwap 逐层卸载文本编码器。前序[常驻消融](../accel-4090-20261207/repairs/README.md)仅测了 Sage 1 + TAEW，并在解码前释放 KV，峰值达到 19,812 MiB。沿用六组原协议可避免给部分配置引入新的缓存寿命和显存条件。两批按顺序运行，文本搬运时长有波动，观察算子增量时应同时看核心耗时。

## 画质与保护效果

下表为组均值。LPIPS AlexNet v0.1、PSNR 和锐度比相对同提示词、同种子的本机原生 MP4。全段每 4 帧取 1 帧，含末帧，共 51 帧。末段 LPIPS 和 PSNR 取最后连续 24 帧。DINOv1 ViT-B/16 主体分、首尾锚点和 OpenCLIP ViT-L/14 OpenAI 使用原脚本的抽样序列，锚点和 CLIP 末段使用 12 个采样点。动态为相邻帧平均绝对差，色漂为首尾各 16 帧平均 RGB 的差向量范数。这里的主体分与动态口径不同于[固定种子专项](../sage2-seed2028-20261208/README.md)的整段 VBench。

| 配置 | 全段 LPIPS | 末段 LPIPS | 末段 PSNR dB | 锐度比 | DINO 主体 | DINO 锚点 | CLIP 全段 | CLIP 末段 | 动态 | 色漂 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.0000 | 0.0000 | 60.00 | 1.0000 | 0.8944 | 0.8357 | 0.2739 | 0.2676 | 0.0392 | 0.1167 |
| `taehv_compile` | 0.3107 | 0.3949 | 13.93 | 0.9803 | 0.8965 | 0.8496 | 0.2732 | 0.2667 | 0.0412 | 0.1328 |
| `stacked_balanced` | 0.3815 | 0.5153 | 11.87 | 0.8846 | 0.9008 | 0.8792 | 0.2771 | 0.2767 | 0.0444 | 0.0572 |
| `stacked_balanced_sage` | 0.3725 | 0.4906 | 12.15 | 0.8877 | 0.9033 | 0.8772 | 0.2777 | 0.2746 | 0.0443 | 0.0686 |
| `stacked_balanced_sage2` | 0.3815 | 0.5084 | 12.07 | 0.8888 | 0.9031 | 0.8836 | 0.2775 | 0.2750 | 0.0428 | 0.0698 |
| `stacked_fast` | 0.3953 | 0.5170 | 12.08 | 0.8591 | 0.9002 | 0.8836 | 0.2783 | 0.2753 | 0.0454 | 0.0536 |
| `stacked_fast_sage` | 0.3867 | 0.5189 | 12.01 | 0.8761 | 0.9049 | 0.8937 | 0.2777 | 0.2769 | 0.0449 | 0.0524 |
| `stacked_fast_sage2` | 0.4030 | 0.5297 | 11.65 | 0.8490 | 0.9023 | 0.8898 | 0.2777 | 0.2769 | 0.0448 | 0.0663 |
| `stacked_balanced_naive` | 0.5883 | 0.6426 | 10.11 | 1.0293 | 0.8638 | 0.7366 | 0.2754 | 0.2703 | 0.0365 | 0.1278 |

- 相同窗口下，Sage 2 对 Sage 1 的末段 LPIPS 均差在均衡档为 +0.0178（p=0.1754），高速档为 +0.0108（p=0.2744）。高速档锐度比从 0.8761 降至 0.8490，p=0.0577。小样本未检出显著差异不能证明画质等价。
- **保护组对无保护组，均为 SDPA、12 帧窗口。** 保留 3 个起始潜帧和前四块 4 步去噪后，全段 LPIPS 在 16/16 条下降，均差 −0.2068，p=0.000031。末段从 0.6426 降至 0.5153，13/16 条下降，p=0.000763。DINO 锚点增加 0.1426，p=0.000031，色漂减少 0.0706，p=0.000580。两种保护同时变化，写回次数也由 8 次变为 10 次。总前向由 59 增至 65，整段中位数增加 1.220 秒。
- 队友在 [B300 的原始结果](https://github.com/yan-borui/self-forcing-attention/blob/95525ef/accel/results/eval/method_summary.csv)中，无保护与保护均衡档分别为 1.908 和 2.033 秒，末段 LPIPS 从 0.6418 降至 0.4909。两卡方向一致。其他共享配置见[两卡对照](../accel-4090-20261207/README.md)。该提交没有 B300 的 Sage 档实测。
- [幼儿和玩具熊](frames/accel_2031_p05.jpg)的无保护组从第 134 帧可见背景破碎，末帧出现高饱和彩块。均衡 SDPA 的末段 LPIPS 为 0.2819，无保护组为 0.6946。[滑板场](frames/accel_2033_p07.jpg)的无保护组末段 LPIPS 为 0.6248，略低于保护组的 0.6319，但末尾锚点由 0.7488 降至 0.6986。黑绿帧筛查均通过，仍可见场景或主体变化。

## 来源和可比性

[核对脚本](../../course/merge_4090/reuse.py)逐组核对 `95525ef` 的评分源码、提示词、部署补丁、配置、卸载、预热、种子、视频流、计时和逐例评分。原来六组共 96 条以符号链接只读引用 `/data/accel-4090-20261207/runs/`，质量来自[同批逐条评分](../accel-4090-20261207/eval_accel/per_video_metrics.csv)。本批仅生成和评测两组 `_sage2` 与一组 `_naive`，共 48 条。各组均用同一原生视频作参照。实际来源见逐例表的 `source` 列。

[原始新增表](eval_new/per_video_metrics.csv)由未改动的 `accel/eval_accel.py` 生成。没有独立 `fast_compile` 参照，原脚本将带 `_c` 的字段回填为原生参照值。新增三组之间不包含原脚本预设的完整配对，故[原配对文件](eval_new/paired_stats.json)为空对象。[补全统计](../../course/merge_4090/summarize_b.py)按提示索引核对种子，使用原脚本相同的双侧 Wilcoxon 方法跨九组配对。每项含 16 对、两均值、前者减后者的均差、胜负条数和未经多重比较校正的 p 值。日志中的 OpenCLIP QuickGELU 提示与前批一致，保留原加载参数。DINO 读取最后一层 CLS，未用到缺省的 pooler。

## 复现与恢复

远端目录为 `/data/accel-4090-merge-20261208/`。正式视频在 `runs/<配置>/prompt_00.mp4` 至 `prompt_15.mp4`。保留相邻的 `summary.csv` 和 `aggregate.json`。恢复六组链接时保留上一批根目录。分组前向及窗口设置见[复用配置](provenance/reuse.json)和[新增配置](runs/batch_timing_summary.json)。均衡用窗口 12，高速用窗口 9，均保留起始 3 帧，前四块 4 步、后段 3 步，后段隔块干净写回并跳过末次写回。无保护组关闭起始保留，所有块 3 步。原生使用 FA2，FastRuntime 的非 Sage 路径使用 SDPA。

1. 新建空批次，复制上一批已应用[4090 补丁](../../course/accel_4090/rtx4090.patch)的 `src/`，保留权重软链接。复制[公共运行工具](../../course/accel_4090/)和[新增入口](../../course/merge_4090/)至 `ops/`，创建 `runs/`、`inputs/`、`attempts/`、`provenance/`、`logs/`、`summary/`、`tmp/` 和 `cache/torch/hub/checkpoints/`。沿用历史 `inputs/accel.tar`、`inputs/ybr_prompts.txt` 及 AlexNet 权重。
2. 在新批次根运行 `bash ops/job.sh audit cpu 0 python "$PWD/ops/reuse.py"`，确认退出码为 0 后在 `src/` 执行 `git apply --unidiff-zero ../ops/sage2_hnd.patch`。该[增量补丁](../../course/merge_4090/sage2_hnd.patch)沿用 HND 的 `k_attn - k_attn.mean(dim=2, keepdim=True)` 和 `smooth_k=False`。两版都只在 Sage 内核处使用共享的 `torch._dynamo.disable` 边界，其他层保留 `torch.compile(dynamic=True)`。Sage 2 使用 SM89 的 INT8 QK、FP8 PV、per-thread 和 fp32+fp16 累加。原虚拟环境保持 Sage 1.0.6。
3. 从新批次根执行 `bash ops/queue_b.sh checks /data/sage2-seed2028-20261208`。等待 `logs/queue_checks.exit` 为 0。查看 [Sage 1](provenance/sage_kv.json) 和 [Sage 2](provenance/sage2_kv.json) 的单块结果。两版的 4,680 个历史位置均逐元素不变，当前 K、V 写入正确，输出有限，各编译出两张图。设备为 SM89，仅 FA2 可用。[两条完整检查](logs/pilot.log)核实 TAEW 首部裁 3 帧、输出 `[1,201,3,480,832]`、范围 `[-1,1]`。[抽帧](attempts/pilot/preview.jpg) · [颜色](attempts/pilot/colors.csv)
4. 执行 `bash ops/queue_b.sh measure /data/sage2-seed2028-20261208`。[调度入口](../../course/merge_4090/queue_b.sh)通过双层锁运行[三组生成及原版评测](../../course/merge_4090/run_b.sh)，保留独立日志、PID 和退出码。检查[队列退出](logs/queue_measure.log)、[环境](provenance/environment.json)、[颜色](summary/colors.csv)和[关键帧回读](logs/visuals.log)。

盲评包位于 `/data/accel-4090-merge-20261208/accel_keyframes_for_32b.tar.gz`，共 32,824,910 字节。用原版 `extract_keyframes(video_path, num_frames=4, max_width=512)` 提取第 1、68、134、201 帧，逐张读回核验 576 张 512×295 JPEG。包中清单只有随机打乱的编号、提示词及帧名。[独立解盲表](inputs/accel_key.csv)留到评分后使用。4090 上仅完成客观指标，未运行 32B 视觉盲评。
