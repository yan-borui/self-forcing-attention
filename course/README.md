# Self Forcing × SageAttention

在冻结的四步 Self Forcing 上，先用单次干净写回干预定位误差，再用 16 条提示词比较六种自注意力精度策略。201 帧全 Sage 的热样本耗时中位数从 38.29 秒降到 32.47 秒，加速 1.179 倍。前四块写回保留 BF16 只占全部查询与键配对数的 2.04%，在 10/16 条提示词上更接近原生的末段视频。固定这批提示词及其顺序，换种子后，逐块写回与末次去噪的胜方在 7/16 条上反转。[六策略数据](../results/scale-201-20261126/summary/policies.csv) · [两种子逐例比较](../results/seed-replication-20261201/summary/per_prompt.csv) · [演示视频](report_assets/videos) · [实验图](report_assets/figures) · [选题与对照设计](proposal.md)

| 实验 | 结果 | 入口 |
|---|---|---|
| 201 帧，两个种子，原生或 Sage 1 配 Wan 或 TAEW，另做 81 帧剖析 | [四组结果与编译回退](../results/vae-sage2-20261207/README.md) · [128 段逐例数据](../results/vae-sage2-20261207/videos.csv) | [适配器](vae_sage/variant.py) · [调度](vae_sage/run_stage.sh) · [运行](vae_sage/run.py) · [评分](vae_sage/score.py) |
| 201 帧，前四块写回在两个种子上的复核 | [80 段新生成、48 段复用](../results/early-repeat-20261205/README.md) · [逐例胜负](../results/early-repeat-20261205/pairs.csv) | [运行](run_early_repeat.sh) · [评分](score_early_repeat.py) · [汇总](early_summary.py) · [抽帧](early_review.py) |
| 81 帧，四种策略、官方基线、逐层缓存诊断 | [报告与样例视频](../results/pilot-20261123-194819/README.md) | [生成](run_pilot.sh) · [评估](analyze_pilot.sh) |
| 201 帧，7 块滚动缓存、两个压力提示词与两个种子 | [报告与样例视频](../results/length-201-20261124/README.md) · [逐块曲线](../results/length-201-20261124/summary/length-curves.png) · [两条原生轨迹的距离](../results/write-analysis/native_draws.csv) | [生成](run_length.sh) · [评估](analyze_length.sh) · [汇总](summarize_length.py) · [跨次抽样比较](analyze_native_draws.py) |
| 81 与 201 帧分阶段计时、中心化缓冲区对照 | [耗时拆分](../results/profile-bottleneck-20261126/README.md) | [运行](run_profile.sh) · [汇总](profile_summary.py) |
| 201 帧、16 条提示词、六种精度策略 | [配对比较与统计检验](../results/scale-201-20261126/README.md) | [运行](run_scale.sh) · [汇总](scale_summary.py) |
| 固定 16 条提示词顺序，复核等预算策略 | [复核方法与结果](../results/seed-replication-20261201/README.md) · [配对检验](../results/seed-replication-20261201/summary/paired_stats.json) | [运行](run_seed_repeat.sh) · [评分](score_seed_repeat.py) |
| 已有轨迹的相同前缀、计算预算和后段策略排序 | [CPU 分析与数据](../results/write-analysis/README.md) · [逐块热图与两组画面对照](report_assets/figures/write-windows.pdf) | [前缀比较](analyze_prefix.py) · [预算与耗时](analyze_write_budget.py) · [位移](analyze_write_direction.py) · [逐帧比较](analyze_write_frames.py) |
| 单段生成省略末块写回、相同潜变量的导出差异 | [三组配对结果](../results/terminal-write-20261130/README.md) | [运行](run_terminal.sh) · [逐元素比较](measure_terminal.py) · [末段感知距离](score_terminal_exports.py) |
| 保留七块历史，比较七槽与八槽的缓存搬移 | [缓存布局与配对计时](../results/cache-roll-20261130/README.md) | [冻结源快照](prepare_cache_roll.py) · [运行](run_cache_roll.sh) · [逐块比较](measure_cache_roll.py) |

各轮远端独立目录保留原始视频、解码前潜变量、参数、逐例测量与执行记录。本地保留首轮与长度实验的原始输出，其余批次按需取回摘要、示例及日志。已纳入版本管理的潜变量 `.pt` 使用 Git LFS。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch ybr https://github.com/yan-borui/self-forcing-attention.git
cd self-forcing-attention
# 需要潜变量时再执行下一行。
git lfs pull --include='results/**/*.pt'
```

复现用 Self Forcing DMD EMA、Wan2.1-T2V-1.3B 和 SageAttention 1.0.6。运行脚本从仓库根目录寻找 `checkpoints/`、`wan_models/`、`.venv/` 和评估资源 `.course/eval/`。留档的单例命令以 `${PROJECT_ROOT}` 代表仓库根目录。[模型版本](../results/length-201-20261124/provenance/models.txt) · [核心依赖](../results/length-201-20261124/environment.txt) · [作者的模型准备说明](https://github.com/guandeh17/Self-Forcing#installation)

共享单卡上，单条 GPU 命令以 `~/.local/bin/with-gpu COMMAND [ARGS...]` 启动。账户执行器统一取得共享锁并等待在用的 CUDA 进程结束。分阶段计时、六策略比较、末块写回、缓存布局与第二种子复核的驱动均在内部调用该入口，驱动本身用 `bash` 启动。分阶段与扩样脚本从 Git 工作树获取项目根目录，也可用环境变量 `PROJECT_ROOT` 指定。归档命令及日志统一用 `${PROJECT_ROOT}` 表示实验机上的项目位置。
