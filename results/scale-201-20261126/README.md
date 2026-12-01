# 201 帧扩样对照

从 MovieGenVideoBench_extended 预先选择 16 条新提示词，覆盖服装颜色、双主体和持续运动。六种策略独立起进程，每个进程以种子 2026 启动，按同一顺序逐条抽取噪声。同一提示词的六种输出配对，每条提示词只有一次随机实现。质量覆盖全部提示词，速度取每种策略后 15 条的中位数。201 帧，832×480，4 步，7 块滑窗。

- native_write 相对 native_last_denoise 的末段 LPIPS 配对中位差 +0.00175，胜 7/16，双侧 Wilcoxon p=0.5619，Holm 校正 p=0.8457。
- native_write 相对 sage 的末段 LPIPS 配对中位差 -0.00353，胜 11/16，双侧 Wilcoxon p=0.2312，Holm 校正 p=0.8457。
- periodic_write 相对 sage 的末段 LPIPS 配对中位差 -0.00689，胜 10/16，双侧 Wilcoxon p=0.2114，Holm 校正 p=0.8457。
- early_write 相对 sage 的末段 LPIPS 配对中位差 -0.00449，胜 10/16，双侧 Wilcoxon p=0.3755，Holm 校正 p=0.8457。

本批数据未确立写回保护显著优于末次去噪保护。
以热样本速度和相对原生的末段 LPIPS 衡量，样本内前沿为 native、early_write、sage。

属性评测缺少离线 CLIP、OpenCLIP 或 SigLIP 图文权重，跳过。主体一致性和成像质量分别衡量视觉特征稳定性和画质，均不能直接判断服装颜色与提示词是否吻合。LPIPS 衡量与 BF16 参照的距离。结论限于本批有意筛选的提示词和单一种子。

[逐策略汇总](summary/policies.csv) · [配对统计](summary/paired_stats.json) · [样例选取记录](summary/previews/selection.json)

同一批逐帧记录可按视频块重算。第 130–153 与 178–201 帧对两种写回策略的排序在 14/16 条视频上反转，两个窗口同时提前 12 帧后变为 9/16。[逐帧与取窗分析](../write-analysis/README.md) · [两组配对画面](../../course/report_assets/figures/write-windows.pdf)

固定这 16 条提示词及其顺序后，种子 2027 的原生、逐块写回和末次去噪对照新增 48 段视频。两种等预算策略各胜 8 条，两次种子之间有 7 条换了胜方。[第二种子复核](../seed-replication-20261201/README.md)
