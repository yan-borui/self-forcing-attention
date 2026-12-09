# Same-day VBench subset execution plan

Goal: complete Steps 8 and 9 at a small, disclosed scale on the RTX 3090 today.
User direction: full generation is unnecessary; finish generation and evaluation today.
Decision: 40 official prompts, at least 3 per dimension, 5 samples each; 3 flicker prompts have 25 samples each. Total 260 videos. This is an exploratory subset, not the paper's Table 1 benchmark.
Alternatives: first N prompts fail dimension coverage; full benchmark exceeds today's budget.

- [x] Stop full generation and its waiting evaluator; preserve outputs.
- [x] Fix metadata and selection seed, preserving official semantic labels and original/expanded prompt pairs.
- [x] Reuse only videos whose jobs, source, weights, environment and hashes match.
- [ ] Run bounded generation in tmux and verify all 260 records and video hashes.
- [ ] Run all 16 official dimensions using subset metadata, applying the official static filter before flicker evaluation.
- [ ] Record per-dimension scores, scored counts, timings and any failures. Only aggregate all 16 passing dimensions, prominently labeled SUBSET ONLY.

Checks: exactly 40 unique prompts, 260 unique jobs, all 16 dimensions >=3 prompts, immutable selection, no altered original model/evaluation source. If static filtering yields fewer than 5 usable samples, report the shortage; never fake completeness. Keep original full-run files for future resumption.
