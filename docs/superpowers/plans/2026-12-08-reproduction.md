# Self Forcing Reproduction Implementation Plan
> Execute inline, using executing-plans. User explicitly authorized execution of Steps 5-9.
Goal: reproduce released DMD inference and evaluate VBench on the current RTX 3090.
Architecture: preserve original inference source; use experiment-specific wrappers/configuration and sequential GPU jobs in tmux.
Tech Stack: existing self_forcing Python 3.10 environment; separate VBench environment on data disk.
Spec: user Steps 5-9; official Self Forcing README and VBench standard evaluation protocol.

## Global Constraints
- Workspace wzy, original model/attention source unchanged.
- EMA DMD weights, 832x480; record seeds, hashes, commands and all deviations.
- All long processes in tmux; no simultaneous GPU experiments.
- Do not describe partial VBench dimensions as a total score, or RTX3090 measurements as H100 reproduction.

## Review Focus
- 51 latent frames require finite local_attn_size to enable rolling cache.
- Five simultaneous samples may exceed 24GB; use independent recorded per-video seeds and batch size 1 if needed.
- VBench filenames must match complete original prompts and sample indices; avoid inference.py's 100-character truncation.
- Temporal flickering needs 25 candidates and official static filtering.
- Resume only validated files; record failures and avoid silently reusing incomplete results.

## Tasks
- [x] Step 5: run official inference.py, seed 0, first prompt, 21 latent frames. Decode all 81 output frames.
- [x] Step 6: run first 16 prompts, seed 2026, 21 latent frames. Verify 16 complete 81-frame videos.
- [x] Step 7: record baseline YAML copy with local_attn_size=21, sink_size=0; run first 16 prompts with seed 2026 and 51 latent frames. Verify 16 complete 201-frame videos. Label as rolling-cache extrapolation, not exact paper long-video reproduction.
- [ ] Step 8: verify all 946 paired VBench lines (944 unique prompts) against official metadata; build resumable single-sample runner if needed, preserving full prompt filenames; generate 5 videos per prompt and 25 for temporal flickering with recorded seeds.
- [ ] Step 9: create separate vbench environment, pin versions and official evaluator commit, install weights/dependencies; validate subset before full evaluation; run all 16 dimensions and official aggregation only with complete coverage.
- [ ] Save results, limits and environment manifest; inspect generated artifacts and report measured results.

## Execution checkpoint
Steps 5-7 completed and decoded. Step 8: one VBench pilot verified and resume verified; full 6220-video queue launched in tmux. Step 9: separate environment, all official metric runtime probes and static-filter probe passed; full evaluation queued after generation. No full VBench aggregate exists yet.
