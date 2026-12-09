"""Unified Accelerated Causal Inference Pipeline with Quality-Preservation Controls."""

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple
import torch

from pipeline.causal_inference import CausalInferencePipeline
from demo_utils.memory import get_cuda_free_memory_gb, move_model_to_device_with_memory_preservation
from accel.fast_runtime import FastCausalWanModel
from accel.taehv_wrapper import TAEHVWrapper


@dataclass
class AccelConfig:
    name: str = "baseline"
    # VAE acceleration
    use_taehv: bool = False
    compile_taehv: bool = False
    taehv_path: str = "checkpoints/taew2_1.pth"
    # System runtime & precision
    fast_runtime: bool = False
    compile_dit: bool = False
    fp8_mode: str = "none"  # none | row_all | tensor_all | ffn_only | protect_edges
    attn_backend: str = "sdpa"  # sdpa | sage (optional RTX 4090 SageAttention integration)
    # KV cache geometry & quality preservation
    local_attn_size: int = 21  # latent frames (21 = 7 blocks, 12 = 4 blocks, 9 = 3 blocks)
    sink_size: int = 0  # permanent anchor sink frames pinned at start of KV cache (0 or 3)
    # Step-aware dynamic attention window (read-only view per denoising step; None = full local_attn_size)
    # List length should match the active denoising step count (or will clamp to last entry).
    step_window_anchor: Optional[List[int]] = None
    step_window_late: Optional[List[int]] = None
    step_sink_frames: int = 0  # anchor sink frames kept inside trimmed step window
    # Denoising step schedule & early-anchor protection
    denoising_steps_anchor: List[int] = field(default_factory=lambda: [1000, 750, 500, 250])
    denoising_steps_late: List[int] = field(default_factory=lambda: [1000, 750, 500, 250])
    anchor_chunks: int = 0  # chunks [0..anchor_chunks-1] use anchor schedule; rest use late schedule
    # Clean KV write policy
    # - full: write t=0 on every chunk (matching stock CausalInferencePipeline)
    # - skip_terminal: skip lossless clean write on final chunk
    # - periodic_late: keep clean write on chunks < anchor_chunks and even late chunks; reuse last denoise KV on odd late chunks
    # - skip_late: keep clean write on chunks < anchor_chunks; skip clean write on all late chunks
    write_policy: str = "full"


def build_presets() -> Dict[str, AccelConfig]:
    """Curated single-axis ablations and stacked speed-quality Pareto operating points."""
    presets = {
        # 0. Exact stock baseline (BF16 eager DiT + Wan2.1 VAE)
        "baseline": AccelConfig(
            name="baseline",
            use_taehv=False,
            fast_runtime=False,
            compile_dit=False,
            local_attn_size=21,
            sink_size=0,
            write_policy="full",
        ),
        # 1. Axis 1: Lightweight VAE only
        "taehv": AccelConfig(
            name="taehv",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=False,
            compile_dit=False,
            local_attn_size=21,
            sink_size=0,
            write_policy="full",
        ),
        # 2. Axis 2: Lossless Zero-Sync Runtime + torch.compile only (with Wan VAE)
        "fast_compile": AccelConfig(
            name="fast_compile",
            use_taehv=False,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            write_policy="skip_terminal",
        ),
        # 3. System Foundation: TAEHV + FastRuntime + torch.compile (near-lossless)
        "taehv_compile": AccelConfig(
            name="taehv_compile",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            write_policy="skip_terminal",
        ),
        # 4. Blackwell FP8 Linear ablations (on top of taehv_compile)
        "fp8_row": AccelConfig(
            name="fp8_row",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            fp8_mode="row_all",
            local_attn_size=21,
            sink_size=0,
            write_policy="skip_terminal",
        ),
        "fp8_protect": AccelConfig(
            name="fp8_protect",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            fp8_mode="protect_edges",
            local_attn_size=21,
            sink_size=0,
            write_policy="skip_terminal",
        ),
        "fp8_ffn": AccelConfig(
            name="fp8_ffn",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            fp8_mode="ffn_only",
            local_attn_size=21,
            sink_size=0,
            write_policy="skip_terminal",
        ),
        # 5. Axis 3a: Step-Aware Dynamic Attention Window (full 21f KV intact!)
        "step_win_6_21": AccelConfig(
            name="step_win_6_21",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            step_window_anchor=[6, 6, 21, 21],
            step_window_late=[6, 6, 21, 21],
            step_sink_frames=0,
            write_policy="skip_terminal",
        ),
        "step_win_9s_21": AccelConfig(
            name="step_win_9s_21",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            step_window_anchor=[9, 9, 21, 21],
            step_window_late=[9, 9, 21, 21],
            step_sink_frames=3,
            write_policy="skip_terminal",
        ),
        # 6. Axis 3b: Short Sliding Window — Naive (sink=0) vs Sink-Protected (sink=3)
        "short12_nosink": AccelConfig(
            name="short12_nosink",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=12,
            sink_size=0,
            write_policy="skip_terminal",
        ),
        "short12_sink3": AccelConfig(
            name="short12_sink3",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=12,
            sink_size=3,
            write_policy="skip_terminal",
        ),
        "short9_nosink": AccelConfig(
            name="short9_nosink",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=9,
            sink_size=0,
            write_policy="skip_terminal",
        ),
        "short9_sink3": AccelConfig(
            name="short9_sink3",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=9,
            sink_size=3,
            write_policy="skip_terminal",
        ),
        # 7. Axis 4: Timestep Schedule & Clean-Write Policy
        "uniform_3step_drop750": AccelConfig(
            name="uniform_3step_drop750",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            denoising_steps_anchor=[1000, 500, 250],
            denoising_steps_late=[1000, 500, 250],
            anchor_chunks=0,
            write_policy="skip_terminal",
        ),
        "uniform_3step_drop500": AccelConfig(
            name="uniform_3step_drop500",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            denoising_steps_anchor=[1000, 750, 250],
            denoising_steps_late=[1000, 750, 250],
            anchor_chunks=0,
            write_policy="skip_terminal",
        ),
        "hybrid_3step_anchor4": AccelConfig(
            name="hybrid_3step_anchor4",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            denoising_steps_anchor=[1000, 750, 500, 250],
            denoising_steps_late=[1000, 500, 250],
            anchor_chunks=4,
            write_policy="skip_terminal",
        ),
        "hybrid_3step_d500_a4": AccelConfig(
            name="hybrid_3step_d500_a4",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            denoising_steps_anchor=[1000, 750, 500, 250],
            denoising_steps_late=[1000, 750, 250],
            anchor_chunks=4,
            write_policy="skip_terminal",
        ),
        "hybrid_2step_anchor4": AccelConfig(
            name="hybrid_2step_anchor4",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            denoising_steps_anchor=[1000, 750, 500, 250],
            denoising_steps_late=[1000, 250],
            anchor_chunks=4,
            write_policy="skip_terminal",
        ),
        "periodic_write": AccelConfig(
            name="periodic_write",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            anchor_chunks=4,
            write_policy="periodic_late",
        ),
        "skip_late_write": AccelConfig(
            name="skip_late_write",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            anchor_chunks=4,
            write_policy="skip_late",
        ),
        # 8. Clean Stacked Full-Pipeline Operating Points (removing harmful nosink step_window!)
        # Tier 2: Full 21f KV + Anchor-Protected Hybrid 3-Step + Periodic Clean Write (~2.9x, max fidelity)
        "stacked_quality": AccelConfig(
            name="stacked_quality",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=21,
            sink_size=0,
            denoising_steps_anchor=[1000, 750, 500, 250],
            denoising_steps_late=[1000, 500, 250],
            anchor_chunks=4,
            write_policy="periodic_late",
        ),
        # Tier 3: Sink-Protected 12f (sink=3) + Anchor-Protected Hybrid 3-Step + Periodic Clean Write (~3.6x)
        "stacked_balanced": AccelConfig(
            name="stacked_balanced",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=12,
            sink_size=3,
            denoising_steps_anchor=[1000, 750, 500, 250],
            denoising_steps_late=[1000, 500, 250],
            anchor_chunks=4,
            write_policy="periodic_late",
        ),
        "stacked_balanced_naive": AccelConfig(
            name="stacked_balanced_naive",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=12,
            sink_size=0,
            denoising_steps_anchor=[1000, 500, 250],
            denoising_steps_late=[1000, 500, 250],
            anchor_chunks=0,
            write_policy="periodic_late",
        ),
        # Tier 4: Sink-Protected 9f (sink=3) + Anchor-Protected Hybrid 3-Step + Periodic Clean Write (~4.0x)
        "stacked_fast": AccelConfig(
            name="stacked_fast",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=9,
            sink_size=3,
            denoising_steps_anchor=[1000, 750, 500, 250],
            denoising_steps_late=[1000, 500, 250],
            anchor_chunks=4,
            write_policy="periodic_late",
        ),
        "stacked_fast_naive": AccelConfig(
            name="stacked_fast_naive",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=9,
            sink_size=0,
            denoising_steps_anchor=[1000, 500, 250],
            denoising_steps_late=[1000, 500, 250],
            anchor_chunks=0,
            write_policy="periodic_late",
        ),
        # Tier 5: Sink-Protected 9f (sink=3) + Anchor-Protected Hybrid 2-Step + Periodic Clean Write (~4.7x)
        "stacked_ultra": AccelConfig(
            name="stacked_ultra",
            use_taehv=True,
            compile_taehv=True,
            fast_runtime=True,
            compile_dit=True,
            local_attn_size=9,
            sink_size=3,
            denoising_steps_anchor=[1000, 750, 500, 250],
            denoising_steps_late=[1000, 250],
            anchor_chunks=4,
            write_policy="periodic_late",
        ),
    }


    for name in ("stacked_balanced", "stacked_fast"):
        presets[name + "_sage"] = replace(presets[name], name=name + "_sage", attn_backend="sage")
    return presets


class AcceleratedCausalPipeline:
    """Runs Self Forcing under any `AccelConfig` with exact CUDA-event stage profiling."""

    def __init__(self, base_pipeline: CausalInferencePipeline, cfg: AccelConfig, device: torch.device):
        self.base = base_pipeline
        self.cfg = cfg
        self.device = device
        self.num_frame_per_block = base_pipeline.num_frame_per_block
        self.frame_seq_length = base_pipeline.frame_seq_length
        self.scheduler = base_pipeline.scheduler

        # Precompute GPU sigmas/timesteps once to avoid 85 H2D copies in _convert_flow_pred_to_x0
        self._sched_timesteps_gpu = self.scheduler.timesteps.double().to(device)
        self._sched_sigmas_gpu = self.scheduler.sigmas.double().to(device)

        # Build warped timestep map: raw int (e.g. 1000, 750, 500, 250) -> warped float tensor value
        self._full_timesteps_cpu = torch.cat(
            (self.scheduler.timesteps.cpu(), torch.tensor([0.0], dtype=torch.float32))
        )
        self.warped_anchor = self._warp_steps(cfg.denoising_steps_anchor)
        self.warped_late = self._warp_steps(cfg.denoising_steps_late)

        # Configure VAE decoder
        if cfg.use_taehv:
            self.vae = TAEHVWrapper(
                checkpoint_path=cfg.taehv_path,
                parallel=True,
                compile_decoder=cfg.compile_taehv,
                dtype=torch.bfloat16,
                device=device,
            )
        else:
            self.vae = base_pipeline.vae

        # Configure DiT runtime (stock vs FastCausalWanModel)
        if cfg.fast_runtime:
            self.fast_model = FastCausalWanModel(
                base_model=base_pipeline.generator.model,
                compile_blocks=cfg.compile_dit,
                fp8_mode=cfg.fp8_mode,
                local_attn_size=cfg.local_attn_size,
                sink_size=cfg.sink_size,
                attn_backend=cfg.attn_backend,
            )
            self.kv_cache = None
            self.crossattn_cache = None
        else:
            # Configure stock model window / sink
            self.fast_model = None
            base_pipeline.local_attn_size = cfg.local_attn_size
            base_pipeline.generator.model.local_attn_size = cfg.local_attn_size
            for blk in base_pipeline.generator.model.blocks:
                blk.local_attn_size = cfg.local_attn_size
                blk.self_attn.local_attn_size = cfg.local_attn_size
                blk.self_attn.sink_size = cfg.sink_size
                blk.self_attn.max_attention_size = (
                    32760 if cfg.local_attn_size == -1 else cfg.local_attn_size * self.frame_seq_length
                )
            base_pipeline.kv_cache1 = None

    def _warp_steps(self, raw_steps: List[int]) -> List[Tuple[int, float]]:
        out = []
        for s in raw_steps:
            if getattr(self.base.args, "warp_denoising_step", True):
                w = float(self._full_timesteps_cpu[1000 - int(s)].item())
            else:
                w = float(s)
            out.append((int(s), w))
        return out

    def _flow_to_x0_fast(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        orig_dtype = flow_pred.dtype
        f_flat = flow_pred.flatten(0, 1).double()
        x_flat = xt.flatten(0, 1).double()
        t_flat = timestep.flatten(0, 1).double()
        tid = torch.argmin((self._sched_timesteps_gpu.unsqueeze(0) - t_flat.unsqueeze(1)).abs(), dim=1)
        sigma = self._sched_sigmas_gpu[tid].reshape(-1, 1, 1, 1)
        x0 = (x_flat - sigma * f_flat).to(orig_dtype)
        return x0.unflatten(0, flow_pred.shape[:2])

    def _run_dit_step(
        self,
        noisy_input: torch.Tensor,
        conditional_dict: dict,
        timestep: torch.Tensor,
        current_start_frame: int,
        active_window_frames: Optional[int] = None,
        step_sink_frames: int = 0,
        commit_kv: bool = True,
    ) -> torch.Tensor:
        if self.fast_model is not None:
            flow_pred = self.fast_model.forward_inference(
                x_bcfhw=noisy_input.permute(0, 2, 1, 3, 4),
                t=timestep,
                context_list=conditional_dict["prompt_embeds"],
                kv_cache=self.kv_cache,
                crossattn_cache=self.crossattn_cache,
                current_start_frame=current_start_frame,
                active_window_frames=active_window_frames,
                step_sink_frames=step_sink_frames,
                commit_kv=commit_kv,
            ).permute(0, 2, 1, 3, 4)
            return self._flow_to_x0_fast(flow_pred, noisy_input, timestep)
        else:
            _, denoised_pred = self.base.generator(
                noisy_image_or_video=noisy_input,
                conditional_dict=conditional_dict,
                timestep=timestep,
                kv_cache=self.base.kv_cache1,
                crossattn_cache=self.base.crossattn_cache,
                current_start=current_start_frame * self.frame_seq_length,
            )
            return denoised_pred

    def _should_clean_write(self, chunk_idx: int, num_chunks: int) -> bool:
        p = self.cfg.write_policy
        if p == "full":
            return True
        if chunk_idx == num_chunks - 1:
            return False  # terminal chunk write is always lossless to skip
        if p == "skip_terminal":
            return True
        if chunk_idx < self.cfg.anchor_chunks:
            return True
        if p == "skip_late":
            return False
        if p == "periodic_late":
            # Write clean KV on even late chunks, reuse last-step KV on odd late chunks
            return ((chunk_idx - self.cfg.anchor_chunks) % 2) == 0
        raise ValueError(f"Unknown write_policy: {p}")

    @torch.no_grad()
    def inference(
        self,
        prompt: str,
        num_output_frames: int = 51,
        seed: int = 2026,
        return_latents: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], dict]:
        """Generate a video and return `(video_01 [1, T_rgb, 3, H, W], latents_or_None, metrics_dict)`."""
        device = self.device
        dtype = torch.bfloat16
        B = 1
        assert num_output_frames % self.num_frame_per_block == 0
        num_chunks = num_output_frames // self.num_frame_per_block

        # Deterministic initial noise independent of schedule/optimizations
        gen_init = torch.Generator(device=device).manual_seed(int(seed))
        noise = torch.randn(
            [B, num_output_frames, 16, 60, 104], device=device, dtype=dtype, generator=gen_init
        )

        torch.cuda.reset_peak_memory_stats(device)
        e_total_s = torch.cuda.Event(enable_timing=True)
        e_total_e = torch.cuda.Event(enable_timing=True)
        e_text_s = torch.cuda.Event(enable_timing=True)
        e_text_e = torch.cuda.Event(enable_timing=True)
        e_vae_s = torch.cuda.Event(enable_timing=True)
        e_vae_e = torch.cuda.Event(enable_timing=True)

        denoise_events = []
        write_events = []
        dit_forwards = 0
        denoise_forwards = 0
        write_forwards = 0

        e_total_s.record()

        # 1. Text encoding
        e_text_s.record()
        conditional_dict = self.base.text_encoder(text_prompts=[prompt])
        move_model_to_device_with_memory_preservation(
            self.base.text_encoder, target_device=device, preserved_memory_gb=get_cuda_free_memory_gb(device) + 5
        )
        e_text_e.record()

        # 2. Initialize / reset KV caches
        if self.fast_model is not None:
            if self.kv_cache is None:
                self.kv_cache = self.fast_model.init_kv_cache(B, dtype, device, self.frame_seq_length)
                self.crossattn_cache = self.fast_model.init_crossattn_cache()
            else:
                self.fast_model.reset_kv_cache(self.kv_cache)
                self.fast_model.reset_crossattn_cache(self.crossattn_cache)
        else:
            if self.base.kv_cache1 is None:
                self.base._initialize_kv_cache(batch_size=B, dtype=dtype, device=device)
                self.base._initialize_crossattn_cache(batch_size=B, dtype=dtype, device=device)
            else:
                for i in range(self.base.num_transformer_blocks):
                    self.base.crossattn_cache[i]["is_init"] = False
                for i in range(len(self.base.kv_cache1)):
                    self.base.kv_cache1[i]["global_end_index"] = torch.tensor([0], dtype=torch.long, device=device)
                    self.base.kv_cache1[i]["local_end_index"] = torch.tensor([0], dtype=torch.long, device=device)

        output = torch.zeros([B, num_output_frames, 16, 60, 104], device=device, dtype=dtype)
        current_start_frame = 0
        context_noise = float(getattr(self.base.args, "context_noise", 0.0))

        # 3. Autoregressive chunk rollout
        for chunk_idx in range(num_chunks):
            cur_f = self.num_frame_per_block
            noisy_input = noise[:, current_start_frame : current_start_frame + cur_f]

            is_anchor = chunk_idx < self.cfg.anchor_chunks
            step_pairs = self.warped_anchor if is_anchor else self.warped_late
            win_sched = self.cfg.step_window_anchor if is_anchor else self.cfg.step_window_late

            e_d0 = torch.cuda.Event(enable_timing=True)
            e_d1 = torch.cuda.Event(enable_timing=True)
            e_d0.record()

            n_steps = len(step_pairs)
            for s_idx, (raw_t, warped_t) in enumerate(step_pairs):
                timestep = torch.full([B, cur_f], warped_t, device=device, dtype=torch.float32)
                active_win = None
                if win_sched is not None:
                    active_win = win_sched[min(s_idx, len(win_sched) - 1)]

                # Commit KV on last step if clean write will be skipped; otherwise temporary views need not commit
                is_last_step = (s_idx == n_steps - 1)
                denoised_pred = self._run_dit_step(
                    noisy_input=noisy_input,
                    conditional_dict=conditional_dict,
                    timestep=timestep,
                    current_start_frame=current_start_frame,
                    active_window_frames=active_win,
                    step_sink_frames=self.cfg.step_sink_frames,
                    commit_kv=is_last_step,
                )
                dit_forwards += 1
                denoise_forwards += 1

                if not is_last_step:
                    next_raw_t, next_warped_t = step_pairs[s_idx + 1]
                    # Deterministic per-(chunk, next_raw_t) noise so 3-step and 4-step share identical
                    # noise draws at overlapping timesteps (e.g., t=500 and t=250)!
                    step_seed = int(seed) * 100003 + chunk_idx * 1009 + next_raw_t
                    g_step = torch.Generator(device=device).manual_seed(step_seed)
                    eps = torch.randn(
                        denoised_pred.flatten(0, 1).shape,
                        device=device,
                        dtype=denoised_pred.dtype,
                        generator=g_step,
                    )
                    next_t_vec = torch.full(
                        [B * cur_f], next_warped_t, device=device, dtype=torch.float32
                    )
                    noisy_input = self.scheduler.add_noise(
                        denoised_pred.flatten(0, 1), eps, next_t_vec
                    ).unflatten(0, denoised_pred.shape[:2])

            e_d1.record()
            denoise_events.append((e_d0, e_d1))
            output[:, current_start_frame : current_start_frame + cur_f] = denoised_pred

            # Clean KV cache write pass (t=0)
            do_write = self._should_clean_write(chunk_idx, num_chunks)
            if do_write:
                e_w0 = torch.cuda.Event(enable_timing=True)
                e_w1 = torch.cuda.Event(enable_timing=True)
                e_w0.record()
                ctx_ts = torch.full([B, cur_f], context_noise, device=device, dtype=torch.float32)
                self._run_dit_step(
                    noisy_input=denoised_pred,
                    conditional_dict=conditional_dict,
                    timestep=ctx_ts,
                    current_start_frame=current_start_frame,
                    active_window_frames=None,  # always full local window for clean write
                    step_sink_frames=0,
                    commit_kv=True,
                )
                e_w1.record()
                write_events.append((e_w0, e_w1))
                dit_forwards += 1
                write_forwards += 1

            current_start_frame += cur_f

        # 4. VAE decoding
        e_vae_s.record()
        video = self.vae.decode_to_pixel(output, use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0.0, 1.0)
        e_vae_e.record()
        e_total_e.record()
        torch.cuda.synchronize()

        text_s = e_text_s.elapsed_time(e_text_e) / 1000.0
        denoise_s = sum(s.elapsed_time(e) for s, e in denoise_events) / 1000.0
        write_s = sum(s.elapsed_time(e) for s, e in write_events) / 1000.0
        vae_s = e_vae_s.elapsed_time(e_vae_e) / 1000.0
        total_s = e_total_s.elapsed_time(e_total_e) / 1000.0
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        num_rgb_frames = int(video.shape[1])

        stats = {
            "preset": self.cfg.name,
            "num_rgb_frames": num_rgb_frames,
            "dit_forwards": dit_forwards,
            "denoise_forwards": denoise_forwards,
            "write_forwards": write_forwards,
            "text_s": text_s,
            "denoise_s": denoise_s,
            "write_s": write_s,
            "dit_s": denoise_s + write_s,
            "vae_s": vae_s,
            "total_s": total_s,
            "fps": num_rgb_frames / max(total_s, 1e-6),
            "peak_mib": peak_mib,
        }
        return video, (output if return_latents else None), stats
