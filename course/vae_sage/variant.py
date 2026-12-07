"""Decoder and attention variants for the frozen four-step Self Forcing entry."""

import os
import runpy
from importlib.metadata import version
from pathlib import Path

import torch
from taehv import MemBlock, TAEHV


class _WindowedDecoder(TAEHV):
    """Run the Wan 2.1 decoder in windows, carrying each causal layer's input."""

    def __init__(self, checkpoint):
        super().__init__(checkpoint_path=str(checkpoint))
        del self.encoder
        self.memory = {}

    def clear_cache(self):
        self.memory.clear()

    def forward(self, latent):
        self.clear_cache()
        n = latent.shape[0]
        outputs = []
        # A 204-frame upsample in one allocation would exceed the 4090 budget.
        for window in latent.split(4, dim=1):
            x = window.flatten(0, 1)
            for i, layer in enumerate(self.decoder):
                if isinstance(layer, MemBlock):
                    sequence = x.reshape(n, -1, *x.shape[1:])
                    prev = self.memory.get(i)
                    if prev is None:
                        prev = torch.zeros_like(sequence[:, :1])
                    past = torch.cat((prev, sequence[:, :-1]), 1)
                    self.memory[i] = sequence[:, -1:].clone()
                    x = layer(x, past.flatten(0, 1))
                else:
                    x = layer(x)
            outputs.append(
                self.postprocess_output_frames(x.reshape(n, -1, *x.shape[1:]))
            )
        self.clear_cache()
        # Only the first three outputs of the entire stream are padding.
        return torch.cat(outputs, dim=1)[:, self.frames_to_trim :]


class TAEW2_1Wrapper(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.model = _WindowedDecoder(checkpoint).eval().requires_grad_(False)

    def decode_to_pixel(self, output, use_cache=False):
        if use_cache:
            raise ValueError("Only self-contained clips are supported")
        if output.ndim != 5 or output.size(2) != 16:
            raise ValueError(f"Expected NTCHW diffusion latents, got {output.shape}")
        # TAEW consumes normalized diffusion latents directly. Wan's internal
        # NCTHW conversion and latent mean/std are specific to the native VAE.
        rgb = self.model(output)
        n, t, _, h, w = output.shape
        if rgb.shape != (n, 4 * t - 3, 3, h * 8, w * 8):
            raise ValueError(f"Unexpected TAEW video shape: {rgb.shape}")
        return rgb.float().mul_(2).sub_(1)


def sage2_attention():
    import sageattention
    from sageattention import sageattn_qk_int8_pv_fp8_cuda
    from sageattention.core import SM89_ENABLED

    if (
        version("sageattention") != "2.2.0"
        or not SM89_ENABLED
        or torch.cuda.get_device_capability() != (8, 9)
    ):
        raise RuntimeError("Expected the compiled SageAttention 2.2.0 SM89 backend")
    print(
        "SageAttention 2.2.0 SM89, INT8 QK, FP8 PV, per_thread, fp32+fp16",
        sageattention.__file__,
        flush=True,
    )

    def attend(q, k, v):
        # In v2.2.0 the per-thread quantizer subtracts km into a new tensor.
        return sageattn_qk_int8_pv_fp8_cuda(
            q,
            k,
            v,
            tensor_layout="NHD",
            is_causal=False,
            smooth_k=True,
            qk_quant_gran="per_thread",
            pv_accum_dtype="fp32+fp16",
            smooth_v=False,
        )

    return attend


def main():
    import pipeline
    from pipeline.causal_inference import SAGE_ROLES

    class StudyPipeline(pipeline.CausalInferencePipeline):
        def __init__(self, *args, attention_policy, **kwargs):
            use_v2 = os.environ["ATTENTION_IMPL"] == "sage2"
            super().__init__(
                *args,
                attention_policy="native" if use_v2 else attention_policy,
                **kwargs,
            )
            if use_v2:
                self.sage_attention = sage2_attention()
                self.attention_policy = attention_policy
                self.sage_roles = SAGE_ROLES[attention_policy]
            if os.environ["DECODER"] == "taew2_1":
                # Keep the frozen entry's RNG state and replace the CPU model
                # before the original device placement and timed region.
                with torch.random.fork_rng(devices=[]):
                    self.vae = TAEW2_1Wrapper(Path(os.environ["TAEW_WEIGHTS"]))

    # Process-local binding. Keep the archived entry and its dependencies unchanged.
    pipeline.CausalInferencePipeline = StudyPipeline
    runpy.run_path("inference_payload.py", run_name="__main__")


if __name__ == "__main__":
    main()
