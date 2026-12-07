"""Full-stack inference acceleration and quality-preservation suite for Self Forcing."""

from accel.fast_runtime import FP8DynamicLinear, FastCausalBlock, FastCausalWanModel
from accel.pipeline_accel import AccelConfig, AcceleratedCausalPipeline, build_presets
from accel.taehv_wrapper import TAEHVWrapper

__all__ = [
    "AccelConfig",
    "AcceleratedCausalPipeline",
    "FP8DynamicLinear",
    "FastCausalBlock",
    "FastCausalWanModel",
    "TAEHVWrapper",
    "build_presets",
]
