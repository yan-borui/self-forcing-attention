"""Full-stack inference acceleration and quality-preservation suite for Self Forcing."""

__all__ = [
    "AccelConfig",
    "AcceleratedCausalPipeline",
    "FP8DynamicLinear",
    "FastCausalBlock",
    "FastCausalWanModel",
    "TAEHVWrapper",
    "build_presets",
]

_LAZY_MAP = {
    "FP8DynamicLinear": ("accel.fast_runtime", "FP8DynamicLinear"),
    "FastCausalBlock": ("accel.fast_runtime", "FastCausalBlock"),
    "FastCausalWanModel": ("accel.fast_runtime", "FastCausalWanModel"),
    "AccelConfig": ("accel.pipeline_accel", "AccelConfig"),
    "AcceleratedCausalPipeline": ("accel.pipeline_accel", "AcceleratedCausalPipeline"),
    "build_presets": ("accel.pipeline_accel", "build_presets"),
    "TAEHVWrapper": ("accel.taehv_wrapper", "TAEHVWrapper"),
}


def __getattr__(name: str):
    if name in _LAZY_MAP:
        mod_name, attr_name = _LAZY_MAP[name]
        import importlib
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module 'accel' has no attribute {name!r}")
