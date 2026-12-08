"""Observe the decoder only in the two-prompt pilot. Leave benchmark timing untouched."""

import json
import runpy

from accel.taehv_wrapper import TAEHVWrapper


original = TAEHVWrapper.decode_to_pixel
observed = []


def checked(self, latent, use_cache=False):
    rgb = original(self, latent, use_cache=use_cache)
    low, high = rgb.aminmax()
    assert tuple(latent.shape) == (1, 51, 16, 60, 104) and self.frames_to_trim == 3
    assert tuple(rgb.shape) == (1, 201, 3, 480, 832) and -1 <= low < high <= 1
    record = dict(
        shape=list(rgb.shape),
        trim=self.frames_to_trim,
        low=float(low),
        high=float(high),
    )
    print("TAEW_CHECK", json.dumps(record), flush=True)
    observed.append(record)
    return rgb


TAEHVWrapper.decode_to_pixel = checked
runpy.run_module("accel.run_batch", run_name="__main__")
assert len(observed) == 2
