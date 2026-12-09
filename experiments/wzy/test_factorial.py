import unittest
from dataclasses import asdict
from run_factorial import build_wzy_presets
from accel.pipeline_accel import AcceleratedCausalPipeline
from types import SimpleNamespace
class FactorialProtocolTest(unittest.TestCase):
 def test_equivalent_balanced(self):
  p=build_wzy_presets();a=asdict(p['stacked_balanced']);b=asdict(p['sink3_hybrid']);a.pop('name');b.pop('name');self.assertEqual(a,b)
 def test_only_two_factors_vary(self):
  p=build_wzy_presets();settings=[]
  for sink in (0,3):
   for mode in ('uniform','hybrid'):
    c=p[f'sink{sink}_{mode}'];self.assertEqual(c.anchor_chunks,4);self.assertEqual(c.write_policy,'periodic_late');self.assertEqual(c.local_attn_size,12);self.assertEqual(c.attn_backend,'sdpa')
    d=asdict(c)
    for k in ('name','sink_size','denoising_steps_anchor'):d.pop(k)
    settings.append(d)
  self.assertTrue(all(x==settings[0] for x in settings))
 def test_identical_write_schedule(self):
  p=build_wzy_presets()
  for n in (17,34):
   expected=[(i<4 or (i-4)%2==0) and i!=n-1 for i in range(n)]
   for name in ('sink0_uniform','sink0_hybrid','sink3_uniform','sink3_hybrid'):
    holder=SimpleNamespace(cfg=p[name]);self.assertEqual([AcceleratedCausalPipeline._should_clean_write(holder,i,n) for i in range(n)],expected)
if __name__=='__main__':unittest.main()
