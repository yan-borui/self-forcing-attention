import unittest
from paired_analysis import paired_effects,holm
class PairingTests(unittest.TestCase):
 def test_isolates_factors(self):
  r={name:dict(prompt_idx=0,seed=2026,metric=v) for name,v in [('sink0_uniform',1),('sink0_hybrid',3),('sink3_uniform',4),('sink3_hybrid',8)]}
  self.assertEqual(paired_effects(r,'metric'),dict(sink=4.0,hybrid=3.0,interaction=2.0))
 def test_rejects_seed_mismatch(self):
  r={name:dict(prompt_idx=0,seed=2026,metric=1) for name in ('sink0_uniform','sink0_hybrid','sink3_uniform','sink3_hybrid')};r['sink3_hybrid']['seed']=2027
  with self.assertRaises(AssertionError):paired_effects(r,'metric')
 def test_holm(self):self.assertEqual(holm([.01,.04,.03]),[.03,.06,.06])
if __name__=='__main__':unittest.main()
