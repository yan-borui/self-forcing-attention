import math,tempfile,unittest
from pathlib import Path
from paired_analysis import paired_effects,statistics
from protocol_checks import check_rows,require_empty_unidentified_output
class StatisticalFiniteTests(unittest.TestCase):
 def test_nan_effect_rejected(self):
  r={n:dict(prompt_idx=0,seed=2026,metric=1) for n in ('sink0_uniform','sink0_hybrid','sink3_uniform','sink3_hybrid')};r['sink3_hybrid']['metric']=float('nan')
  with self.assertRaises(ValueError):paired_effects(r,'metric')
 def test_nan_statistics_rejected(self):
  with self.assertRaises(ValueError):statistics([1,float('nan')])
 def test_wrong_prompt_rejected(self):
  with self.assertRaises(AssertionError):check_rows([dict(prompt_idx=0,prompt='wrong',seed=2026)],['frozen'],2026)
 def test_orphan_video_rejected(self):
  with tempfile.TemporaryDirectory() as folder:
   Path(folder,'partial.mp4').write_bytes(b'partial')
   with self.assertRaises(RuntimeError):require_empty_unidentified_output(folder)
if __name__=='__main__':unittest.main()
