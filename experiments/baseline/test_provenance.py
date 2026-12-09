import tempfile, unittest
from pathlib import Path
from provenance import file_hash, signature, validate_detail_count
class ProvenanceRegression(unittest.TestCase):
 def test_changed_checkpoint_same_size_invalidates_resume(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'model';p.write_bytes(b'old');before=signature({'checkpoint':file_hash(p)})
   p.write_bytes(b'new');self.assertNotEqual(before,signature({'checkpoint':file_hash(p)}))
 def test_custom_result_is_not_standard_result(self):
  self.assertNotEqual(signature({'mode':'custom_input','videos':['a']}),signature({'mode':'vbench_standard','videos':['a']}))
 def test_changed_video_invalidates_cached_evaluation(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'video';p.write_bytes(b'old');before=signature({'video':file_hash(p)})
   p.write_bytes(b'new');self.assertNotEqual(before,signature({'video':file_hash(p)}))
 def test_official_color_filter_allows_unscored_videos(self):
  validate_detail_count('color',5,3)
  with self.assertRaises(AssertionError):validate_detail_count('subject_consistency',5,3)
 def test_no_scored_videos_never_pass(self):
  with self.assertRaises(AssertionError):validate_detail_count('color',5,0)
if __name__=='__main__':unittest.main()
