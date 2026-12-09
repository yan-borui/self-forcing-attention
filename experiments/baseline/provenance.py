import hashlib,json
from pathlib import Path

def file_hash(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(16*1024*1024),b''):h.update(block)
 return h.hexdigest()

def signature(value):
 return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def validate_detail_count(dimension, input_count, scored_count):
 if dimension == 'color':
  assert 0 < scored_count <= input_count, (dimension,scored_count,input_count)
 else:
  assert scored_count == input_count and input_count > 0, (dimension,scored_count,input_count)
