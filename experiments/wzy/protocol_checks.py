import math
from pathlib import Path

def check_rows(rows,prompts,base_seed=None):
 assert len(rows)==len(prompts)
 for i,(row,prompt) in enumerate(zip(rows,prompts)):
  assert int(row['prompt_idx'])==i
  assert row['prompt']==prompt,'Prompt differs from frozen input'
  if base_seed is not None:assert int(row['seed'])==base_seed+i

def require_finite(values):
 for v in values:
  if not math.isfinite(float(v)):raise ValueError('Nonfinite numeric result')

def require_empty_unidentified_output(path):
 if any(Path(path).iterdir()):raise RuntimeError(f'Unidentified existing output artifacts: {path}')
