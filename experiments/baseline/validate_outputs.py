import argparse, av, json
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('directory');ap.add_argument('--count',type=int,required=True);ap.add_argument('--frames',type=int,required=True);a=ap.parse_args()
files=sorted(Path(a.directory).glob('*.mp4'))
assert len(files)==a.count,(len(files),a.count)
for p in files:
 with av.open(str(p)) as c:
  assert float(c.streams.video[0].average_rate)==16
  count=0
  for f in c.decode(video=0):
   assert (f.width,f.height)==(832,480)
   count+=1
  assert count==a.frames,(str(p),count)
print(json.dumps(dict(directory=a.directory,videos=len(files),frames=a.frames,width=832,height=480,fps=16,status='PASS')))
