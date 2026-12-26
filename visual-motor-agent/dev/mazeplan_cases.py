"""Read saved trial counts and identify the final loops, using the run archive."""
import json,sys
from pathlib import Path
import numpy as np
p=Path(sys.argv[1])
d=json.loads((p/'summary.json').read_text())
for k,s in d['scores'].items():
 print(k,*[s[h] for h in ('solved','shortest','wall','forecasts','predicted_clicks','realized_clicks')])
 with np.load(p/(k+'.npz')) as z:
  hit=z['hit'];a=z['actions'];cells=z['after'][:,:,0]
  print('timeouts',[(int(i+1),''.join('UDLRC'[x] for x in a[i,-12:]),len(set(cells[i,-12:]))) for i in np.where(hit==0)[0]][:12])
  flips=(cells[:,2:]==cells[:,:-2])&(cells[:,2:]!=cells[:,1:-1])&(a[:,2:]>=0)
  print('reversals after first step',flips.sum(),'timeouts with 12 alternating',np.count_nonzero((hit==0)&flips[:,-10:].all(1)))
  if k==d['arms'][0]:
   prev=hit
  else:print('gains',np.where((hit>0)&(prev==0))[0]+1,'losses',np.where((hit==0)&(prev>0))[0]+1)
