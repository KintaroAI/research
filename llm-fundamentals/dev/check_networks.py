"""Check F00042 on CPU by unpacking one full model for each sample."""
import sys
import torch
import numpy as np
import json
import math
from pathlib import Path
import torch.nn.functional as F
import small_networks as f
torch.set_num_threads(2)
out=Path(sys.argv[1])
d=json.loads((out/'summary.json').read_text())
train,test,_=f.text.corpora()
p={k:f.samples(test[k]) for k in 'SG'}
table=f.dispatch()
t=np.random.default_rng(19731)
for n in f.SIZES:
 arc=np.load(out/f'{n}.npz')
 print(n,d['arms'][str(n)]['age']['G1'])
 print(d['arms'][str(n)]['checks'])
 for tag in ('S4','G4'):
  state=torch.load(out/f'{n}-{tag}.pt',map_location='cpu',weights_only=True)
  assert torch.equal(state['steps'],torch.from_numpy(arc[tag+'-steps']))
  for k in 'SG':
   if k=='G' and tag=='S4':continue
   data=p[k]
   ids=f.assign(data,table,n)
   pick=t.choice(np.arange(len(data)),800,replace=False)
   scores=arc[tag+'-'+k]
   assert float(scores.mean())==d['arms'][str(n)]['checks'][tag][k]
   x=F.one_hot(torch.from_numpy(data[pick,:8]),num_classes=27).view(-1,216).float()
   result=[]
   for xx,ii,yy in zip(x,ids[pick],data[pick,-1]):
    w1,b1,w2,b2=state['weights'][ii].split((3456,16,432,27))
    logits=F.linear(F.gelu(F.linear(xx,w1.reshape(16,216),b1)),w2.reshape(27,16),b2)
    result.append(-logits.log_softmax(-1)[yy].item()/math.log(2))
   assert np.max(np.abs(np.array(result)-scores[pick]))<.0002
   print(tag,k,max(abs(np.array(result)-scores[pick])))
  if tag=='G4':
   sids=f.assign(p['S'],table,n)
   hist=arc['counts-G'][sids]>0
   delta=arc['G4-S']-arc['S4-S']
   assert (delta[~hist]==0).all()
   print('untrained saved',int((~hist).sum()),'changed',int((delta!=0).sum()),'trained change',delta[hist].mean())
 print('OK')
