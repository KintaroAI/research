"""Recount F197 without importing torch, the driver or its scorer."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

p,cache=map(Path,sys.argv[1:])
r=json.loads((p/'verified.json').read_text())
assert r==json.loads((p/'scores.json').read_text())
for k,f in [('raw','Raw.pt'),('restored','Restored.pt'),('setup','setup.json'),('rows','readouts.npz')]:
    assert hashlib.sha256((p/f).read_bytes()).hexdigest()==r[k]
x=np.fromfile(cache/'report.bin','u1',count=131072,offset=368*8192).reshape(1024,128)
print('Parameters and traces',r['parameters'],r['trace'])
cases=['natural','big cat.','red cat.','big dog.','red dog.','new cat.','new dog.']
columns=['Raw','RawOnRestored','RestoredOnRaw','Restored','Recipient']
print('Phrase, then complete counts and slot 3 and 5 errors',columns)
with np.load(p/'readouts.npz') as data:
    for i,w in enumerate(cases):
        target=x[:,-8:] if not i else np.frombuffer(w.encode()*1024,'u1').reshape(1024,8)
        assert np.array_equal(target,data[f'{i}_gold'])
        result=r['results'][w]
        print(w,end=' ')
        for k in columns:
            y=data[f'{i}_{k}']
            eq=y==target
            count=sum(bytes(a)==bytes(b) for a,b in zip(y,target))
            assert count==result[k]['complete'] and count/1024==result[k]['exact']
            assert eq.sum()/8192==result[k]['byte']
            err=[1024-int(eq[:,j].sum()) for j in range(8)]
            assert err==result[k]['slot_errors']
            print(f"{count}/{err[2]}/{err[4]} ({100*eq.sum()/8192:.2f}%)",end=' ')
        print()
print('Verified',r['decision'],r['minimum'],r['gains'])
