"""F271 post hoc check. Pass the 001_roles directory. CPU only, no model or text corpus.

Retain each opposite-order comparison's query and gallery template. Compete all
1,056 events of that template. Also vary just one role or object in the match.
The registered binary decision stays unchanged. All counts are descriptive.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

if __name__ == '__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np

TOL = 1e-9
# Source indices of the donor, recipient and object for each F271 sentence.
POSITIONS = [(1,6,4),(6,1,4)]*3 + [(1,3,5),(6,0,4)]
FORMS = ('original',)*4 + ('verbs',)*2 + ('double','passive')


def check(path,expected):
    assert sha256(path.read_bytes()).hexdigest()==expected,path


def unpack(w):
    assert w.dtype==np.uint8 and w.shape[1]==1024
    u = w.view('<f2').astype('f8')
    assert np.isfinite(u).all()
    return u


def alternatives(x):
    roles = x[:,0].reshape(-1,8)[:,POSITIONS[0]]
    assert len(np.unique(roles,axis=0))==len(roles)==1056
    for q,fields in enumerate(POSITIONS):
        assert np.array_equal(roles,x[:,q].reshape(-1,8)[:,fields])
    assert np.array_equal(roles[::2],roles[1::2][:,[1,0,2]])
    for k in range(3):
        held = np.delete(roles,k,axis=1)
        m = (held[:,None]==held[None,:]).all(-1)
        np.fill_diagonal(m,False)
        assert np.all(m.sum(1)==(7 if k==2 else 10))
        yield np.where(m)


def analyze(label,arm,packet,x,future,pools,reported):
    z = unpack(packet['keys'])-unpack(packet['text']).mean(0)
    z = (z/np.linalg.norm(z,axis=1,keepdims=True)).reshape(528,8,2,512)
    frames = z.transpose(1,0,2,3).reshape(8,1056,512)
    idx = np.arange(1056)
    offset = 0
    counts = {}
    for q,form in enumerate(FORMS):
        total = counts.setdefault(form,np.zeros(8,'i8'))
        hit = (packet['forecast'][:,q].reshape(-1,8)==future).all(-1)
        assert hit.mean()==reported['forecast']['Consequence']['exact'][q]
        total[6] += hit.sum()
        total[7] += len(idx)
        for j in range(4):
            if q//2==j//2:
                continue
            sim = frames[q] @ frames[j].T
            correct = sim[idx,idx]
            margin = correct-sim[idx,idx^1]
            assert np.all(abs(margin)>TOL)
            # Candidate at odd physical address wins a positive saved vote.
            vote = np.sign(margin)*(2*(idx%2)-1)
            address = 16*(idx//2)+2*j+(vote>0)
            for key,actual in (('votes',vote),('address',address),('opened',x.reshape(-1,8)[address])):
                expected = packet[key][:,offset:offset+2]
                np.testing.assert_array_equal(actual.reshape(expected.shape),expected)
            offset += 2
            if q%2==j%2:
                continue
            top = np.partition(sim,-2,axis=1)[:,-2:]
            assert np.all(top[:,1]-top[:,0]>TOL)
            total[0] += len(idx)
            total[1] += (margin>0).sum()
            total[2] += (sim.argmax(1)==idx).sum()
            for k,(i,r) in enumerate(pools):
                delta = correct[i]-sim[i,r]
                assert np.all(abs(delta)>TOL)
                total[3+k] += (delta>0).sum()
    assert offset==48
    for form,(n,binary,full,donor,recipient,obj,exact,spans) in counts.items():
        key = form if form in ('original','verbs') else 'bare'
        saved = reported['cases'][key]['opposite']
        published = [saved['frames'][str(q)] for q,s in enumerate(FORMS) if s==form]
        assert abs(binary/n-np.mean(published))<1e-15
        results = ((binary,n),(full,n),(donor,10*n),(recipient,10*n),(obj,7*n))
        forecast = 'n/a' if arm=='Vector' else f'{exact}/{spans}'
        print(label,arm,form,*(f'{a}/{b}' for a,b in results),forecast)


def main(folder):
    data = json.loads((folder/'verified.json').read_bytes())
    assert data==json.loads((folder/'scores.json').read_bytes())
    check(folder/'setup.json',data['setup'])
    setup = json.loads((folder/'setup.json').read_bytes())
    check(folder/'detail.npz',setup['detail'])
    print('panel map form reversal full donor-only recipient-only object-only exact-return')
    with np.load(folder/'detail.npz') as bank:
        for label in ('Familiar','New'):
            x = bank[label+'_read']
            future = bank[label+'_target_check'].reshape(-1,8)
            ids = setup['data'][label]['ids']
            assert sha256(x.tobytes()).hexdigest()==ids['source']
            repeated = np.repeat(future.reshape(528,1,2,8),8,axis=1)
            assert sha256(repeated.tobytes()).hexdigest()==ids['consequence']
            pools = list(alternatives(x))
            for arm in ('Vector','Order','Consequence'):
                path = folder/f'{label}_{arm}.npz'
                check(path,data['raw'][path.name])
                with np.load(path) as z:
                    packet = dict(z)
                analyze(label,arm,packet,x,future,pools,data['panels'][label]['arms'][arm])


if __name__=='__main__':
    assert __debug__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder)
