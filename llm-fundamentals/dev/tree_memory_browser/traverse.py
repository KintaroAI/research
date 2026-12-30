"""Replay the decisions in F381 and export the first 512 open records to a standalone guide."""
import base64
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from site_core import checked,experiment,layout,read,require

HERE = Path(__file__).resolve().parent
F381 = '9ff5111ec27e0d6d4906a3668a72fe09b048b5ef13e6dc137cae6ffd495fc635'
SHOW = 512


def packed(x):
    return base64.b64encode(np.ascontiguousarray(x)).decode('ascii')


def follow(matrix,width):
    scores = matrix.reshape(-1,7,2)
    rows = np.arange(len(scores))[:,None]
    addresses = np.zeros_like(rows)
    logp = np.zeros_like(rows,dtype='f8')
    chosen,opened = [],[]
    for step in range(3):
        j = (2**step-1)+addresses
        opened.append(scores[rows,j])
        z = opened[-1].astype('f8')
        value = z+(logp-np.logaddexp(z[:,:,0],z[:,:,1]))[:,:,None]
        value = value.reshape(len(scores),-1)
        candidates = np.stack((2*addresses,2*addresses+1),axis=2).reshape(len(scores),-1)
        k = 1 if step==2 else width
        order = np.sort(np.argsort(-value,axis=1,kind='stable')[:,:k],axis=1)
        addresses = candidates[rows,order]
        logp = value[rows,order]
        chosen.append(addresses)
    paths = np.concatenate(chosen,axis=1).reshape(*matrix.shape[:2],-1)
    visited = np.concatenate(opened,axis=1).reshape(*matrix.shape[:2],-1,2)
    return paths,visited


def build(root,base,scores,cfg):
    corpus,_,meta = experiment(root,257,'corpus',cfg['f257'])
    pieces = read(checked(corpus/'pieces.json',meta['artifacts']['pieces.json']))
    panel,_,source = experiment(root,348,'gap',cfg['f348'])
    witness = read(checked(panel/'source.json',source['source']))
    with np.load(checked(panel/'panel.npz',witness['panels']['source'])) as z:
        ids = z['windows'][z['arrival'].ravel()[512:],:128].astype('i8')
    require(sha256(np.ascontiguousarray(ids)).hexdigest()==cfg['draws']['report'],'Changed stories')
    n = len(ids)
    require(n==8192 and scores['queries']==n*8,'Wrong sample')
    truth = ids.reshape(n,8,16)[:,:,8:]
    target = np.arange(8)
    def record(name):
        return np.load(checked(base/name,scores['raw'][name]))
    def recount(key,loc,ans):
        found = loc==target
        exact = np.all(ans==truth,axis=-1)
        reference = scores['rows'][key]
        for label,panel in [('found',found),('joint',exact&found),('exact',exact),('ids',ans==truth)]:
            require(int(panel.sum())==reference[label],f'{key} {label} differs')
    arms = {}
    for name in ('Three','Control'):
        with record(name+'-audit.npz') as z:
            decoded = z['pred'].reshape(n,8,16)
        recount(name+'Oracle',np.tile(target,(n,1)),decoded[:,:,8:])
        obj = dict(words=packed(decoded[:SHOW].astype('<u2')))
        with record(name+'.npz') as z:
            for width in (1,2):
                paths,visited = follow(z['matrix'],width)
                loc = paths[:,:,-1]
                ans = decoded[np.arange(n)[:,None],loc,8:]
                np.testing.assert_array_equal(loc,z[f'address{width}'])
                np.testing.assert_array_equal(visited,z[f'log{width}'])
                np.testing.assert_array_equal(ans,z[f'answer{width}'])
                recount(name+('Beam' if width==2 else ''),loc,ans)
                # 0 to 1, in ten-thousandths, for the left branch at each visited parent.
                z0,z1 = np.moveaxis(visited[:SHOW].astype('f8'),-1,0)
                left = np.rint(10000/(1+np.exp(z1-z0))).astype('<u2')
                obj[str(width)] = dict(paths=packed(paths[:SHOW].astype('u1')),left=packed(left))
        arms[name] = obj
    return dict(n=SHOW,total=n,arms=arms,rows=scores['rows'],pieces=pieces,
                truth=packed(ids[:SHOW].astype('<u2')),huff=scores['bytes']['Huffman']/n)


def page(records):
    return layout('Can one path find the missing words?','F381 · A cue inside one story',
                  (HERE/'traverse.html').read_text(),records,
                  (HERE/'traverse.js').read_text())


if __name__=='__main__':
    source = Path(sys.argv[1])
    records = build(source,*experiment(source,381,'traverse',F381))
    Path(sys.argv[2]).write_text(page(records),encoding='utf-8')
