"""Replay the decisions in F381 and export the first 512 open records to a standalone guide."""
import base64
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from site_core import checked,experiment,layout,read,require

HERE = Path(__file__).resolve().parent
F381 = '9ff5111ec27e0d6d4906a3668a72fe09b048b5ef13e6dc137cae6ffd495fc635'
F387 = 'b12e4eec14762abeaa899e4a4b0f13eecfbc78eb48c4ab51dfd290475c551dd8'
F393 = 'a7fc3748ea664293a91122e583104b3c9c50023bfa18382f2a30aa76f6f589b2'
F397 = 'c2edccf7f5243513cf2bdc95c8281a0c710d6c93ed8bd281be1e7845fef0e80b'
F398 = '98690ba8380abede21e5792e9e1a8a552dfa1f17b1f1db34b467a6415db85873'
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


def repairs(folder,scores,config,saved,source):
    """Recount every F387 condition and verify the frozen query/answer pairs."""
    require(config['f381']==F381,'Changed routing run')
    q = saved['n']
    ground = np.split(source.reshape(-1,8,16),2,axis=2)[1]
    targets = np.tile(np.arange(8),(len(ground),1))
    data = dict(totals=scores['rows'],gates=scores['checks'],outcome=scores['decision'])
    with np.load(checked(folder/'results.npz',scores['readout'])) as z:
        base = saved['arms']['Three']
        expected = np.frombuffer(base64.b64decode(base['words']),dtype='<u2').reshape(q,8,16)[:,:,8:]
        paths = np.frombuffer(base64.b64decode(base['1']['paths']),dtype='u1').reshape(q,8,3)[:,:,-1]
        np.testing.assert_array_equal(z['address'][:q],paths)
        np.testing.assert_array_equal(z['UnchangedDirect'][:q],expected)
        np.testing.assert_array_equal(z['Unchanged'][:q],expected[np.arange(q)[:,None],paths])
        for key,measures in scores['rows'].items():
            routed = key in ('Side','Self','Unchanged')
            loc = z['address'] if routed else targets
            pred = z[key]
            baseline = z['Unchanged' if routed else 'UnchangedDirect']
            found = loc==targets
            identifiers = pred==ground
            exact = identifiers.all(-1)
            before = (baseline==ground).all(-1)
            counts = dict(found=found,exact=exact,joint=found&exact,ids=identifiers,
                          gained=exact&~before,lost=before&~exact,
                          joint_gain=found&exact&~before,joint_loss=found&before&~exact)
            for name,field in counts.items():
                require(int(field.sum())==measures[name],f'{key} {name} differs')
            if key in ('Self','Side','SelfDirect','SideDirect'):
                data[key] = packed(pred[:q])
    return data


def objectives(folder,report,config,used,source):
    """Check full and partial recovery, direct geometry and every displayed label."""
    require(config['f387']==F387,'Different correction baseline')
    require(config['f381']==F381,'Different routing baseline')
    n = used['n']
    truth = source.reshape(-1,8,16)[:,:,8:]
    loc = np.tile(np.arange(8),(len(source),1))
    chosen = base64.b64decode(used['arms']['Three']['1']['paths'])
    data = dict(points=report['rows'],angles=report['alignment'],bands=report['paired'],mode=report['decision'])
    with np.load(checked(folder/'results.npz',report['readout'])) as z, \
         np.load(checked(folder/'geometry.npz',report['geometry'])) as geom:
        np.testing.assert_array_equal(z['address'][:n],np.frombuffer(chosen,'u1').reshape(n,8,3)[:,:,-1])
        for arm in ('Unchanged','Text','Latent','Wrong','Blend'):
            for ending,address in [('',z['address']),('Direct',loc)]:
                token = arm+ending
                match = truth==z[token]
                same = match.all(2)
                found = address==loc
                for key,rows in dict(found=found,exact=same,joint=found&same,ids=match).items():
                    require(int(rows.sum())==report['rows'][token][key],f'{token} {key} inconsistent')
                if arm=='Blend':
                    require(packed(z[token][:n])==used['fix']['Side'+ending],'Original Blend changed')
            values = geom[arm]
            sim = values[...,3:]/np.sqrt(values[...,1:3]*values[...,0,None])
            answer,quote = sim.mean((0,1,2))
            expected = report['alignment'][arm]
            require(abs(answer-expected['answer'])<1e-11 and abs(quote-expected['sibling'])<1e-11,
                    'Answer or sibling cosine differs')
            require(abs(answer-quote-expected['margin'])<1e-11,'Angle separation differs')
            data[arm] = dict(words=packed(z[arm+'Direct'][:n]),
                             angle=packed(sim[:n].mean(axis=2).astype('<f4')))
    return data


def lengths(folder,report,config,saved,source):
    """Keep F397's readout measurements separate from the unnormalized F393 examples."""
    require(config['f393']==F393 and config['f381']==F381,'Different readout checkpoints')
    require(config['steps']==dict(Text=16384,Blend=16384,Wrong=16384,Latent=4000),'Unexpected stop')
    truth = source.reshape(-1,8,16)[:,:,8:]
    target = np.arange(8)
    with np.load(checked(folder/'results.npz',report['readout'])) as z, \
         np.load(checked(folder/'geometry.npz',report['geometry'])) as gram:
        for k in ('Unchanged','Text','Latent','Blend','Wrong','Amplified'):
            if k!='Amplified':
                require(saved['objective']['points'][k]==report['rows'][k],'Changed starting result')
            for key in (k,k+'Unit'):
                matches = z[key]==truth
                whole = matches.all(2)&(z['address']==target)
                require(matches.sum()==report['rows'][key]['ids'] and whole.sum()==report['rows'][key]['joint'],
                        'Changed answer accuracy')
            raw,unit,dot = np.moveaxis(gram[k],-1,0)
            require(np.max(abs(1-np.sqrt(unit)))<.001 and (dot/np.sqrt(raw*unit)).mean()>.99999,
                    'Malformed scale control')
            require(abs(np.sqrt(raw).mean()-report['stats'][k]['raw'])<1e-9,'Wrong mean length')
    return dict(rows=report['rows'],norms=report['stats'])


def build(root,base,scores,cfg,repair=None,ablation=None,scale=None,twin=None):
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
    rows = dict(scores['rows'])
    def record(name):
        folder,report = (twin[0],twin[1]) if name.startswith('Hybrid') else (base,scores)
        return np.load(checked(folder/name,report['raw'][name]))
    def recount(key,loc,ans):
        found = loc==target
        exact = np.all(ans==truth,axis=-1)
        reference = rows[key]
        for label,panel in [('found',found),('joint',exact&found),('exact',exact),('ids',ans==truth)]:
            require(int(panel.sum())==reference[label],f'{key} {label} differs')
    arms = {}
    if twin is not None:
        require(twin[2]['f381']==F381 and twin[2]['draws']==cfg['draws'],'Changed twin comparison')
        require(twin[1]['bytes']==n*192,'Unexpected storage')
        for k in ('Three','ThreeBeam','ThreeFull','ThreeOracle'):
            require(twin[1]['rows'][k]==rows[k],'Changed earlier result')
        for k,v in twin[1]['rows'].items():
            if k.startswith('Hybrid'):
                rows[k] = v
    for name in (('Three','Hybrid','Control') if twin else ('Three','Control')):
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
    result = dict(n=SHOW,total=n,arms=arms,rows=rows,pieces=pieces,
                truth=packed(ids[:SHOW].astype('<u2')),huff=scores['bytes']['Huffman']/n)
    if repair is not None:
        result['fix'] = repairs(*repair,result,ids)
        if ablation is not None:
            result['objective'] = objectives(*ablation,result,ids)
            if scale is not None:
                result['length'] = lengths(*scale,result,ids)
    return result


def page(records):
    label = 'F381 + F387 · Reading one branch' if 'fix' in records else 'F381 · Reading one branch'
    if 'objective' in records:
        label = 'Reading one branch · F381, F387, F393'
    if 'length' in records:
        label = 'Reading one branch · F381, F387, F393, F397, F398'
    return layout('Can one path find the missing words?',label,
                  (HERE/'traverse.html').read_text(),records,
                  (HERE/'traverse.js').read_text())


if __name__=='__main__':
    source = Path(sys.argv[1])
    extra = None if '--routing-only' in sys.argv else experiment(source,387,'sidecue',F387)
    ablation = None if extra is None or '--skip-loss' in sys.argv else experiment(source,393,'repairloss',F393)
    followups = ablation is not None and '--skip-followups' not in sys.argv
    scale = experiment(source,397,'unitread',F397) if followups else None
    twin = experiment(source,398,'twinroots',F398) if followups else None
    records = build(source,*experiment(source,381,'traverse',F381),extra,ablation,scale,twin)
    Path(sys.argv[2]).write_text(page(records),encoding='utf-8')
