"""F193. Transfer and combine fixed word changes inside an Ordered message."""
from pathlib import Path
import sys
import numpy as np
import torch

from crossed_graph import digest, write
import latent_message as sender
import latent_recipient as recipient
import search_routes as audit

SPEC = audit.HERE.parent/'tasks/00181-latent-edits.json'
# The adjective is bit 0 and the noun bit 1.
PHRASES = ('big cat.', 'red cat.', 'big dog.', 'red dog.')
N = 1024


def words(text):
    if isinstance(text,str):
        text = [text]
    assert all(len(w)==8 for w in text) and N%len(text)==0
    return np.frombuffer(''.join(text).encode()*int(N/len(text)),dtype='u1').reshape(N,8)


def contrast(first="big"):
    for adj in (first,'red'):
        yield words([adj+' '+noun+'.' for noun in ('car','box','hat','bed')])
    for noun in ('cat','dog'):
        yield words([adj+' '+noun+'.' for adj in ('wet','sad','fat','old')])


def scores(pred,target):
    eq = pred==target
    assert eq.shape==(4,N,8)
    full = eq.all(-1)
    return dict(exact=float(full.mean()), by_source=full.mean(1).tolist(),
                adj=float(eq[:,:,:3].all(-1).mean()), noun=float(eq[:,:,4:7].all(-1).mean()),
                punctuation=float(eq[:,:,[3,7]].all(-1).mean()))


def decision(r):
    a,b,c = [r[str(i)]['edit'] for i in (1,2,3)]
    checks = [a['exact']>=.75,b['exact']>=.75,c['exact']>=.60,
              c['exact']-max(r['3'][k]['exact'] for k in ('sham','perm'))>=.4,
              a['noun']>=.90,b['adj']>=.90]
    passed = min(r['direct']['by_source'])>=.75
    status = 'inconclusive' if not passed else ('success' if all(checks) else 'negative')
    return dict(checks=checks,decision=status)


def offsets(delta,mask):
    return torch.stack([sum((1-2*((i>>j)&1))*delta[j] for j in range(2) if mask&(1<<j))
                        for i in range(4)])[:,None,:]


@torch.no_grad()
def main(mode,out,cache,archive,prior,trained, *, first="big", spec_path=SPEC, driver=__file__):
    phrases = (first+" cat.", "red cat.", first+" dog.", "red dog.")
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    torch.use_deterministic_algorithms(True)
    assert digest(spec_path.with_suffix('.md'))==audit.load(spec_path)['plan_sha256']
    info,_ = sender.bind(cache,archive)
    info.update(spec_sha256=digest(spec_path),driver=digest(Path(driver)), shared=digest(Path(__file__)),
                recipient=digest(Path(recipient.__file__)),inputs=[])
    for root in (prior,trained):
        r = audit.load(root/'verified.json')
        assert r['decision']=='success' and r['results']['Ordered']['weights']==digest(root/'Ordered.pt')
        info['inputs'].append(digest(root/'verified.json'))
    src = audit.frozen(archive,sender.SEED)
    enc,state = sender.load(prior/'Ordered.pt')
    enc.requires_grad_(False)
    m = recipient.init()
    m.load_state_dict(torch.load(trained/'Ordered.pt',weights_only=True,map_location='cpu')['weights'])
    m = m.requires_grad_(False).cuda().eval()
    def prefix(name,row):
        raw = np.fromfile(cache/(name+'.bin'),dtype='u1',count=128*N,offset=row*8192)
        return raw.reshape(N,128)[:,:120]
    train,valid,test = prefix('train',256),prefix('validation',2),prefix('report',352)
    # F146 partitions complete source texts. Withhold the four pairings from estimation.
    assert not set(phrases).intersection(bytes(b).decode() for x in contrast(first) for b in x)
    def encode(prefix,suffix):
        tokens = torch.from_numpy(np.concatenate([prefix,suffix],axis=1)).cuda()
        h = torch.cat([sender.codec.lower(src,x)[:,-8:] for x in tokens.split(64)])
        z = enc.encode((h-state['mu'])/state['scale'])
        assert z.shape==(N,256) and z.isfinite().all()
        return z
    a,b,c,d = [encode(train,x) for x in contrast(first)]
    delta = torch.stack(((b-a).mean(0),(d-c).mean(0)))
    perm = delta[:,np.random.default_rng(193).permutation(256)]
    norm = float(abs(delta.norm(dim=1)-perm.norm(dim=1)).max())
    gold = np.stack([words(p) for p in phrases])
    def read(z):
        logits = torch.stack([m(x) for x in z])
        assert logits.isfinite().all()
        return logits.argmax(-1).byte().cpu().numpy()
    out.mkdir(exist_ok=True,parents=True)
    gate = out/'setup.json'
    if mode=='preflight':
        val = torch.stack([encode(valid,x) for x in gold])
        direct = scores(read(val),gold)
        isolation = max(float((m(x)-m(x.roll(1,0)).roll(-1,0)).abs().max()) for x in val)
        print('direct',direct,'isolation',isolation,'norm',norm)
        spec = audit.load(spec_path)
        tests = spec['input']+spec['control']+spec['measurement']
        obs = [(0,3),(min(direct['by_source']),4),(isolation,4),(norm,2)]
        write(gate,dict(info,validation=direct,observations=[
            dict(metric=g['metric'],group=g['group'],value=float(v),count=n)
            for g,(v,n) in zip(tests,obs,strict=True)]))
        return
    assert mode in ('run','verify') and all(audit.load(gate)[k]==v for k,v in info.items())
    msg = torch.stack([encode(test,x) for x in gold])
    base = read(msg)
    results = dict(direct=scores(base,gold))
    data = dict(gold=gold,direct=base,delta=delta.cpu().numpy(),messages=msg.cpu().numpy())
    for mask in (1,2,3):
        target = gold[np.arange(4)^mask]
        rows = dict(sham=base,edit=read(msg+offsets(delta,mask)),perm=read(msg+offsets(perm,mask)))
        results[str(mask)] = {k:scores(v,target) for k,v in rows.items()}
        for k,v in rows.items():
            data[k+str(mask)] = v
        print(mask,results[str(mask)])
    path = out/'phrases.npz'
    if mode=='run':
        np.savez(path,**data)
    with np.load(path) as saved:
        for k,v in data.items():
            np.testing.assert_array_equal(v,saved[k])
    obj = dict(setup=digest(gate),rows=digest(path),results=results,**decision(results))
    if mode=='verify':
        assert obj==audit.load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),obj)
    print(mode,results['direct'],obj['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
