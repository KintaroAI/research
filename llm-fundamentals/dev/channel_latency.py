"""F171. Matched batch-one CUDA graphs for prefix and cached next-byte latency."""
import math
from pathlib import Path
from statistics import median
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import channel_kv
import channel_transfer as transfer
from crossed_graph import digest, write
from normalized_cost import device

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00159-channel-latency.json'
ORDER = ['Dense2048','Cycle2048','Fixed2048','Butterfly2048','Dense512','Cycle256x2048','Layer256x2048']
OPS = ('prefill', 'decode')
REPLAYS = 32
read = transfer.read


def identity(paths):
    out, cache, full, compact, familiar, groups, last = paths
    assert digest(SPEC.with_suffix('.md')) == read(SPEC)['plan_sha256']
    reference = read(last/'verified.json')
    assert reference['setup'] == digest(last/'setup.json')
    info = read(last/'setup.json')
    transfer.admitted((last,cache,full,compact,familiar,groups),info)
    assert digest(cache/'manifest.json') == read(full/'verified.json')['manifest']
    valid = cache/'validation.bin'
    assert digest(valid) == read(cache/'manifest.json')['validation']['sha']
    slots = dict(transfer.records((last,cache,full,compact,familiar,groups)))
    fingerprints = {}
    for label in ORDER:
        name = label+'-1461'
        arm, width, file, fingerprint = slots[name]
        assert reference['fits'][name]['sha'] == digest(file) == fingerprint
        fingerprints[label] = fingerprint
    return dict(spec_sha256=digest(SPEC), driver=digest(Path(__file__)),
                cache=digest(Path(channel_kv.__file__)), inputs=digest(valid),
                prior=digest(last/'verified.json'), checkpoints=fingerprints,
                device=info['device'], torch=torch.__version__), slots


def rows(cache):
    x = torch.from_file(str(cache/'validation.bin'), shared=False, size=1024, dtype=torch.uint8)
    return x.reshape(2,512).long().cuda()


def load_model(slot):
    arm, width, file, fingerprint = slot
    assert digest(file) == fingerprint
    if width == 512:
        model = transfer.channel_budget.Dense(512)
    elif arm in transfer.channel_groups.ARMS:
        model = transfer.channel_groups.Reader(arm,width)
    else:
        model = transfer.channel_model.Reader(arm,width)
    model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True),strict=True)
    return model.eval().cuda()


def probabilities(logits):
    assert logits.shape == (1,256) and torch.isfinite(logits).all()
    return logits.double().softmax(-1)


def reference(model, x):
    # The model has not yet been packed or changed. Use ordinary AMP.
    return [[probabilities(model(row[None,:t],last=True)) for t in (511,512)] for row in x]


class Runner:
    def __init__(self, model, x):
        self.kv = channel_kv.Cache(model)
        self.buf = x[:1].clone()
        self.graphs, self.output = {}, {}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                self.eager()
            for name,fn,tok in self.methods():
                self.graphs[name] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graphs[name],stream=stream):
                    self.output[name] = fn(tok)
                self.graphs[name].replay()
        torch.cuda.current_stream().wait_stream(stream)

    def methods(self):
        return [('prefill',self.kv.prefill,self.buf[:,:511]),
                ('decode',self.kv.decode,self.buf[:,511:])]

    def eager(self):
        return [fn(tok) for _,fn,tok in self.methods()]

    def prefix(self):
        return [t[:,:,:511].clone() for t in (*self.kv.keys,*self.kv.values)]

    def qualify(self, width, x, original):
        cache = [*self.kv.keys,*self.kv.values]
        assert len(self.kv.keys) == len(self.kv.values) == 4
        assert all(t.shape == (1,width//64,512,64) and t.dtype == torch.bfloat16 for t in cache)
        size = sum(t.numel()*t.element_size() for t in cache)
        assert size == 2*4*512*width*2
        errors, tv, captured, response, ablated = [],[],[],[],[]
        for i,row in enumerate(x):
            self.buf.copy_(row[None])
            eager = [probabilities(v) for v in self.eager()]
            # Start with poisoned slots to detect missing or stale cache writes.
            for t in cache:
                t.fill_(math.nan)
            self.graphs['prefill'].replay()
            prefix = self.prefix()
            assert all(torch.isfinite(t).all() for t in prefix)
            self.graphs['decode'].replay()
            assert all(torch.equal(a,b) for a,b in zip(prefix,self.prefix(),strict=True))
            assert all(torch.isfinite(t).all() for t in cache)
            prob = [probabilities(self.output[op]) for op in OPS]
            for a,b,c in zip(original[i], eager, prob, strict=True):
                errors.append(float((a-c).abs().max()))
                tv.append(float((a-c).abs().sum()/2))
                captured.append(float((b-c).abs().max()))
            for t in self.kv.values:
                t[:,:,:511].zero_()
            self.graphs['decode'].replay()
            erased = probabilities(self.output['decode'])
            ablated.append(float((erased-prob[1]).abs().max()))
            response.append(torch.stack(prob))
        changed = float((response[1]-response[0]).abs().amax(dim=(1,2)).min())
        self.buf.copy_(x[:1])
        for op in OPS:
            self.graphs[op].replay()
        assert all(torch.equal(probabilities(self.output[op]),response[0][i]) for i,op in enumerate(OPS))
        return dict(kv_bytes=size, max_probability=max(errors), variation=max(tv), graph=max(captured),
                    changed=changed, ablation=min(ablated))


def observations(trials):
    assert set(trials) == set(ORDER)
    def bound(key, func=max):
        values = [v[key] for v in trials.values()]
        assert all(math.isfinite(v) and v >= 0 for v in values)
        return func(values)
    def m(metric,group,value,count):
        return dict(metric=metric,group=group,value=value,count=count)
    return [m('errors','identity',0,7),m('response','changed prefix',bound('changed',min),7),
            m('response','deleted values',bound('ablation',min),7),
            m('max','probability',bound('max_probability'),28),
            m('distance','distribution',bound('variation'),28),
            m('max','graph',bound('graph'),28),m('errors','cache',0,14)]


def admitted(info, ident):
    assert all(info[k] == v for k,v in ident.items())
    assert info['observations'] == observations(info['trials'])
    spec = read(SPEC)
    for obs, rule in zip(info['observations'],spec['input']+spec['control']+spec['measurement'],strict=True):
        assert all(obs[k] == rule[k] for k in ('metric','group'))
        assert obs['count'] >= rule['min_count']
        v,limit = obs['value'],rule['limit']
        assert {'==':v==limit,'<=':v<=limit,'>':v>limit}[rule['op']], obs


def analyze(rounds):
    models = {}
    for label in ORDER:
        w = 512 if label == 'Dense512' else 2048
        result = dict(kv_bytes=2*4*512*w*2)
        for op in OPS:
            samples = [r['times'][label][op] for r in rounds]
            assert len(samples) == 7 and all(len(values) == 5 for values in samples)
            assert all(math.isfinite(t) and t > 0 for v in samples for t in v)
            result[op] = dict(ms=median(t for v in samples for t in v),
                              by_round_ms=list(map(median,samples)),ratios={})
        models[label] = result
    for label, model in models.items():
        for op in OPS:
            for base in ('Dense2048','Dense512'):
                ratios = [a/b for a,b in zip(models[base][op]['by_round_ms'],
                                              model[op]['by_round_ms'],strict=True)]
                model[op]['ratios'][base] = dict(median=median(ratios),by_round=ratios,
                    faster=sum(r>1 for r in ratios),slower=sum(r<1 for r in ratios))
    pair = models['Cycle2048']['decode']['ratios']['Dense2048']
    decision = 'unresolved'
    if pair['median'] >= 1.1 and pair['faster'] >= 6:
        decision = 'faster'
    if pair['median'] <= 1/1.1 and pair['slower'] >= 6:
        decision = 'slower'
    return dict(models=models,decision=decision,rounds=7,groups=490,replays=490*REPLAYS)


def time_one(graph):
    start,stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # Instantiate CUDA events before the first measurement.
    start.record()
    stop.record()
    stop.synchronize()
    result = []
    for _ in range(5):
        start.record()
        for __ in range(REPLAYS):
            graph.replay()
        stop.record()
        stop.synchronize()
        result.append(start.elapsed_time(stop)/REPLAYS)
    return result


def benchmark(runners):
    for runner in runners.values():
        for name in OPS:
            for _ in range(12):
                runner.graphs[name].replay()
    torch.cuda.synchronize()
    started = time.monotonic()
    rounds = []
    for i in range(len(ORDER)):
        order = ORDER[i:]+ORDER[:i]
        times = {label:{op:time_one(runners[label].graphs[op]) for op in OPS} for label in order}
        rounds.append(dict(order=order,times=times))
        assert time.monotonic()-started <= 120
    return dict(order=ORDER,rounds=rounds,replays=REPLAYS,seconds=time.monotonic()-started,summary=analyze(rounds))


@torch.inference_mode()
def main(paths,mode):
    out,cache = paths[:2]
    out.mkdir(exist_ok=True,parents=True)
    setup = out/'setup.json'
    ident, slots = identity(paths)
    assert ident['device'] == device(ident['device']['name'])
    if mode == 'run':
        admitted(read(setup),ident)
        assert not (out/'timing.json').exists()
    else:
        assert mode == 'preflight' and not setup.exists()
    trials,runners = {},{}
    x = rows(cache)
    for label in ORDER:
        slot = slots[label+'-1461']
        model = load_model(slot)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
            normal = reference(model,x)
            runner = Runner(model,x)
            trials[label] = runner.qualify(slot[1],x,normal)
            runners[label] = runner
        print(label,trials[label])
    info = dict(**ident,trials=trials,observations=observations(trials))
    print(info['observations'])
    if mode == 'preflight':
        write(setup,info)
    admitted(info,ident)
    if mode == 'run':
        result = benchmark(runners)
        result.update(device=ident['device'],setup=digest(setup),checks=trials)
        write(out/'timing.json',result)
        print(result['summary']['decision'], result['seconds'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    main(tuple(map(Path,sys.argv[2:])),sys.argv[1])
