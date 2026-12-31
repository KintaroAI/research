"""F473. Give dense attention a fixed horizon. Time the reusable tree graphs."""
from time import perf_counter
from statistics import median

import numpy as np
import torch

from recsa_stream import ReaderCache,sizes
from recsa_generate import Generator,draws,choose,eager,fingerprint,digest as treedigest
from recsa_step import exclusive,order


WIDTH = 64
STEPS = 256
LONG = 2048


def timed(fn,*args):
    torch.cuda.synchronize()
    t = perf_counter()
    y = fn(*args)
    torch.cuda.synchronize()
    return y,(perf_counter()-t)*1000


class Fixed:
    def __init__(self,reader,n,steps):
        assert steps%WIDTH==0 and reader[1] is None
        self.cache = ReaderCache(*reader,n)
        self.n,self.steps = n,steps
        self.start = n-steps
        self.graphs = []
        self.capture = {}
        self.token = torch.zeros((1,1),device='cuda',dtype=torch.long)
        self.seed = torch.zeros_like(self.token)
        self.ids = torch.zeros(steps,device='cuda',dtype=torch.long)
        self.noise = torch.empty((steps,10000),device='cuda')

    def prepare(self,x,g):
        self.cache.prefill(x[:,:self.start])
        self.seed.copy_(x[:,self.start:self.start+1])
        self.noise.copy_(g)
        self.rewind()

    def rewind(self):
        self.token.copy_(self.seed)

    def counters(self,offset):
        for mem in self.cache.memory:
            mem.count = self.start+offset
            mem.writes = [mem.count]

    def poison(self,value):
        for mem in self.cache.memory:
            for storage in (mem.k,mem.v):
                storage[:,:,self.start:].fill_(value)

    @torch.no_grad()
    @torch.autocast('cuda',dtype=torch.bfloat16)
    def interval(self,offset):
        for i in range(offset,offset+WIDTH):
            h = self.cache.append(self.token)
            z = self.cache.model.read(h)
            word = choose(z,self.noise[i:i+1])
            self.token.copy_(word.view(1,1))
            self.ids[i:i+1].copy_(word)

    @torch.no_grad()
    def compile(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for i in range(0,self.steps,WIDTH):
                prior = self.token.clone()
                self.counters(i)
                self.interval(i)
                self.counters(i)
                self.token.copy_(prior)
                graph = torch.cuda.CUDAGraph()
                self.graphs.append(graph)
                torch.cuda.synchronize()
                t = perf_counter()
                with torch.cuda.graph(graph,stream=stream):
                    self.interval(i)
                torch.cuda.synchronize()
                self.capture[i] = perf_counter()-t
                graph.replay()
        torch.cuda.current_stream().wait_stream(stream)
        self.rewind()

    def generate(self):
        for graph in self.graphs:
            graph.replay()


def reference(name,reader,x,g):
    if name=='Learned':
        _,ids,suffix,prefix = eager(reader,x,g,True)
        return ids,suffix,prefix
    direct = Fixed(reader,x.size(1),len(g))
    direct.prepare(x,g)
    for i in range(0,len(g),WIDTH):
        direct.interval(i)
    return (direct.ids,digest(direct.cache,direct.start,direct.n),
            digest(direct.cache,0,direct.start))


def draw(seed,k):
    return torch.from_numpy(draws(seed,k)).cuda()


def tree(reader,n,k):
    return Generator(reader,n,k,record=False)


def output(block):
    return block.ids.cpu().numpy().tolist()


def validate(block,record):
    assert output(block)==record['ids']
    assert digest(block.cache,block.start,block.n)==record['tail']
    assert digest(block.cache,0,block.start)==record['prompt']
    assert int(block.token[0,0])==record['ids'][-1]


def check(block,reader,name,x,g):
    ids,suffix,prefix = reference(name,reader,x,g)
    info = dict(tail=suffix,prompt=prefix,ids=ids.cpu().numpy().tolist(),count=len(block.graphs),
                kv=sum(m.bytes() for m in block.cache.memory),prompt_id=int(x[0,block.start]),
                input_hash=fingerprint([x[:,:block.start+1]]))
    assert len(block.graphs)==(block.steps//WIDTH if name=='Dense' else len(set(block.schedule)))
    assert info['kv']==4096*sum(sizes(block.n,name=='Learned'))
    validate(block,info)
    block.rewind()
    changed = (int(ids[0])+1)%10000
    block.noise[0,changed] = 10000.
    block.generate()
    assert int(block.ids[0])==changed
    block.noise[0].copy_(g[0])
    block.rewind()
    block.poison(-19.)
    block.generate()
    validate(block,info)
    return info


def digest(cache,start,stop):
    if cache.tree:
        return treedigest(cache,start,stop)
    # A dense cache has no parent storage.
    return fingerprint([torch.cat([z[:,:,start:stop].contiguous().flatten()
                        for layer in cache.memory for z in (layer.k,layer.v)])])


def sample(block,a,b):
    block.rewind()
    torch.cuda.synchronize()
    a.record()
    t = perf_counter()
    block.generate()
    b.record()
    b.synchronize()
    return dict(wall=(perf_counter()-t)*1.e6/block.steps,
                event=a.elapsed_time(b)*1.e3/block.steps)


@torch.no_grad()
def run(models,x,steps,seed,cycle,device,measure):
    n = x.size(1)
    arms = order(cycle) if steps==STEPS else ['Learned']
    data = dict(length=n,steps=steps,seed=seed)
    log = {}
    if measure:
        log['before'] = exclusive(device)
    g,log['draw'] = timed(draw,seed,steps)
    log['noise_bytes'] = g.numel()*g.element_size()
    blocks = {}
    for name in arms:
        loader = tree if name=='Learned' else Fixed
        block,cost = timed(loader,models[name],n,steps)
        _,prefill = timed(block.prepare,x,g)
        _,prepare = timed(block.compile)
        _,initial = timed(block.generate)
        log[name] = dict(allocation=cost,prefill=prefill,prepare=prepare,initial=initial,
                         capture=1000*sum(block.capture.values()))
        data[name] = check(block,models[name],name,x,g)
        blocks[name] = block
    if measure:
        series = []
        a,b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for i in range(10):
            names = arms if i%2==0 else arms[::-1]
            row = {name:sample(blocks[name],a,b) for name in names}
            if i>=2:
                series.append(dict(first=names[0],results=row))
        for name in arms:
            validate(blocks[name],data[name])
        log['series'] = series
        log['after'] = exclusive(device)
    return data,log


def costs(log,k):
    assert len(log['series'])==8 and log['before']==log['after'] and len(log['after'])==1
    amounts = {}
    for name in log['series'][0]['results']:
        item = log[name]
        assert min(item.values())>0 and item['capture']<=item['prepare']
        wall,event = [median(r['results'][name][metric] for r in log['series'])
                      for metric in ('wall','event')]
        gross = sum(item[key] for key in ('allocation','prefill','prepare','initial'))+log['draw']
        assert wall>0 and event>0
        amounts[name] = dict(wall=wall,event=event,gross=gross,**item)
    if 'Dense' in amounts:
        assert [v['first'] for v in log['series']]==[order(k+i)[0] for i in range(8)]
        for key in ('wall','gross'):
            amounts[key] = amounts['Dense'][key]/amounts['Learned'][key]
    return amounts
