"""F458. Teacher-forced 64-step CUDA replay and eager cache append."""
import hashlib
import os
import subprocess
from time import perf_counter
import torch

from recsa_stream import ReaderCache


STEPS = 64
MODES = ('Eager','Graph')
ARMS = ('Dense','Learned')


def exclusive(device):
    output = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                      '--format=csv,noheader'],text=True)
    pids = [int(pid) for gpu,pid in (row.split(',') for row in output.splitlines())
            if gpu.strip()=='GPU-'+device]
    assert pids==[os.getpid()],pids
    return pids


def fingerprint(arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def order(i):
    return ARMS if i%2==0 else ARMS[::-1]


class Block:
    """Overwrite exactly the same suffix on each repetition.

    The graph specializes to fixed positions. Its input tensor is mutable.
    Counters are CPU metadata used at capture and eager launch only.
    """
    @torch.no_grad()
    def __init__(self,model,pools,ids):
        self.model = model
        self.n = ids.size(1)
        self.prefix = self.n-STEPS
        self.tail = ids[:,self.prefix:].clone()
        self.cache = ReaderCache(model,pools,self.n)
        self.cache.prefill(ids[:,:self.prefix])
        self.base = self.cache.summary()
        self.first = self.digest_prefix()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.rewind()
                z = self.eager()
            self.expected = torch.cat(z,1).clone()
            self.end = self.cache.summary()
            self.suffix = self.digest_suffix()
            self.rewind()
            self.graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            t = perf_counter()
            with torch.cuda.graph(self.graph,stream=s):
                self.outputs = self.eager()
            torch.cuda.synchronize()
            self.capture = perf_counter()-t
        torch.cuda.current_stream().wait_stream(s)
        self.check()

    def cells(self,old):
        for mem in self.cache.memory:
            for j,start in enumerate(self.base['writes']):
                for parts in (mem.ks,mem.vs):
                    yield parts[j][:,:,:start] if old else parts[j][:,:,start:]

    def digest_prefix(self):
        return fingerprint(self.cells(True))

    def digest_suffix(self):
        return fingerprint(self.cells(False))

    def rewind(self):
        for mem in self.cache.memory:
            mem.count = self.prefix
            mem.writes = self.base['writes'].copy()

    @torch.autocast("cuda",dtype=torch.bfloat16)
    def eager(self):
        z = []
        for i in range(STEPS):
            h = self.cache.append(self.tail[:,i:i+1])
            z.append(self.model.read(h))
        return z

    def call(self,mode):
        if mode=='Eager':
            return self.eager()
        assert mode=='Graph'
        self.graph.replay()
        return self.outputs

    def validate(self,z):
        assert torch.equal(torch.cat(z,1),self.expected)
        assert self.digest_suffix()==self.suffix

    def check(self):
        assert torch.isfinite(self.expected).all()
        self.tail.add_(1).remainder_(10000)
        assert not torch.equal(torch.cat(self.call('Graph'),1),self.expected)
        self.tail.sub_(1).remainder_(10000)
        for mode in MODES:
            for x in self.cells(False):
                x.fill_(13.)
            self.rewind()
            self.validate(self.call(mode))
        assert self.first==self.digest_prefix()

    def report(self):
        return dict(prefix=self.first,tail=self.suffix,logits=fingerprint([self.expected]),
                    base=self.base,end=self.end)


def sample(item,mode,begin,end):
    item.rewind()
    torch.cuda.synchronize()
    begin.record()
    t = perf_counter()
    z = item.call(mode)
    end.record()
    end.synchronize()
    elapsed = perf_counter()-t
    event = begin.elapsed_time(end)
    assert event>0 and elapsed>0
    return z,dict(wall=elapsed*1e6/STEPS,event=event*1e3/STEPS)


@torch.no_grad()
def compare(models,ids,index,device,measure):
    blocks = {name:Block(*models[name],ids) for name in order(index)}
    result = {name:block.report() for name,block in blocks.items()}
    if not measure:
        return result,None
    record = dict(capture={name:v.capture for name,v in blocks.items()},before=exclusive(device))
    begin,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for mode in MODES[::1 if index%2==0 else -1]:
        for _ in range(2):
            for item in blocks.values():
                sample(item,mode,begin,end)
        record[mode] = rows = []
        last = {}
        for i in range(8):
            names = order(i+index)
            pairs = {}
            for name in names:
                last[name],pairs[name] = sample(blocks[name],mode,begin,end)
            rows.append(dict(first=names[0],pairs=pairs))
        for name,item in blocks.items():
            item.validate(last[name])
            assert item.first==item.digest_prefix()
    record['after'] = exclusive(device)
    return result,record
