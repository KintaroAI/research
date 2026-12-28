"""F116 single-passage CPU inference. All live predictors retain per-layer key and value states."""
from pathlib import Path
import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from agreement_forecasts import allowed,inputs,states,table_cost,te


class Cache:
    """Use the trained blocks without modifying weights. Keep causal prefix keys and values."""
    def __init__(self,net):
        self.net = net
        self.end = 0
        self.memory = torch.empty((3,2,1,4,128,32),device='cpu',dtype=net.pos.dtype)

    def predict(self,ids):
        start = self.end
        n = len(ids)
        self.end += n
        assert self.end<=128 and (not start or n==1)
        x = self.net.embed(ids.view(1,n))+self.net.pos[start:self.end]
        for i,layer in enumerate((self.net.first,self.net.mid,self.net.last)):
            q,k,v = layer.qkv(layer.ln(x)).view(1,n,3,4,32).permute(2,0,3,1,4).unbind(0)
            memory = self.memory[i]
            memory[0,:,:,start:self.end].copy_(k)
            memory[1,:,:,start:self.end].copy_(v)
            # A single query at the right edge can see the whole accumulated state.
            keys,values = memory[:,:,:,:self.end].unbind(0)
            y = F.scaled_dot_product_attention(q,keys,values,is_causal=(start==0))
            x = x + layer.out(y.transpose(1,2).reshape(1,n,128))
            ff = layer.ff(layer.ln2(x))
            x = x+(ff[0] if isinstance(ff,tuple) else ff)
        logits = F.linear(self.net.norm(x),self.net.embed.weight)
        return F.log_softmax(logits[0],dim=-1)


def begin(net,ids):
    state = Cache(net)
    pred = state.predict(ids[:32])
    loss = -pred.gather(1,ids[1:33,None]).sum().item()
    return loss,state


@torch.inference_mode()
def stream(nets,table,cutoff,row,agree):
    """Use the observed 32 targets for routing. Predict target i before looking it up."""
    eligible = allowed(table_cost(table,row[None,:33]),cutoff)[0]
    ids = torch.tensor(row,dtype=torch.long)
    best = math.inf
    for j in np.flatnonzero(eligible):
        loss,state = begin(nets[j],ids)
        if loss<best:
            best,old,original = loss,state,j
    del state
    score,copy = begin(nets[8],ids)
    favor = score<best
    duration,final = 96,2
    log_a,log_b = 0.,0.
    emissions = np.empty(96)
    for step in range(96):
        pos = 32+step
        token = ids[pos:pos+1]
        if final==2:
            a,b = old.predict(token)[0],copy.predict(token)[0]
            forecast = torch.logaddexp(a+log_a,b+log_b)-np.logaddexp(log_a,log_b)
        else:
            forecast = (copy if final else old).predict(token)[0]
        target = int(row[pos+1])
        emissions[step] = -forecast[target].item()
        if final==2:
            log_a += a[target].item()
            log_b += b[target].item()
            if agree and step<95 and (log_b-log_a if favor else log_a-log_b)>=math.log(256):
                duration,final = step+1,int(favor)
                if favor:
                    old = None
                else:
                    copy = None
    return emissions,np.array([int(original),int(favor),duration,final,int(eligible.sum())])


def order_run(fixed,base,single,prior,out,order,ids):
    prev,rows,table = inputs(fixed,prior,out,order)
    nets = list(states(base,single,order,prev))
    before = [te.model_hash(net) for net in nets]
    assert len(nets)==10
    # The timed path has no way to call the F109 Current reference or Least.
    live = {k:nets[k] for k in (0,1,2,3,8)}
    args = live,table,prev['cutoff']
    for i in ids[::16]:
        for m in (0,1):
            stream(*args,rows[i],m)
    elapsed = np.empty((4,2,len(ids)),np.int64)
    traces = np.empty((2,len(ids),96))
    choices = np.empty((2,len(ids),5),np.uint8)
    for r in range(4):
        for i,j in enumerate(ids):
            for m in ((0,1) if (r+i)%2==0 else (1,0)):
                start = time.perf_counter_ns()
                values,chosen = stream(*args,rows[j],m)
                elapsed[r,m,i] = time.perf_counter_ns()-start
                if r==0:
                    traces[m,i],choices[m,i] = values,chosen
                else:
                    np.testing.assert_array_equal(traces[m,i],values)
                    np.testing.assert_array_equal(choices[m,i],chosen)
        print(order,'round',r+1,'total seconds',*(elapsed[r].sum(1)/1e9))
    assert before==[te.model_hash(net) for net in nets]
    key = order+'_Most_new_'
    with np.load(out/'answers.npz') as stored:
        for i,r in enumerate((4,6)):
            np.testing.assert_array_equal(choices[i,:,0],stored[key+'who'][0,ids])
            np.testing.assert_array_equal(choices[i,:,1],stored[key+'who'][2,ids]==8)
            np.testing.assert_array_equal(choices[i,:,2],stored[key+'d'][r,ids])
            np.testing.assert_array_equal(choices[i,:,3],stored[key+'who'][r,ids])
            np.testing.assert_allclose(traces[i].mean(1)/np.log(2.),stored[key+'loss'][r,ids],atol=1e-10,rtol=0)
    return traces,choices,elapsed


def describe(ns):
    def average(x):
        return float(x.mean()/1.e6)
    def summary(a):
        return dict(adaptive_ms=average(a[:,0]),agree_ms=average(a[:,1]),
                    saving=float(1-a[:,1].sum()/a[:,0].sum()))
    costs = summary(ns)
    costs['groups'] = {k:summary(ns[:,:,16*i:16*(i+1)]) for i,k in enumerate(('S','Sio','G','Gio','H'))}
    costs['rounds'] = [summary(ns[i:i+1]) for i in range(4)]
    costs['pass_time'] = costs['saving']>=.10
    return costs


def main(fixed,base,single,prior,out):
    core = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    assert torch.get_num_threads()==1
    cpu = next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
               if line.startswith('model name'))
    info = dict(cpu=cpu,core=core,python=platform.python_version(),torch=str(torch.__version__))
    intended = json.loads((out/'fresh.json').read_bytes())['timed']
    ids = np.concatenate([intended[k] for k in ('S','Sio','G','Gio','H')])
    assert len(ids)==80 and len(set(ids))==80
    data = dict(ids=ids)
    for order in ('SG','GS'):
        traces,choices,elapsed = order_run(fixed,base,single,prior,out,order,ids)
        data[order+'_traces'] = traces
        data[order+'_choices'] = choices
        data[order+'_ns'] = elapsed
        info[order] = describe(elapsed)
        print(order,info[order]['saving'],info[order]['pass_time'])
    np.savez(out/'stream.npz',**data)
    (out/'stream.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main(*map(Path,sys.argv[1:]))
