"""F103 command line. GPU order follows PCI_BUS_ID."""
from pathlib import Path
import subprocess
import sys
import json

import verse_model as v
from verse_model import torch


def parallel(out,jobs):
    processes = [subprocess.Popen([sys.executable,'-Bu',__file__,str(out),'work',str(gpu),*arms])
                 for gpu,arms in enumerate(jobs)]
    if any([p.wait() for p in processes]):
        raise SystemExit('worker failed')


def work(out, gpu, arms):
    torch.cuda.set_device(gpu)
    data = v.get_data(out,'cuda')
    for arm in arms:
        torch.manual_seed(v.SEED)
        if arm.isdecimal():
            net = v.Writer(int(arm)).cuda()
            v.fit(out,'base'+arm,[(net,v.optimizer(net))],data,0,5000)
        else:
            from verse_growth import grow
            grow(out,arm,data)


if __name__=='__main__':
    out, action, *args = sys.argv[1:]
    out = Path(out)
    if action=='data':
        v.prepare(out)
    elif action=='sizes':
        parallel(out,[['48','32','64'],['136','96']])
        v.dump(out/'size.json',{str(d):json.loads((out/f'base{d}.json').read_text()) for d in v.WIDTHS})
    elif action=='work':
        work(out,int(args[0]),args[1:])
    elif action=='grow':
        parallel(out,[['solo48','solo136'],['split','gate']])
        parallel(out,[['pair','flat'],['tree']])
    elif action=='write':
        from verse_write import run
        run(out)
    else:
        raise ValueError(action)
