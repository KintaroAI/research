"""Rescore only the already tested direct validation messages in F193 and F194."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import torch
import latent_message as s
import latent_recipient as r
import search_routes as audit
from crossed_graph import write


@torch.no_grad()
def main(out,cache,archive,prior,trained,previous):
    torch.use_deterministic_algorithms(True)
    s.bind(cache,archive)
    src=audit.frozen(archive,1461)
    enc,state=s.load(prior/'Ordered.pt')
    m=r.init()
    m.load_state_dict(torch.load(trained/'Ordered.pt',weights_only=True,map_location='cpu')['weights'])
    m=m.cuda().eval()
    x=np.fromfile(cache/'validation.bin',np.uint8,count=128*1024,offset=2*8192).reshape(1024,128)
    results={}
    for root,adj in ((previous,'big'),(out,'new')):
        check=audit.load(root/'setup.json')['validation']['by_source']
        phrases=[a+' '+b+'.' for b in ('cat','dog') for a in (adj,'red')]
        for phrase,rate in zip(phrases,check,strict=True):
            x[:,-8:]=np.frombuffer(phrase.encode(),np.uint8)
            y=torch.from_numpy(x).cuda()
            h=torch.cat([s.codec.lower(src,row)[:,-8:] for row in y.split(64)])
            pred=m(enc.encode((h-state['mu'])/state['scale'])).argmax(2).byte().cpu().numpy()
            counts=Counter(bytes(row) for row in pred)
            assert counts[phrase.encode()]==rate*1024
            row=dict(exact=counts[phrase.encode()],top=[(repr(w),n) for w,n in counts.most_common(4)],
                     slot_errors=(pred!=x[:,-8:]).sum(0).tolist())
            if phrase in results:
                assert row==results[phrase]
            results[phrase]=row
            print(phrase,row)
    write(out/'direct.json',results)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
