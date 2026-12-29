"""Independent FP64 readout for F157/F161 after a strided FP32 audit failure.

Keep the registered implementations and all thresholds. Compare the actual
training layout against an independent higher-precision readout. Preserve the
errors from the original strided diagnostic, including any failing examples.
"""
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import check_story_long as native
from crossed_graph import digest, write

DIAGNOSTICS = []


def readouts(z, y):
    """Native training layout vs FP64, also recording the F153 layout error."""
    assert z.shape[:-1] == y.shape and z.shape[-1] == 256
    flat = F.cross_entropy(z.flatten(0,1).float(), y.flatten(), reduction='none').view_as(y)
    strided = F.cross_entropy(z.float().transpose(1,2).contiguous(), y, reduction='none')
    ce = F.cross_entropy(z.double().transpose(1,2).contiguous(), y, reduction='none')
    d = z.double()
    ref = d.logsumexp(-1)-d.gather(-1,y.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(ce, ref, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(flat.double(), ref, rtol=2e-6, atol=2e-6)
    error = (strided-ref).abs()
    return ce, torch.stack(((ce-ref).abs().max(), (flat-ref).abs().max(), error.max(),
                            (error > 2e-6*(1+ref.abs())).sum().double()))


@torch.inference_mode()
def score(model, data, obs, erase=False):
    x,y = data
    assert x.shape == y.shape and x.size(1)==8192 and len(x) in (64,1024)
    blocks, checks, correct = [], [], 0
    for i in range(0,len(x),2):
        a,b = x[i:i+2],y[i:i+2]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z = model(a,erase=erase)
            if not i:
                for cuts in ([1,127],[128,129],[2048,4096],[7935,8191]):
                    keep = torch.arange(8192,device='cuda')[None,:]<x.new_tensor(cuts)[:,None]
                    changed = model(torch.where(keep,a,255-a),erase=erase)
                    assert torch.equal(z[keep],changed[keep]) and not torch.equal(z[~keep],changed[~keep])
        ce, discrepancies = readouts(z,b)
        blocks.append(ce)
        checks.append(discrepancies)
        correct = correct + (z.argmax(-1)==b).sum()
    bits = torch.cat(blocks).cpu().numpy()/math.log(2)
    assert np.isfinite(bits).all() and bits.shape == x.shape
    stats = dict(bpb=float(bits.mean()),edge=float(bits.reshape(-1,128)[:,:16].mean()), accuracy=float(correct)/bits.size)
    for k,v in stats.items():
        if not erase or k=='bpb':
            assert abs(v-obs[k])<(1e-12 if k=='accuracy' else 2e-6),(k,v,obs[k])
    values = torch.stack(checks).cpu().numpy()
    DIAGNOSTICS.append(dict(arm=model.arm, erase=erase, count=bits.size,
                            bpb=stats['bpb'],gap=stats['bpb']-obs['bpb'],
                            peak_fp64=float(values[:,0].max()),peak_flat=float(values[:,1].max()),
                            peak_strided=float(values[:,2].max()),strided_failed=int(values[:,3].sum()),
                            first_failed=int(values[0,3]),first_peak=float(values[0,2])))
    print('Readout',DIAGNOSTICS[-1],flush=True)
    return stats,bits.reshape(-1,65536).mean(1)


def run(study, paths):
    import normalized_stories as training
    import check_tree_long as tree
    DIAGNOSTICS.clear()
    with patch.object(native,'score',score):
        if study=='157':
            with training.enable(157):
                training.verify(157,*paths)
        elif study=='161':
            with tree.experiment.native(), patch.multiple(tree.audit, B=2, T=8192), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                tree.verify(*paths)
        else:
            raise ValueError(study)
    out = paths[0]
    assert DIAGNOSTICS
    write(out/'readout.json',dict(study=study,source=digest(Path(__file__)),
                                  verified=digest(out/'verified.json'),scores=DIAGNOSTICS))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    run(sys.argv[1],tuple(map(Path,sys.argv[2:])))
