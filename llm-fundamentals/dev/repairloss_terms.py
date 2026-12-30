"""F393. Keep the F387 Side forward computation fixed and change one target."""
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

import sidecue_repair as head


TRAIN = ('Text','Wrong','Latent')
MODES = ('Blend',*TRAIN)


def donor(n):
    assert n%16==0
    return (np.arange(n)+n//2)%n


def batch(cache,answers,indices,mode):
    """Keep features and IDs where they were. Only Wrong borrows another hidden answer."""
    assert mode in MODES
    x = cache.index_select(0,indices)
    if mode=='Wrong':
        target = (indices+len(cache)//2)%len(cache)
        x[:,4] = cache[:,4].index_select(0,target)
    return head.combine(x,answers.index_select(0,indices))


def objective(tree,mode):
    assert mode in MODES
    # Same computation and diagnostic outputs in all arms. Only the selected loss receives gradients.
    blend = head.objective(tree)
    def compute(net,values):
        combined,text,latent,accuracy = blend(net,values)
        principal = {'Blend':combined,'Wrong':combined,'Text':text,'Latent':latent}[mode]
        return principal,text,latent,accuracy
    return compute


@torch.no_grad()
def diagnostics(net,direct,answer):
    """Per passage and channel, store exact dot products and squared lengths for CPU verification."""
    assert direct.shape==(len(answer),4,512) and answer.shape==(len(direct),512)
    states = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for x in direct.split(head.BATCH):
            h = x[:,2].float().contiguous().view(-1,2,256) if net is None else net(x.float())
            states.append(h)
    values = torch.cat(states).double()
    sibling = direct[:,3].double().reshape(-1,2,256)
    target = answer.double().reshape(-1,2,256)
    def dot(x,y):
        return (x*y).sum(-1)
    data = torch.stack((dot(values,values),dot(target,target),dot(sibling,sibling),
                        dot(values,target),dot(values,sibling)),dim=-1)
    assert torch.isfinite(data).all() and torch.all(data[:,:,:3]>0)
    return data.cpu().numpy().reshape(-1,8,2,5)


def alignment(gram):
    length = np.sqrt(gram[...,0,None]*gram[...,1:3])
    angles = gram[...,3:]/length
    assert np.max(np.abs(angles))<1+1e-12
    correct,sibling = angles.mean((0,1,2)).tolist()
    return dict(answer=correct,sibling=sibling,margin=correct-sibling)


def score(loc,reply,target,original):
    hit = loc==np.arange(8)
    exact = (reply==target).all(-1)
    before = (original==target).all(-1)
    joint = hit&exact
    words = (reply==target).sum(2)
    counts = dict(found=int(hit.sum()),joint=int(joint.sum()),ids=int(words.sum()),exact=int(exact.sum()),
                  gained=int((exact&~before).sum()),lost=int((~exact&before).sum()),
                  joint_gain=int((joint&~before).sum()),joint_loss=int((hit&before&~exact).sum()))
    return counts,np.stack([joint.mean(1),words.mean(1)/8],axis=1)


def compare(values,training):
    true = values['Blend']
    delta = np.column_stack([true-values[tag] for tag in TRAIN])
    rng = np.random.default_rng(3931)
    draws = np.concatenate([delta[rng.integers(len(delta),size=(100,len(delta)))].mean(1) for _ in range(50)])
    results = np.stack((delta.mean(0),*np.quantile(draws,[.025,.975],axis=0)),axis=1)
    labels = [tag+'_'+key for tag in TRAIN for key in ('joint','ids')]
    paired = dict(zip(labels,results.tolist(),strict=True))
    checks = dict(joint_text=paired['Text_joint'][1]>=.0025,ids_text=paired['Text_ids'][1]>=.001,
                  joint_wrong=paired['Wrong_joint'][1]>0,ids_wrong=paired['Wrong_ids'][1]>0)
    verdict = 'success' if all(checks.values()) else 'negative'
    if any(training[tag]['reason']!='complete' for tag in ('Text','Wrong')):
        verdict = 'inconclusive'
    return dict(paired=paired,checks=checks,decision=verdict)


def stop(history,step):
    return step==4000 and max(history[key]['acc'] for key in ('2000','4000'))<history['0']['acc']-.2
