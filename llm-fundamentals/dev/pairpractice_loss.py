"""F411. One frozen writer per rehearsal input, two formats in each batch."""
import torch


class Pair(torch.nn.Module):
    def __init__(self,first,latest):
        super().__init__()
        self.first=first.requires_grad_(False)
        self.latest=latest.requires_grad_(False)

    @torch.no_grad()
    def tree(self,ids):
        assert ids.shape==(32,64)
        old=self.first.tree(ids[:16])[-1]
        last=self.latest.tree(ids[16:])[-1]
        return (torch.cat((old,last)),)


def decision(status,old,middle):
    if status=='negative' or old['mean']<.05 or middle['mean']<-.02:return 'negative'
    if status=='inconclusive' or old['ci95'][0]<=0 or middle['ci95'][0]<=-.02:return 'inconclusive'
    return 'success'


def controls():
    def point(mean,lower):
        return dict(mean=mean,ci95=[lower,.5])
    old=point(.05,.04)
    mid=point(-.01,-.015)
    assert decision('success',old,mid)=='success'
    assert decision('negative',old,mid)=='negative'
    assert decision('inconclusive',old,mid)=='inconclusive'
    assert decision('success',point(.049,.04),mid)=='negative'
    assert decision('success',point(.05,0),mid)=='inconclusive'
    assert decision('success',old,point(-.021,-.03))=='negative'
    assert decision('success',old,point(-.015,-.02))=='inconclusive'
