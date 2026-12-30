"""F411. Test batch routing and the paired thresholds independently of CUDA."""
import torch
import pairpractice_loss as task


class Mock(torch.nn.Module):
    def __init__(self,bias):
        super().__init__()
        self.bias=torch.nn.Parameter(torch.tensor(bias))

    def tree(self,ids):
        return ids,ids+self.bias


if __name__=='__main__':
    assert __debug__
    task.controls()
    x=torch.arange(32*64).view(32,64)
    pair=task.Pair(Mock(1.),Mock(2.))
    y=pair.tree(x)[-1]
    torch.testing.assert_close(y[:16],x[:16]+1.)
    torch.testing.assert_close(y[16:],x[16:]+2.)
    assert not any(p.requires_grad for p in pair.parameters())
    assert not y.requires_grad
    print('Verified snapshot assignment, frozen sources and thresholds')
