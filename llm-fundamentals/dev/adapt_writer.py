"""A copy of the F263 tree and the F283 shared projection. Two separately clipped optimizers."""
import torch
from torch import nn
from torch.nn.attention import SDPBackend,sdpa_kernel

import subword_contrast as contrast
from subword_common import cosine
from subword_codec import payload
from subword_tree import Tree
from subword_consequence import Projector

STEPS = 8192
SEED = 2831


def rates():
    return cosine(STEPS,256,.00005)


class Writer(nn.Module):
    def __init__(self,f263):
        super().__init__()
        self.tree = Tree('Mean')
        self.tree.load_state_dict(torch.load(f263/'Mean.pt',map_location='cpu',weights_only=True))
        self.tree.positions.requires_grad_(False)
        self.tree.queries.requires_grad_(False)
        torch.manual_seed(SEED)
        self.key = Projector()

    def path(self,ids):
        assert ids.shape[1] in (16,64)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
            # Flash/GEMM rounding changes with row count. Keep F276's
            # 32-row writer at each height, then contrast all 256 at once.
            width = ids.shape[1]//8
            x = [torch.cat([self.tree.encode(part.reshape(-1,8)) for part in ids.split(32)])]
            for d in range(1,4 if ids.shape[1]==64 else 2):
                x.append(torch.cat([self.tree.merge(part,d) for part in x[-1].split(32*width)]))
                width //= 2
        return x

    def forward(self,passage,query):
        return self.key(self.path(passage)[-1]),self.key(self.path(query)[-1])


def to_numpy(x):
    return payload(x.detach().cpu().numpy())


class Step:
    """Capture on disposable optimizer state. Warmups perform no lasting updates."""
    def __init__(self,model,pair):
        self.model = model
        self.pair = tuple(x.clone() for x in pair)
        self.lr = torch.zeros(2,device='cuda')
        self.modules = [model.tree,model.key]
        self.opts = [torch.optim.AdamW(m.parameters(),lr=self.lr[i],capturable=True,foreach=True)
                     for i,m in enumerate(self.modules)]
        saved = [p.detach().clone() for p in model.parameters()]
        current = torch.cuda.current_stream()
        background = torch.cuda.Stream()
        background.wait_stream(current)
        with torch.cuda.stream(background):
            for _ in range(3):
                self.compute()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=background):
                self.value = self.compute()
        current.wait_stream(background)
        with torch.no_grad():
            for p,start in zip(model.parameters(),saved,strict=True):
                p.copy_(start)
            for opt in self.opts:
                for state in opt.state.values():
                    for v in state.values():
                        v.zero_()

    def compute(self):
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)
        loss = contrast.contrast(*self.model(*self.pair))
        loss.backward()
        norms = [nn.utils.clip_grad_norm_(m.parameters(),1.) for m in self.modules]
        for opt in self.opts:
            opt.step()
        return torch.stack([loss.detach(),*norms])

    def __call__(self,pair,lr):
        for x,y in zip(self.pair,pair,strict=True):
            x.copy_(y)
        self.lr.copy_(lr)
        self.graph.replay()
        return self.value
