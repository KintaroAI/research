"""F190. One learned continuous message per completed interval of frozen states."""
import torch
from torch import nn
from torch.nn import functional as F

from crossed import sinusoid

D=256
SPAN=8


class Block(nn.Module):
    """A noncausal Transformer over a single completed interval."""
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(D)
        self.qkv=nn.Linear(D,3*D)
        self.out=nn.Linear(D,D)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))

    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).view(b,t,3,4,64).transpose(1,3).unbind(2)
        # After the transpose the layout is B, heads, QKV, time, width.
        y=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,t,d)
        x=x+self.out(y)
        return x+self.ff(x)


class Decoder(nn.Module):
    """No original input or context argument. All positions come from a single message."""
    def __init__(self,span=SPAN):
        super().__init__()
        self.span=span
        self.project=nn.Linear(D,D*span)
        self.position=nn.Parameter(torch.randn(span,D)*.3)
        self.block=Block()
        self.output=nn.Linear(D,D)

    def forward(self,m):
        if m.ndim!=2 or m.shape[1]!=D:
            raise ValueError('expected one message per interval')
        y=self.project(m).view(-1,self.span,D)+self.position
        return m[:,None,:]+self.output(self.block(y))


class Codec(nn.Module):
    def __init__(self,kind,span=SPAN):
        super().__init__()
        if kind not in ('Mean','Set','Ordered'):
            raise ValueError(kind)
        self.kind,self.span=kind,span
        # Initializing in this order makes all shared parameter starts identical.
        self.decoder=Decoder(span)
        if kind!='Mean':
            self.encoder=Block()
            self.project=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,D))
            if kind=='Ordered':
                self.position=nn.Parameter(torch.randn(span,D)*.3)

    def encode(self,x):
        if x.ndim!=3 or x.shape[1:]!=(self.span,D):
            raise ValueError('wrong interval')
        m=x.mean(1)
        if self.kind=='Mean':
            return m
        z=x+self.position if self.kind=='Ordered' else x
        return m+self.project(self.encoder(z).mean(1))

    def forward(self,x):
        return self.decoder(self.encode(x))


def lower(model,tokens):
    h=model.embed(tokens.long())+sinusoid(model.width,tokens.device)[:tokens.shape[1]]
    for layer in model.layers[:2]:
        h=layer(h,'dense')
    return h


def upper(model,h,span=SPAN):
    for layer in model.layers[2:]:
        h=layer(h,'dense')
    # Earlier positions inside a group have seen following tokens via the message.
    # Take only next-byte predictions after a complete interval.
    return F.linear(model.norm(h[:,span-1::span]),model.embed.weight)


def init(kind,seed=1901,span=SPAN):
    torch.manual_seed(seed)
    return Codec(kind,span)
