"""Stream bytes through one Cross checkpoint without recomputing the prefix."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from crossed import BLOCK, HEAD, Reader, intervals, regroup, sinusoid


class Cache:
    """Keep two detailed blocks and cumulative K/V means of completed blocks."""
    def __init__(self, model, capacity):
        if not 0 < capacity <= 32768 or capacity % BLOCK or model.arm != 'Cross':
            raise ValueError('use a Cross checkpoint and a positive multiple of 128 up to 32768')
        self.model = model
        self.capacity = capacity
        self.size = 0
        table = model.embed.weight
        self.device = table.device
        blocks = capacity//BLOCK
        self.hi, self.lo, self.length = intervals(blocks, self.device)
        self.pos = sinusoid(model.width, self.device)
        shape = model.width//HEAD, 2, HEAD
        self.prefix = table.new_zeros(len(model.layers), blocks+1, *shape)
        self.detail = table.new_zeros(len(model.layers), self.hi.size(1)+2*BLOCK, *shape)

    @torch.no_grad()
    def step(self, token):
        """Process one observed byte, then return its 256 next-byte logits."""
        if self.size >= self.capacity:
            raise ValueError('declared context exhausted')
        block, j = divmod(self.size, BLOCK)
        levels = self.hi.size(1)
        m = self.model
        x = m.embed.weight[token] + self.pos[self.size]
        for i, layer in enumerate(m.layers):
            if i:
                x = regroup(x, m.order if i%2 else m.inv)
            # The summary slots change once per block. A prefix subtraction
            # suffices even for a range containing thousands of old bytes.
            detail, prefix = self.detail[i], self.prefix[i]
            if j == 0:
                detail[levels:levels+BLOCK].copy_(detail[-BLOCK:])
                sums = prefix[self.hi[block]] - prefix[self.lo[block]]
                detail[:levels] = sums/self.length[block, :, None, None, None]
            qkv = layer.qkv(layer.norm1(x)).reshape(-1, 3, HEAD)
            detail[levels+BLOCK+j] = qkv[:, 1:]
            if j == BLOCK-1:
                prefix[block+1] = prefix[block]+detail[-BLOCK:].mean(0)
            k, v = detail[:levels+BLOCK+j+1].transpose(0, 1).unbind(2)
            y = F.scaled_dot_product_attention(qkv[:, :1], k, v)
            x = x + layer.out(y.flatten())
            x = x + layer.down(F.gelu(layer.up(layer.norm2(x)), approximate='tanh'))
        self.size += 1
        return F.linear(m.norm(regroup(x, m.inv)), m.embed.weight)


@torch.no_grad()
def verify(model):
    """Probe all boundaries, empty slots and a non-power-of-two context."""
    g = torch.Generator().manual_seed(143)
    model.double()
    for length in (128, 384, 2048):
        tokens = torch.randint(256, (1, length), generator=g)
        full = model(tokens)[0]
        stream = Cache(model, length)
        actual = torch.stack([stream.step(v) for v in tokens[0]])
        torch.testing.assert_close(actual, full, atol=1e-9, rtol=1e-9)
        print(length, 'cached vs parallel, max logit error', (actual-full).abs().max().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--prompt', default='Once upon a time, a little ')
    parser.add_argument('--bytes', type=int, default=200)
    parser.add_argument('--seed', type=int, default=143)
    parser.add_argument('--temperature', type=float, default=.8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = Reader('Cross').eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    if args.verify:
        return verify(model)
    stream = Cache(model, 2048)
    raw = bytearray(args.prompt.encode('utf-8'))
    if not raw or args.bytes < 0 or len(raw)+args.bytes > stream.capacity or args.temperature <= 0:
        parser.error('positive temperature, nonempty prompt and at most 2048 total bytes required')
    for value in raw:
        logits = stream.step(value)
    g = torch.Generator().manual_seed(args.seed)
    for _ in range(args.bytes):
        value = torch.multinomial((logits/args.temperature).softmax(0), 1, generator=g).item()
        raw.append(value)
        logits = stream.step(value)
    print(raw.decode('utf-8', errors='replace'))


if __name__ == '__main__':
    main()
