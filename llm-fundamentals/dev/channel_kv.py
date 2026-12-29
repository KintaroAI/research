"""F171. Batch-one full-attention inference at two fixed graph shapes."""
import torch
from torch.nn import functional as F

from crossed import HEAD, sinusoid


class Cache:
    """Own a frozen reader and its preallocated K/V buffers.

    Construct before capture. FP32 readers have their projection stages packed
    to BF16 in place. The embedding and normalization parameters stay FP32.
    A double reader keeps all its original weights for the CPU audit.
    """
    def __init__(self, model, capacity=512):
        if model.training or len(model.layers) != 4 or model.kind != 'dense':
            raise ValueError('expected a four-layer full-attention reader in eval mode')
        if not 2 <= capacity <= 512:
            raise ValueError('expected a prefix and final token within 512 bytes')
        self.model = model
        self.capacity = capacity
        table = model.embed.weight.detach()
        self.dtype = torch.float64 if table.dtype == torch.float64 else torch.bfloat16
        self.positions = sinusoid(model.width, table.device)[:capacity].to(table.dtype)
        self.readout = table.to(self.dtype)
        for layer in model.layers:
            for projection in (layer.qkv, layer.out, layer.up, layer.down):
                projection.stages.to(dtype=self.dtype)
        shape = (1, model.width//HEAD, capacity, HEAD)
        self.keys = [table.new_zeros(shape, dtype=self.dtype) for _ in model.layers]
        self.values = [torch.zeros_like(k) for k in self.keys]

    def prefill(self, tokens):
        """Replace the prefix, leaving the last slot untouched."""
        return self._run(tokens, 0, self.capacity-1)

    def decode(self, tokens):
        """Replace just the last slot. Every replay uses the same prefix length."""
        return self._run(tokens, self.capacity-1, self.capacity)

    @torch.no_grad()
    def _run(self, tokens, start, end):
        if tokens.shape != (1, end-start):
            raise ValueError(f'expected tokens shaped (1, {end-start})')
        m = self.model
        x = m.embed(tokens) + self.positions[start:end]
        for layer, keys, values in zip(m.layers, self.keys, self.values, strict=True):
            # The reader's Q/K normalization hook runs before keys enter the cache.
            packed = layer.qkv(layer.norm1(x).to(self.dtype)).unflatten(-1, (-1, 3, HEAD))
            q, k, v = packed.transpose(1, 2).unbind(3)
            keys[:, :, start:end].copy_(k)
            values[:, :, start:end].copy_(v)
            # The final query may see every cached position, including itself.
            # A triangular mask on a 1 × capacity matrix would expose only key 0.
            y = F.scaled_dot_product_attention(
                q, keys[:, :, :end], values[:, :, :end], is_causal=(start == 0))
            x = x + layer.out(y.transpose(1, 2).reshape_as(x))
            u = layer.up(layer.norm2(x).to(self.dtype))
            x = x + layer.down(F.gelu(u, approximate='tanh'))
        return F.linear(m.norm(x[:, -1]).to(self.dtype), self.readout)
