"""Frozen F321 leaf and same-payload controls for overlapping windows."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from event_memory.common import sha
from subword_tree import Tree


FILES = {
    'exp_00321/001_repeat/Random.pt': '394a44db4089dbafd1865c4efd0d8feb35a9da8d21f8aa6e389f45348570713d',
    'exp_00257/001_corpus/tokenizer.json': '6805faed79edd0cbdc8d35b23443c6522f6e1ae85cd9176535e65c8eec00c097',
    'exp_00257/001_corpus/pieces.json': 'f8d5735055445f4eced8a22b64626d4e7b089de2ae1306f11b94eaf13e72f1a4',
}


def load(path):
    return json.loads(Path(path).read_text())


def source(root):
    for rel, digest in FILES.items():
        assert sha(root/rel) == digest, rel
    model = Tree('Mean')
    model.load_state_dict(torch.load(root/next(iter(FILES)), map_location='cpu', weights_only=True))
    return model.eval().requires_grad_(False).cuda(), root/'exp_00257/001_corpus'


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False)


def gpu(x):
    return torch.as_tensor(x, dtype=torch.long, device='cuda')


def host(x):
    return x.detach().cpu().numpy()


def leaves(ids):
    assert (ids.shape[1] - 8) % 4 == 0
    return ids.unfold(1, 8, 4).contiguous()


@torch.no_grad()
def encode(codec, ids):
    shape = ids.shape[:-1]
    assert ids.shape[-1] == 8
    with amp():
        values = torch.cat([codec.encode(t) for t in ids.reshape(-1, 8).split(1024)])
    return values.view(*shape, 2, 256)


@torch.no_grad()
def decode(codec, values):
    with amp():
        ids = torch.cat([codec.read(t).argmax(-1) for t in values.reshape(-1, 2, 256).split(256)])
    return ids.view(*values.shape[:-2], 8)


def splice(endpoints):
    """The last four IDs of the left leaf and the first four of the right one."""
    return torch.stack((endpoints[:, 0, 1], endpoints[:, 1, 0]), dim=1)


def binary(codec, endpoints, level=1):
    with amp():
        return codec.merge(endpoints.contiguous(), level).half()


def recover(codec, packet, level=1):
    with amp():
        return codec.expand(packet.float(), level).view(-1, 2, 2, 256)


def role_counts(panel, ids, roles):
    fields = roles == panel['y']
    exact = fields.all(axis=1)
    tokens = ids == panel['x'][:, 4:12]
    window = tokens.all(axis=1)
    table = {}
    for group, take in [('familiar', panel['family'] < 2)] + [
            (f'f{i}', panel['family'] == i) for i in range(4)]:
        assert np.all(take.reshape(-1, 4) == take[::4, None])
        table[group] = dict(n=int(take.sum()), exact=int(exact[take].sum()),
                            quartets=int(exact[take].reshape(-1, 4).all(1).sum()),
                            tokens=int(tokens[take].sum()), windows=int(window[take].sum()),
                            fields=fields[take].sum(0).tolist(),
                            conditional=int((window & exact & take).sum()))
    return table


def cosine(a, b):
    return F.cosine_similarity(a.float(), b.float(), dim=-1).mean(-1)
