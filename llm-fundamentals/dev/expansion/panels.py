"""Fixed open stories, role probes and sampling for F679 and follow-ups."""
import numpy as np
import torch

from event_memory.common import sha
from subword_recheck import corpus_matches
from .base import source, gpu, encode, leaves, load
from .probe import reopen
from .role import make

INPUTS = {
    'exp_00257/001_corpus/train.bin': 'ce6eacfcd24140c615c726c15358e395074a48da4704c7a1e8155952b8fcc8f6',
    'exp_00348/001_gap/panel.npz': '713d155a6a7656eb91546301397f5d7f19b8d5355ac14d80bf6770b9e4443c43',
    'exp_00678/001_probe/reader.pt': '2d3eec3cced2a0d0bfcb6775107a5270d53d111921db35811715f50a1451b0f3',
}


def inputs(root):
    for path, reference in INPUTS.items():
        assert sha(root/path) == reference, path
    codec, tok = source(root)
    probe = root/'exp_00678/001_probe'
    result = load(probe/'verified.json')
    assert result['passed'] and result['reader'] == sha(probe/'reader.pt')
    reader = reopen(probe/'reader.pt')
    with np.load(root/'exp_00348/001_gap/panel.npz') as z:
        index = z['arrival'].ravel()
        np.testing.assert_array_equal(np.sort(index), np.arange(8704))
        stories = z['windows'][index].astype('<u2')
        assert stories.shape == (8704, 224)
    stream = np.memmap(tok/'train.bin', mode='r', dtype='<u2')
    return codec, reader, tok, stories, index, stream


def select(stories, index, tok, stream, split='study', width=16):
    part = {'pilot': slice(512), 'study': slice(512, 4608), 'confirm': slice(4608, None)}[split]
    x = np.ascontiguousarray(stories[part, 96:96+width])
    panel = dict(x=x, story=index[part])
    if split == 'pilot':
        return panel
    freq = np.array(load(tok/'verified.json')['splits']['train']['frequencies'])
    groups = dict(full=x, middle=x[:, width//2-4:width//2+4].copy())
    hits = corpus_matches(stream, groups, freq)
    panel.update(seen=hits['full'], seen_mid=hits['middle'])
    assert (panel['seen'] <= panel['seen_mid']).all()
    return panel


def role_panel(tok, split='study'):
    return make(tok, split)


def sample(stream, steps, batch, seed, width=16):
    rng = np.random.default_rng(seed)
    starts = rng.integers(len(stream)-width+1, size=(steps, batch), dtype='i8')
    return starts, stream[starts.reshape(-1, 1) + np.arange(width)]


@torch.no_grad()
def cache(codec, ids, batch_size=2048):
    """GPU cache of frozen targets. During deployment only the parent is supplied."""
    key = torch.empty((len(ids), (ids.shape[1]-4)//4, 2, 256), device='cuda', dtype=torch.float16)
    for i in range(0, len(ids), batch_size):
        key[i:i+batch_size] = encode(codec, leaves(gpu(ids[i:i+batch_size]))).half()
    return key
