"""F166. Paired, unfiltered completions with a replay check on every byte."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from channel_model import ARMS, Reader
from crossed_graph import digest, write
from normalized_cost import device


PROMPTS = (
    'On her walk to the pond, Mia saw a little green frog with a hat.',
    'Ben made a red kite. A strong wind took it all the way up into a',
    '"Can I help?" asked Jo. Her dad gave her a bowl and a big spoon.',
    'The sun went down. Two little foxes hid under a tree and waited.',
)
PREFIX, LENGTH, TEMP = 64, 192, .8
FIRST_SEED = 16600


def uniforms():
    return torch.stack([
        torch.rand(LENGTH, dtype=torch.float64, generator=torch.Generator().manual_seed(FIRST_SEED+i))
        for i in range(len(PROMPTS))])


def sample(logits, noise):
    """Invert the full byte CDF, including bytes that are invalid in UTF-8."""
    cdf = (logits.double()/TEMP).softmax(-1).cumsum(-1)
    return (cdf <= noise[..., None]).sum(-1).clamp_max(255)


@torch.inference_mode()
def generate(model, noise):
    """Use a fixed input shape and let ordinary causal attention hide future bytes."""
    prompts = [list(p.encode()) for p in PROMPTS]
    assert all(len(p) == PREFIX for p in prompts)
    assert noise.shape == (len(prompts), LENGTH)
    seq = torch.zeros(len(prompts), PREFIX+LENGTH, device=noise.device, dtype=torch.long)
    seq[:, :PREFIX] = torch.tensor(prompts, device=noise.device)
    serial = torch.empty(len(prompts), LENGTH, 256, device=noise.device)
    changed = seq.clone()
    changed[:, PREFIX:] = 255
    first = model(changed)[:, PREFIX-1]
    for i in range(LENGTH):
        logits = model(seq)[:, PREFIX+i-1]
        if i == 0:
            assert torch.equal(first, logits), 'The first prediction depends on future bytes'
        serial[:, i] = logits
        seq[:, PREFIX+i] = sample(logits, noise[:, i])

    # Recompute all predictions in one call with the entire completed story.
    full = model(seq)[:, PREFIX-1:-1]
    assert torch.isfinite(full).all()
    error = (full.float()-serial).abs().max().item()
    assert error == 0., error
    assert torch.equal(sample(full, noise), seq[:, PREFIX:])
    rows = []
    for i, data in enumerate(seq[:, PREFIX:].cpu().tolist()):
        extra = bytes(data)
        rows.append(dict(prompt=PROMPTS[i], seed=FIRST_SEED+i, n=len(extra),
                         continuation=extra.decode(errors='replace'), hex=extra.hex(),
                         sha256=sha256(extra).hexdigest()))
    return dict(rows=rows, max_error=error, replayed=full.shape[0]*full.shape[1])


def load_fit(path, record, arm, seed, width, setup):
    assert (record['arm'], record['seed'], record['width']) == (arm, seed, width)
    assert record['setup'] == setup
    if record['status'] != 'complete':
        assert record['status'] in ('nonfinite', 'timeout', 'regression', 'bigram')
        return None
    assert record['step'] == 20000
    assert record['checkpoint'] == digest(path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert all(v.dtype == torch.float32 for v in state.values())
    model = Reader(arm, width)
    model.load_state_dict(state, strict=True)
    return model.eval()


def main(out, width):
    assert width in (1024, 2048)
    folder = out/str(width)
    info = json.loads((out/'setup.json').read_text())
    expected = info['devices'][str(width)]
    assert device(expected['name']) == expected
    for source in ('channel_model', 'story_normalized', 'crossed'):
        assert digest(Path(__file__).with_name(source+'.py')) == info['source'][source]
    draws = uniforms()
    result = dict(width=width, setup=digest(out/'setup.json'), device=expected,
                  sampler=digest(Path(__file__)), temperature=TEMP, max_bytes=LENGTH,
                  uniforms=sha256(draws.numpy().tobytes()).hexdigest(), fits={}, skipped={})
    noise = draws.cuda()
    for arm in ARMS:
        for seed in (1461, 1462):
            name = f'{arm}-{seed}'
            record = json.loads((folder/(name+'.json')).read_text())
            assert record['device'] == expected
            model = load_fit(folder/(name+'.pt'), record, arm, seed, width, result['setup'])
            if model is None:
                result['skipped'][name] = record['status']
                continue
            model.cuda()
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
                fit = generate(model, noise)
            result['fits'][name] = dict(sha=record['checkpoint'], **fit)
            print(width, name, 'replayed', fit['replayed'], 'max error', fit['max_error'])
            del model
    write(folder/'samples.json', result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F166 requires Python assertions enabled')
    main(Path(sys.argv[1]), int(sys.argv[2]))
