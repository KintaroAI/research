"""F173. Read the four F166 prompts with paired sampling noise after verification."""
from hashlib import sha256
from pathlib import Path
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import channel_samples as sampler
from channel_model import Reader
from channel_clock import WIDTH, GPU, read, HERE
from crossed_graph import digest, write
from normalized_cost import device
from show_channel_stories import check_samples


def inputs(out, base):
    info, run = read(out/'setup.json'), read(out/'verified.json')
    assert run['prior'] == info['f166'] == digest(base/'verified.json')
    assert run['setup'] == digest(out/'setup.json')
    assert run['width'] == WIDTH and run['device'] == info['device']
    assert run['source']['channel_clock'] == info['driver'] == digest(HERE/'channel_clock.py')
    for source in ('channel_model', 'story_normalized', 'crossed'):
        assert digest(HERE/(source+'.py')) == info['reader'][source]
    old = read(base/'verified.json')
    samples = read(base/str(WIDTH)/'samples.json')
    source = digest(Path(sampler.__file__))
    check_samples(samples, old['widths'][str(WIDTH)], old['setup'], source)
    draws = sampler.uniforms()
    assert sha256(draws.numpy().tobytes()).hexdigest() == samples['uniforms']
    result = dict(width=WIDTH, setup=run['setup'], device=info['device'], sampler=source,
                  driver=digest(Path(__file__)), verified=digest(out/'verified.json'),
                  temperature=sampler.TEMP, max_bytes=sampler.LENGTH, uniforms=samples['uniforms'],
                  fits={}, skipped={})
    return run, samples, draws, result


def load_model(folder, key, fit):
    assert key == f"{fit['arm']}-{fit['seed']}" and fit['width'] == WIDTH
    assert fit['status'] == 'complete' and fit['step'] > 0
    assert digest(folder/(key+'.json')) == fit['record']
    file = folder/(key+'.pt')
    assert digest(file) == fit['checkpoint']
    model = Reader(fit['arm'], WIDTH)
    weights = torch.load(file, map_location='cpu', weights_only=True)
    assert all(w.dtype == torch.float32 for w in weights.values())
    model.load_state_dict(weights, strict=True)
    return model.eval()


def main(out, base):
    run, reference, draws, result = inputs(out, base)
    assert device(GPU) == run['device']
    noise = draws.cuda()
    for key, fit in run['fits'].items():
        if fit['status'] != 'complete':
            result['skipped'][key] = fit['status']
            continue
        folder = base/str(WIDTH) if fit['arm'] == 'Dense' else out
        model = load_model(folder, key, fit).cuda()
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
            row = sampler.generate(model, noise)
        result['fits'][key] = dict(sha=fit['checkpoint'], **row)
        if fit['arm'] == 'Dense':
            assert result['fits'][key] == reference['fits'][key]
        print(key, 'replayed', row['replayed'], 'max error', row['max_error'])
        del model
    check_samples(result, run, run['setup'], result['sampler'])
    write(out/'samples.json', result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F173 requires Python assertions')
    main(*map(Path, sys.argv[1:]))
