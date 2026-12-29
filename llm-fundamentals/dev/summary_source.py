"""Verified frozen source, first-level compressor and two independent readouts."""

import hashlib
from pathlib import Path
import numpy as np
import torch

from crossed_graph import digest, write
import latent_message as sender
import latent_recipient as recipient
import search_routes as audit

SPECS = sender.SPEC.parent
T = sender.T
# Pin the immutable upstream results and fixture as well as checking the
# checkpoint recorded by each result. F190's original run used another GPU.
F190 = 'daa89498969a58ac1fe711d727179defe6721dfe236d68b6a5e3cbad1df21d6a'
F191 = 'de278fa3c0d7d908cbd39d2ff6e60304aa33dbbe2a706539a8f2bf1cbeecc888'
F194 = '21e76cabcf096ad9560ffb6916e583959969287e3c6e00c87ddb45c3748e8148'


def load(spec, driver, cache, archive, codec_path, recipient_path, phrases):
    if not __debug__:
        raise RuntimeError('Keep assertions on')
    assert digest(spec.with_suffix('.md')) == audit.load(spec)['plan_sha256']
    assert torch.cuda.device_count() == 1 and '3090' in torch.cuda.get_device_name()
    torch.use_deterministic_algorithms(True)
    assert torch.get_float32_matmul_precision() == 'highest'
    with (cache/'train.bin').open('rb') as raw:
        assert hashlib.file_digest(raw, 'sha256').hexdigest() == sender.TRAIN
    for name in audit.STREAM:
        audit.inputs(cache, archive, name)
    assert digest(phrases/'direct.json') == F194
    for folder, sha in ((codec_path, F190), (recipient_path, F191)):
        assert digest(folder/'verified.json') == sha
        result = audit.load(folder/'verified.json')
        assert result['decision'] == 'success' and result['setup'] == digest(folder/'setup.json')
        assert result['results']['Ordered']['weights'] == digest(folder/'Ordered.pt')
    model = audit.frozen(archive, sender.SEED)
    first, ckpt = sender.load(codec_path/'Ordered.pt')
    readout = recipient.init()
    saved = torch.load(recipient_path/'Ordered.pt', weights_only=True, map_location='cpu')
    assert ckpt['kind'] == saved['kind'] == 'Ordered'
    readout.load_state_dict(saved['weights'])
    readout = readout.cuda().eval().requires_grad_(False)
    first.requires_grad_(False)
    assert all(not p.requires_grad for m in (model, first, readout) for p in m.parameters())
    info = dict(spec_sha256=digest(spec), training=sender.TRAIN, stream=audit.STREAM,
                source=audit.WEIGHTS[sender.SEED], codec=F190, recipient=F191, direct=F194,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                driver=digest(Path(driver)), common=digest(Path(__file__)),
                code=audit.sources('latent_codec', 'latent_message', 'latent_recipient',
                                   'crossed', 'crossed_graph', 'search_routes', 'search_reader',
                                   'story_normalized', 'check_story_depth'))
    return info, (model, first, readout, ckpt['mu'], ckpt['scale'])


def observations(spec, values):
    """Bind checks by metric and group to guard against mismatched units."""
    rules = audit.load(spec)
    result = []
    for gate in rules['input']+rules['control']+rules['measurement']:
        k = gate['metric'], gate['group']
        v, n = values[k]
        assert np.isfinite(v)
        result.append(dict(metric=k[0], group=k[1], value=float(v), count=int(n)))
    assert len(result) == len(values)
    return result


def persist(path, arrays, verify):
    if not verify:
        np.savez(path, **arrays)
    with np.load(path) as saved:
        assert set(saved.files) == set(arrays)
        for name, value in arrays.items():
            np.testing.assert_array_equal(value, saved[name])
    return digest(path)


def done(out, obj, verify):
    if verify:
        assert audit.load(out/'scores.json') == obj
    write(out/('verified.json' if verify else 'scores.json'), obj)
    print('verify' if verify else 'run', obj['decision'], flush=True)
