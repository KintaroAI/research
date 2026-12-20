"""Moving-average precision, initialization and continuous-routing checks for vm-00213."""
import numpy as np
import pytest
import torch

import slow_eval as E
import slow_model as M
import slow_switch as S


def test_half_life_and_trace(tmp_path):
    model = torch.nn.Linear(3, 2)
    slow = M.Slow(tmp_path / 'sample', 1)
    slow.start(model, 'digest', steps=7000)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for k, v in slow.state().items():
        assert torch.equal(before[k], v)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(2.)
    after = {k: v.clone() for k, v in model.state_dict().items()}
    for _ in range(7000):
        slow.advance()
    assert slow.count == 7000
    assert slow.value.dtype == torch.float64 and not slow.value.requires_grad
    for k, v in slow.state().items():
        assert torch.equal(model.state_dict()[k], after[k])
        torch.testing.assert_close(v, (after[k]+before[k])/2, atol=2e-7, rtol=0)
    expected = torch.cat([t.flatten() for t in after.values()])[slow.indices]
    torch.testing.assert_close(slow.trace, expected.expand_as(slow.trace))
    with pytest.raises(ValueError):
        slow.save(10000, 9380)


def test_slow_load_and_isolation(tmp_path):
    model = M.L.M.build(1)
    folder = tmp_path / 'Slow_s1'
    shadow = M.Slow(folder, 1)
    shadow.start(model, 'frozen', steps=1)
    with torch.no_grad():
        for k, p in enumerate(model.parameters()):
            p.add_(k+1.)
    shadow.advance()
    state = shadow.state()
    assert set(state) == set(model.state_dict())
    assert all(not torch.equal(v, model.state_dict()[k]) for k, v in state.items())
    info = dict(arm='Slow', seed=1, tick=60000, half=7000, base_sha256='frozen',
                updates=56280, state=state)
    M.L.C.save(folder / '60000.pt', info)
    loaded = E.load(folder, 1, 60000, 'frozen', 'cpu')
    assert not loaded.training
    torch.testing.assert_close(loaded.state_dict(), state, rtol=0, atol=0)
    for key, val in (('half', 7001), ('arm', 'Latest'), ('updates', 60000), ('base_sha256', 'other')):
        M.L.C.save(folder / '60000.pt', {**info, key: val})
        with pytest.raises(ValueError):
            E.load(folder, 1, 60000, 'frozen', 'cpu')


def fixture():
    pairs = np.full((500, 16, 2), -1, dtype=np.int8)
    pairs[23:] = [1, 19]
    return pairs


def test_visits_and_rank_have_distinct_meaning():
    pairs = fixture()
    pairs[48:] = pairs[48:, :, ::-1].copy()
    pairs[125:, 5] = [19, 6]
    pairs[149:, 5] = [19, 1]
    result = S.summarize(pairs)
    assert result['within']['steps'] == 404
    assert result['transition']['steps'] == 72
    for k in ['within', 'transition']:
        assert result[k]['changed'] == result[k]['any_pair'] == result[k]['watched'] == 1
        assert result[k]['active_set'] == 1
    assert result['max_active'] == 3 and result['min_active'] == 2
    with pytest.raises(ValueError):
        S.summarize(np.zeros_like(pairs))


def test_only_past_frames_drive_routing():
    torch.manual_seed(12)
    base = M.L.M.T.build('Dense', 1).eval()
    bank = M.L.M.build(1)
    frames = np.random.default_rng(12).integers(0, 256, (500, 64, 64), dtype=np.uint8)
    result = S.decisions(base, [bank, bank], frames)
    assert np.all(result['pairs'][0] == result['pairs'][1])
    assert np.all(result['pairs'][:, :23] == -1)
    with torch.no_grad():
        for t in (23, 125, 249, 499):
            history = base.codes(torch.from_numpy(frames[None, t-23:t+1]))
            draft = base.block_codes(history)
            _, (ids, gains), _, _ = bank(history, draft)
            np.testing.assert_array_equal(ids.numpy()[0], result['pairs'][0, t])
            np.testing.assert_allclose(gains.numpy()[0], result['gains'][0, t], atol=1.e-5)
