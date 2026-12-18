"""Task 00204. Transition arithmetic, control parity and exact CPU resumption."""
import copy
import json

import pytest

torch = pytest.importorskip("torch")
import consolidation as C
import rehearsal as R


SMALL = dict(code=4, depth=2, d_model=16, layers=1, heads=2, batch=3)
CPU = torch.device("cpu")


def eq(left, right):
    torch.testing.assert_close(left, right, atol=0, rtol=0)


def test_only_old_changes_transfer():
    model = torch.nn.Linear(3, 2, bias=False, dtype=torch.float64)
    split = C.Split(model, .25, .5)
    w = model.weight.detach().clone()
    for k in (1., 2., -1., 0.):
        slow, fast = split.slow[0].clone(), split.fast[0].clone()
        split.before()
        with torch.no_grad():
            model.weight.add_(k)
        split.after()
        torch.testing.assert_close(split.slow[0], slow + .125*fast)
        torch.testing.assert_close(split.fast[0], .375*fast + k)
        torch.testing.assert_close(model.weight, slow + .5*fast + k)
        split.check()
    assert not torch.equal(w, split.slow[0])
    for value in (-.1, 1.01):
        with pytest.raises(ValueError):
            C.Split(model, value)


def test_no_decay_cancels_transfer():
    torch.manual_seed(22)
    w = torch.nn.Linear(3, 3)
    models = [copy.deepcopy(w) for _ in range(3)]
    opts = [torch.optim.AdamW(m.parameters(), .001, weight_decay=0) for m in models]
    split = [None, C.Split(models[1], .1, 1.), C.Split(models[2], .9, 1.)]
    for _ in range(18):
        x = torch.randn(2, 3)
        for m, opt, s in zip(models, opts, split):
            if s:
                s.before()
            opt.zero_grad()
            m(x).square().mean().backward()
            opt.step()
            if s:
                s.after()
                s.check()
        for m in models[1:]:
            torch.testing.assert_close(m.state_dict(), models[0].state_dict(), atol=2e-7, rtol=0)


@pytest.fixture(scope="module")
def prefix(tmp_path_factory):
    root = tmp_path_factory.mktemp("switch")
    R.life(root, 1, "Court", length=40, save_every=10, log_every=10, device="cpu", model_cfg=SMALL)
    return root


def start(prefix, arm):
    return C.start(prefix, "Court", arm, 1, CPU, 40, prefix_length=40, cfg=SMALL)


@pytest.mark.parametrize("arm", C.ARMS)
def test_exact_resume_and_saved_models(arm, prefix, tmp_path):
    run = C.life(tmp_path, prefix, "Court", arm, 1, device="cpu", steps=(32, 36),
                 log_every=12, prefix_length=40, cfg=SMALL)
    model, opts, split, stream, _ = C.resume(run / "training.pt", CPU, 40)
    ref, ref_opts, ref_split, ref_stream, _ = start(prefix, arm)
    eq(model.state_dict(), C.L.load(run / "ckpt_00000036.pt").state_dict())
    if split:
        eq(split.slow_state(model), C.L.load(run / "slow/ckpt_00000036.pt").state_dict())
        old = C.L.load(run / "ckpt_00000000.pt").state_dict()
        eq(C.L.load(run / "slow/ckpt_00000032.pt").state_dict(), old)
        assert any(not torch.equal(v, old[k]) for k, v in split.slow_state(model).items()) == (arm=="Constant")
    for _ in range(40):
        C.tick(ref, ref_opts, ref_split, ref_stream)
    for _ in range(4):
        C.tick(model, opts, split, stream)
    eq(model.state_dict(), ref.state_dict())
    if split:
        eq(split.tensors(), ref_split.tensors())
    assert stream.record() == ref_stream.record()
    for a,b in zip(opts, ref_opts):
        eq(a.state_dict(), b.state_dict())
    if arm=="Ordinary":
        ordinary, op = R.life(prefix, 1, "Court0", length=40, save_every=10, log_every=10,
                              device="cpu", model_cfg=SMALL)
        eq(model.state_dict(), ordinary.state_dict())
        for a,b in zip(opts, op):
            eq(a.state_dict(), b.state_dict())
        original = json.loads((prefix / "Court0_s1/streams.json").read_text())["discs"]
        assert all(original[k] == v for k,v in stream.record().items())


def test_wrong_source_rejected(prefix, tmp_path):
    folder = tmp_path / "Court_s1"
    folder.mkdir()
    (folder / "switch.pt").write_bytes(b"no")
    (folder / "switch.sha256").write_text("wrong")
    with pytest.raises(ValueError, match="checksum"):
        start(tmp_path, "Decay")
