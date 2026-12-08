"""A tube through the past (task 00159, model.attn_tube): the table for the keys of earlier steps, what a token cannot
see, the C++ model and the GPU against the PyTorch reference, the dream's step, the checkpoint. The ring with a tube:
test_ring.py.

Requires libvmagent.so and torch (CPU) in the venv; the GPU tests libvmcuda.so and a GPU.
"""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_lib  # noqa: E402
import cuda_lib  # noqa: E402
from reference import torch_reference as ref  # noqa: E402
from test_model_reference import SMALL, compare_grads, seq_batch  # noqa: E402
from test_patch_tokens import store_rollout  # noqa: E402

UNI = dict(SMALL, patch=8, universal=1, bins=8)   # 32x32 frames: a 4x4 patch grid, 18 tokens a step
LIFE = dict(universal=1, img=64, patch=8, bins=32, gray=1, in_bins=1, uni_pyr=3, sum_thumb=1, age_key=1, uni_chan=1)
# the watching transformer's layout (configs/W1_discs.json): 87 tokens a step


def slots(cfg):
    """(kind, level, r, c) -> slot, and the table of slots."""
    t = ref.uni_slot_table(cfg)
    at = {(int(k), int(lv), int(r), int(c)): i for i, (k, lv, r, c) in enumerate(zip(t["kind"], t["level"], t["r"], t["c"]))}
    return at, t


@pytest.mark.parametrize("cfg", [dict(LIFE, attn_tube=1), dict(LIFE, attn_tube=3), dict(LIFE, attn_tube=5),
                                 dict(LIFE, attn_tube=15), dict(LIFE, uni_pyr=0, sum_thumb=0, attn_tube=3),
                                 dict(LIFE, uni_pyr=1, attn_tube=1), dict(LIFE, patch=16, uni_pyr=2, attn_tube=3),
                                 dict(UNI, attn_tube=1), dict(UNI, uni_pyr=2, sum_thumb=1, attn_tube=3),
                                 dict(UNI, img=16, attn_tube=1)],
                         ids=["life_1", "life_3", "life_5", "life_15", "life_no_summaries", "life_pyr1", "life_p16",
                              "small_1", "small_pyr_3", "tiny"])
def test_the_cpp_table_is_the_reference_table(cfg):
    a, b = agent_lib.attn_past(cfg), ref.attn_past(cfg)
    assert a.shape == b.shape == (ref.uni_dims(cfg)[0],) * 2
    assert (a == b).all()


def test_no_tube_no_table():
    assert agent_lib.attn_past(LIFE) is None and ref.attn_past(LIFE) is None
    assert ref.attn_past(dict(LIFE, attn_tube=0)) is None
    assert ref.attn_allow(dict(LIFE, attn_tube=3)) is None   # the reader's own step is not restricted


@pytest.mark.parametrize("W", [1, 3, 5])
def test_who_reads_everything_and_who_is_read_by_all(W):
    cfg = dict(LIFE, attn_tube=W)
    past = ref.attn_past(cfg)
    at, t = slots(cfg)
    nt = len(t["kind"])
    assert nt == 87
    assert past[:, 0].all() and past[:, nt - 1].all()            # the body and the move are read by every token
    assert past[nt - 1].all() and past[nt - 2].all()             # the move, and the token that predicts it, read all
    assert t["kind"][nt - 2] == 2 and t["level"][nt - 2] == 3    # (the whole frame's summary predicts the move)
    assert past[:, nt - 2].all()                                 # the whole frame's summary is read by every token
    assert past[:, at[(2, 2, 1, 1)]].all()                       # and the token that predicts it (the last 4x4 block's)
    assert past[nt - 3].all()                                    # so does the predictor of the whole frame's summary
    assert not past[:nt - 3].all(1).any()                        # every other token is restricted
    # a token reads its own slot of earlier steps (what that one predicted is what this one predicts)
    assert past[np.arange(nt), np.arange(nt)].all()
    # a wider tube reads all a narrower one does
    if W > 1:
        assert (past >= ref.attn_past(dict(LIFE, attn_tube=W - 2))).all()


def test_the_table_by_hand():
    """The token that predicts patch (2, 5) of the 8 x 8 grid, the slot of patch (2, 4): what it reads of an earlier step."""
    at, t = slots(dict(LIFE, attn_tube=1))
    nt = len(t["kind"])
    q = at[(1, 0, 2, 4)]
    assert q + 1 == at[(1, 0, 2, 5)]                              # row 2 has no summaries: (2, 4) is before (2, 5)

    def read(W):
        row = ref.attn_past(dict(LIFE, attn_tube=W))[q]
        got = {(int(t["kind"][k]), int(t["level"][k]), int(t["r"][k]), int(t["c"][k])) for k in np.flatnonzero(row)}
        return ({(r, c) for k, lv, r, c in got if k == 1}, {(lv, r, c) for k, lv, r, c in got if k == 2},
                {k for k, lv, r, c in got if k in (0, 3)})

    # W = 1: the patch itself, the patch that predicts it, and the last patch of its 2 x 2 block (it predicts that
    # block's summary); the summaries that hold it at each level, and the two that predict a summary holding it: the
    # 2 x 2 block's at the end of its 4 x 4 block, and the last 4 x 4 block's (it predicts the whole frame's).
    patches, sums, glob = read(1)
    assert patches == {(2, 5), (2, 4), (3, 5)}
    assert sums == {(1, 1, 2), (2, 0, 1), (3, 0, 0), (1, 1, 3), (2, 1, 1)}
    assert glob == {0, 3}
    # W = 3: the 3 x 3 patches around it (rows 1-3, columns 4-6), the patches that predict them (their left neighbours:
    # columns 3-5), and the last patches of the 2 x 2 blocks within a cell of it (they predict those blocks' summaries)
    patches, sums, glob = read(3)
    # of the left neighbours only (2, 3) is a predictor: after (1, 3) and (3, 3) come summaries, and those predict
    # (1, 4) and (3, 4)
    want = {(r, c) for r in (1, 2, 3) for c in (4, 5, 6)} | {(2, 3)} | {(1, 7), (3, 7)}
    assert patches == want
    # the 2 x 2 blocks within a cell (block rows 0-1, block columns 2-3), the 4 x 4 block (0, 1), the whole frame; the
    # summaries that predict patches (1, 4) and (3, 4): the 2 x 2 block (0, 1)'s and the 4 x 4 block (0, 0)'s; and the
    # last 4 x 4 block's, which predicts the whole frame's
    assert sums == {(1, 0, 2), (1, 0, 3), (1, 1, 2), (1, 1, 3), (2, 0, 1), (3, 0, 0), (1, 0, 1), (2, 0, 0), (2, 1, 1)}
    assert glob == {0, 3}
    assert nt == 87


def test_the_first_and_the_edge_tokens():
    """The body predicts patch (0, 0); nothing wraps at the frame's edge."""
    at, t = slots(dict(LIFE, attn_tube=3))
    past = ref.attn_past(dict(LIFE, attn_tube=3))
    row = past[0]                                                 # the body token: what it predicts is patch (0, 0)
    got = {(int(t["r"][k]), int(t["c"][k])) for k in np.flatnonzero(row) if t["kind"][k] == 1}
    # 2 x 2 at the corner, and (0, 7), which predicts (1, 0)
    assert got == {(0, 0), (0, 1), (1, 0), (1, 1), (0, 7)}
    assert not row[at[(1, 0, 7, 0)]] and not row[at[(1, 0, 7, 7)]] and not row[at[(1, 0, 0, 6)]]   # no wrap
    q = at[(1, 0, 3, 7)] - 1                                      # the token that predicts patch (3, 7), at the right edge
    got = {(int(t["r"][k]), int(t["c"][k])) for k in np.flatnonzero(past[q]) if t["kind"][k] == 1}
    assert (3, 0) not in got and (4, 0) not in got and (3, 6) in got and (3, 7) in got


@pytest.mark.parametrize("bad", [dict(attn_tube=2), dict(attn_tube=-1), dict(attn_tube=1, attn_split=2),
                                 dict(attn_tube=1, attn_win=1), dict(attn_tube=1, uni_sum=2),
                                 dict(attn_tube=1, uni_pyr=2, sum_thumb=1, sum_only=1),
                                 dict(attn_tube=1, uni_pyr=2, sum_thumb=1, band_n=4, band_k=0, band_cols=2),
                                 dict(attn_tube=1, state=1), dict(attn_tube=1, img_w=64),
                                 dict(attn_ages=2), dict(attn_ages=-1), dict(attn_tube=1, attn_ages=-2)])
def test_refused(bad):
    with pytest.raises(Exception):
        agent_lib.Agent(dict(UNI, **bad), seed=1)
    with pytest.raises(Exception):
        agent_lib.Agent(dict(SMALL, patch=8, pred_residual=1, attn_tube=1), seed=1)   # not the universal model


def test_what_a_token_cannot_see():
    """One layer, no summaries: the token that predicts patch (3, 1) of the last step does not change when a far patch
    of an earlier step changes, and does when a patch in its tube or the body does; without the tube it changes for
    all. The move's predictor sees the far patch. With summaries the far patch is seen through them (coarse far), and
    with two layers through the tokens of its own step that read it."""
    rng = np.random.default_rng(0)
    S, T, g, nt = 2, 3, 4, 18
    img = rng.integers(0, 256, (S, T, 32, 32, 3), dtype=np.uint8)
    drv = rng.random((S, T, 2)).astype(np.float32)
    act = rng.uniform(-1, 1, (S, T, 3)).astype(np.float32)
    es = np.zeros((S, T), bool)

    def out(cfg, im, dv):
        agent = agent_lib.Agent(cfg, seed=3)
        P = ref.params_from_flat(agent.params(), agent.param_layout(), cfg)
        agent.close()
        n = ref.uni_dims(cfg)[0]
        with torch.no_grad():
            return ref.forward_uni(P, cfg, im, dv, act, es)["h"].numpy().reshape(S, T, n, -1)

    def changed(cfg, im, dv, q):
        a, b = out(cfg, img, drv), out(cfg, im, dv)
        return np.abs(a[:, -1, q] - b[:, -1, q]).max() > 1e-9

    def flip(step, r, c):
        im = img.copy()
        im[:, step, 8 * r:8 * r + 8, 8 * c:8 * c + 8] = 255 - im[:, step, 8 * r:8 * r + 8, 8 * c:8 * c + 8]
        return im

    far, own, left, beside = flip(0, 0, 3), flip(0, 3, 1), flip(1, 3, 0), flip(0, 2, 2)
    body = drv.copy()
    body[:, 1, 0] = 1 - body[:, 1, 0]
    q = 1 + 3 * g + 0                                             # patch (3, 0): it predicts patch (3, 1)
    for in_bins in (0, 1):
        one = dict(UNI, n_layer=1, in_bins=in_bins, attn_tube=1)
        assert not changed(one, far, drv, q)
        assert changed(one, own, drv, q) and changed(one, left, drv, q) and changed(one, img, body, q)
        assert not changed(one, beside, drv, q)                   # (2, 2) is a cell away: outside a tube of 1
        assert changed(dict(one, attn_tube=3), beside, drv, q) and not changed(dict(one, attn_tube=3), far, drv, q)
        assert changed(dict(one, attn_tube=0), far, drv, q)
        assert changed(one, far, drv, nt - 2) and changed(one, far, drv, nt - 1)    # the move's predictor, the move
        # the last step's own frame is read whole (the tokens before the reader's): a change there is always seen
        now = flip(T - 1, 0, 3)
        assert changed(one, now, drv, q)
        # coarse far: with thumbnails the far patch is in a summary every token reads
        pyr = dict(one, uni_pyr=2, sum_thumb=1)
        at, _ = slots(pyr)
        assert changed(pyr, far, drv, at[(1, 0, 3, 0)])
        # two layers: tokens of the reader's own step read the far patch of the earlier one
        assert changed(dict(one, n_layer=2), far, drv, q)


CFGS = [dict(UNI, in_bins=1, attn_tube=1),
        dict(UNI, in_bins=1, uni_pyr=2, sum_thumb=1, attn_tube=3),
        dict(UNI, gray=1, bins=6, in_bins=1, uni_pyr=2, sum_thumb=1, age_key=1, uni_chan=1, attn_tube=1),
        dict(UNI, img=16, pred_img=16, ctx=4, attn_tube=1),                     # short windows: the short-block kernel
        dict(UNI, img=64, pred_img=32, patch=8, gray=1, in_bins=1, bins=32, uni_pyr=3, sum_thumb=1, age_key=1,
             uni_chan=1, attn_tube=3),
        # only some of the earlier steps (attn_ages): those 1, 2, 4 back; the last 2; the last 3 in a longer window
        dict(UNI, gray=1, bins=6, in_bins=1, uni_pyr=2, sum_thumb=1, age_key=1, uni_chan=1, attn_tube=1, attn_ages=-1),
        dict(UNI, in_bins=1, attn_tube=3, attn_ages=2),
        dict(UNI, gray=1, bins=6, in_bins=1, uni_pyr=2, sum_thumb=1, age_key=1, ctx=12, attn_tube=3, attn_ages=3)]
IDS = ["small_1", "small_pyr_3", "small_age_chan_1", "tiny_short_windows", "life_layout_3", "small_age_chan_1_log",
       "small_3_last2", "small_age_ctx12_3_last3"]


@pytest.mark.parametrize("cfg", CFGS, ids=IDS)
def test_cpu_loss_and_grads_match_reference(cfg):
    agent_lib.set_threads(4)
    agent = agent_lib.Agent(cfg, seed=7)
    c = agent.config
    T, N = 2 * c["ctx"], 3
    ro, data = store_rollout(agent, T=T, N=N, seed=3, p_done=0.2)   # episodes also start inside windows
    ids = [0, 2, 4, 5]
    pc = dict(agent_lib.DEFAULT_PPO, use_ppo=0)
    loss_cpp, _ = agent.debug_grads(ro, np.zeros(N, np.float32), pc, ids)
    P = ref.params_from_flat(agent.params(), agent.param_layout(), c)
    z = np.zeros((T, N))
    batch = seq_batch(data, ids, c["ctx"], N, z, z, c["img"] // c["pred_img"])
    loss_ref, _ = ref.ppo_loss(P, c, pc, batch)
    loss_ref.backward()
    assert abs(loss_cpp - loss_ref.item()) < 1e-4 * max(1.0, abs(loss_ref.item())), (loss_cpp, loss_ref.item())
    worst = compare_grads(agent, P)[0][0]
    P0 = ref.params_from_flat(agent.params(), agent.param_layout(), c)    # the tube is applied: the C++ gradients are
    loss_full, _ = ref.ppo_loss(P0, dict(c, attn_tube=0, attn_ages=0), pc, batch)   # far from the one without
    loss_full.backward()
    with pytest.raises(AssertionError):
        compare_grads(agent, P0, tol=max(10 * worst, 1e-5))
    agent.close()


@pytest.mark.skipif(not cuda_lib.available(), reason="libvmcuda.so not built")
@pytest.mark.parametrize("cfg", CFGS, ids=IDS)
def test_gpu_loss_and_grads_match_reference(cfg):
    from test_cuda_model import PC, _ref_flat_grads, compare, cuda_batch
    agent = agent_lib.Agent(cfg, seed=4)
    c = agent.config
    N, T = 4, 2 * c["ctx"]
    ro, data = store_rollout(agent, T=T, N=N, seed=2, p_done=0.12)
    ids = [0, 2, 3, 5, 6]
    m = cuda_lib.CudaModel(agent)
    m.set_batch(*cuda_batch(agent, data, ids, N))
    st, g = m.loss_and_grads(PC), m.grads().copy()
    z = np.zeros((T, N))
    want_l, want_g = _ref_flat_grads(agent, seq_batch(data, ids, c["ctx"], N, z, z, c["img"] // c["pred_img"]))
    assert abs(st["loss"] - want_l) < 1e-4 * max(1.0, abs(want_l)), (st["loss"], want_l)
    compare(agent, want_g, g, 1e-4)
    m.close()
    agent.close()


@pytest.mark.skipif(not cuda_lib.available(), reason="libvmcuda.so not built")
@pytest.mark.parametrize("cfg", CFGS[:3] + CFGS[4:], ids=IDS[:3] + IDS[4:])
def test_gpu_forward_is_the_cpu_forward(cfg):
    """Every token's predicted values on the GPU against the C++ model's, with episode starts inside the windows."""
    rng = np.random.default_rng(5)
    agent = agent_lib.Agent(cfg, seed=6)
    c = agent.config
    S, T = 3, c["ctx"]
    nt, V, K = ref.uni_dims(c)
    img = rng.integers(0, 256, (S, T, c["img"], c["img"], 3), dtype=np.uint8)
    drv = rng.random((S, T, 2)).astype(np.float32)
    act = rng.uniform(-1, 1, (S, T, 3)).astype(np.float32)
    act[..., 2] = (act[..., 2] > 0).astype(np.float32)
    es = np.zeros((S, T), np.uint8)
    es[1, 3] = 1
    m = cuda_lib.CudaModel(agent)
    got, want = m.forward_uni(img, drv, act, es, next_body=True), agent.forward_uni(img, drv, act, es, next_body=True)
    for k in ("values", "move_probs", "next_body"):
        np.testing.assert_allclose(got[k], want[k], atol=2e-4, err_msg=k)
    plain = agent_lib.Agent(dict(c, attn_tube=0, attn_ages=0), seed=6)
    without = cuda_lib.CudaModel(plain)
    far = np.abs(without.forward_uni(img, drv, act, es)["values"] - want["values"]).max()
    near = np.abs(got["values"] - want["values"]).max()
    assert far > max(20 * near, 1e-5), (far, near)                # the tube is applied
    without.close()
    plain.close()
    m.close()
    agent.close()


def test_checkpoint_keeps_the_tube(tmp_path):
    agent = agent_lib.Agent(dict(UNI, uni_pyr=2, sum_thumb=1, attn_tube=3, attn_ages=-1), seed=2)
    path = str(tmp_path / "a.bin")
    agent.save(path)
    b = agent_lib.Agent(path=path)
    assert b.config["attn_tube"] == 3 and b.config["uni_pyr"] == 2 and b.config["attn_ages"] == -1
    agent.close()
    b.close()
    agent = agent_lib.Agent(dict(UNI), seed=2)                    # and none where there is none
    agent.save(path)
    b = agent_lib.Agent(path=path)
    assert b.config["attn_tube"] == 0 and b.config["attn_ages"] == 0
    agent.close()
    b.close()


def test_the_ages():
    assert ref.attn_ages(dict(attn_ages=0), 8) is None and ref.attn_ages(dict(), 8) is None
    assert ref.attn_ages(dict(attn_ages=3), 8).tolist() == [True, True, True, True, False, False, False, False]
    assert np.flatnonzero(ref.attn_ages(dict(attn_ages=-1), 40)).tolist() == [0, 1, 2, 4, 8, 16, 32]


def test_what_a_token_cannot_see_by_age():
    """One layer, no summaries, a tube of 1: the token that predicts patch (3, 1) of the last of 6 steps sees that patch
    of the step 1 back and 2 back, and of the step 3 back only if every age is read; with the ages 1, 2, 4, ... it
    sees 4 back and not 3 or 5; the last step's predictor of the move reads by age too."""
    rng = np.random.default_rng(0)
    S, T, g, nt = 2, 6, 4, 18
    img = rng.integers(0, 256, (S, T, 32, 32, 3), dtype=np.uint8)
    drv = rng.random((S, T, 2)).astype(np.float32)
    act = rng.uniform(-1, 1, (S, T, 3)).astype(np.float32)
    es = np.zeros((S, T), bool)

    def out(cfg, im):
        agent = agent_lib.Agent(cfg, seed=3)
        P = ref.params_from_flat(agent.params(), agent.param_layout(), cfg)
        agent.close()
        with torch.no_grad():
            return ref.forward_uni(P, cfg, im, drv, act, es)["h"].numpy().reshape(S, T, nt, -1)

    def sees(cfg, back, q=1 + 3 * g + 0):
        im = img.copy()
        im[:, T - 1 - back, 24:32, 8:16] = 255 - im[:, T - 1 - back, 24:32, 8:16]    # patch (3, 1), `back` steps back
        return np.abs(out(cfg, img)[:, -1, q] - out(cfg, im)[:, -1, q]).max() > 1e-9

    one = dict(UNI, n_layer=1, in_bins=1, attn_tube=1)
    assert all(sees(one, b) for b in (1, 2, 3, 4, 5))
    last2 = dict(one, attn_ages=2)
    assert sees(last2, 1) and sees(last2, 2) and not sees(last2, 3) and not sees(last2, 5)
    log = dict(one, attn_ages=-1)
    assert sees(log, 1) and sees(log, 2) and not sees(log, 3) and sees(log, 4) and not sees(log, 5)
    assert sees(log, 4, q=nt - 2) and not sees(log, 3, q=nt - 2) and not sees(log, 5, q=nt - 1)


# ---- stage 2: only the tube's pairs computed (the GPU's default), against the masked dense attention ----

def _both(cfg, call):
    """call(model) with the tube's pairs only and with every pair computed and masked."""
    agent = agent_lib.Agent(cfg, seed=4)
    out = []
    for dense in (False, True):
        m = cuda_lib.CudaModel(agent)
        assert m.tube_dense(dense)
        out.append(call(agent, m))
        m.close()
    agent.close()
    return out


@pytest.mark.skipif(not cuda_lib.available(), reason="libvmcuda.so not built")
@pytest.mark.parametrize("cfg", CFGS, ids=IDS)
def test_only_the_tubes_pairs_gives_the_dense_gradients(cfg):
    from test_cuda_model import PC, cuda_batch

    def call(agent, m):
        c = agent.config
        N, T = 4, 2 * c["ctx"]
        ro, data = store_rollout(agent, T=T, N=N, seed=2, p_done=0.12)   # episodes also start inside windows
        m.set_batch(*cuda_batch(agent, data, [0, 2, 3, 5, 6], N))
        st = m.loss_and_grads(PC)
        return st["loss"], m.grads().copy(), agent.param_layout()

    (l0, g0, lay), (l1, g1, _) = _both(cfg, call)
    assert abs(l0 - l1) < 1e-5 * max(1.0, abs(l1)), (l0, l1)
    # tensor by tensor: a tolerance over the whole flat vector is set by the largest tensor and would pass a wrong
    # gradient of the age keys (wpe) or of the queries and keys, which are small beside the heads'
    for name, off, size in lay:
        x, y = g0[off:off + size].astype(np.float64), g1[off:off + size].astype(np.float64)
        ny = np.linalg.norm(y)
        assert np.linalg.norm(x - y) <= 2e-5 * ny + 1e-12, (name, np.linalg.norm(x - y), ny)
    assert not np.array_equal(g0, g1)   # two computations (the sums in another order), not one


@pytest.mark.skipif(not cuda_lib.available(), reason="libvmcuda.so not built")
@pytest.mark.parametrize("cfg", [CFGS[2], CFGS[5], dict(UNI, in_bins=1, ctx=5, attn_tube=1)],
                         ids=["small_age_chan_1", "small_age_chan_1_log", "small_ctx5_1"])
def test_the_tubes_pairs_after_a_dense_pass_in_the_same_buffers(cfg):
    """The scratch buffers are shared by every model of a process. A dense model and a sparse one of the same weights
    live together; for batches with other episode starts the dense pass comes first (it leaves weights everywhere in the
    attention buffer), then the sparse pass of the same batch. The sparse kernels must set what lies before a context's
    start to zero themselves: the keys' side of the backward reads those cells."""
    from test_cuda_model import PC, cuda_batch
    agent = agent_lib.Agent(cfg, seed=4)
    P = agent.params()
    for name, off, size in agent.param_layout():
        if name in ("qkvw", "attprojw", "wpe"):
            P[off:off + size] *= 4.0                               # an untrained model barely attends
    agent.params_changed()
    c = agent.config
    ms, md = cuda_lib.CudaModel(agent), cuda_lib.CudaModel(agent)
    assert ms.tube_dense(False) and md.tube_dense(True)
    N, T = 4, 2 * c["ctx"]
    for seed, p_done in ((2, 0.12), (3, 0.3), (4, 0.0), (5, 0.5)):
        ro, data = store_rollout(agent, T=T, N=N, seed=seed, p_done=p_done)
        b = cuda_batch(agent, data, [0, 2, 3, 5, 6], N)
        md.set_batch(*b)
        md.loss_and_grads(PC)
        gd = md.grads().copy()
        ms.set_batch(*b)
        ms.loss_and_grads(PC)
        gs = ms.grads().copy()
        for name, off, size in agent.param_layout():
            x, y = gs[off:off + size].astype(np.float64), gd[off:off + size].astype(np.float64)
            ny = np.linalg.norm(y)
            assert np.linalg.norm(x - y) <= 1e-4 * ny + 1e-12, (seed, name, np.linalg.norm(x - y), ny)
    ms.close()
    md.close()
    agent.close()


@pytest.mark.skipif(not cuda_lib.available(), reason="libvmcuda.so not built")
@pytest.mark.parametrize("cfg", CFGS[:3] + CFGS[4:], ids=IDS[:3] + IDS[4:])
def test_only_the_tubes_pairs_gives_the_dense_forward(cfg):
    """The whole forward, a window shorter than ctx, and the dream's step, with an episode start inside."""

    def call(agent, m):
        c = agent.config
        res = []
        for T in (c["ctx"], c["ctx"] - 3):
            S = 3
            img = np.random.default_rng(T).integers(0, 256, (S, T, c["img"], c["img"], 3), dtype=np.uint8)
            drv = np.random.default_rng(T + 1).random((S, T, 2)).astype(np.float32)
            act = np.zeros((S, T, 3), np.float32)
            es = np.zeros((S, T), np.uint8)
            es[1, 2] = 1
            o = m.forward_uni(img, drv, act, es, next_body=True)
            res += [o["values"], o["move_probs"], o["next_body"]]
            st = m.forward_uni_step(img, drv, act, es, T - 1, mode=2)
            res += [st["values_t"], st["next_body"]]
        return res

    a, b = _both(cfg, call)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, atol=2e-5)
    assert any(not np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.skipif(not cuda_lib.available(), reason="libvmcuda.so not built")
@pytest.mark.parametrize("dense", [False, True], ids=["the_tubes_pairs", "masked_dense"])
def test_what_the_dreams_step_cannot_see(dense):
    """The dream's step on the GPU (forward_uni_step, what the exam's dream is made of), one layer, no summaries: the
    token that predicts patch (3, 1) of the last step is the same to the last bit when a far patch of an earlier step
    changes, and changes when a patch in its tube does; with a tube of 3 the patch a cell away is read too; without a
    tube the far patch is read; the far patch of the step's own frame is always read."""
    rng = np.random.default_rng(0)
    S, T, g = 2, 3, 4
    img = rng.integers(0, 256, (S, T, 32, 32, 3), dtype=np.uint8)
    drv = rng.random((S, T, 2)).astype(np.float32)
    act = np.zeros((S, T, 3), np.float32)
    es = np.zeros((S, T), np.uint8)
    q = 1 + 3 * g + 0                                             # patch (3, 0): it predicts patch (3, 1)

    def flip(step, r, c):
        im = img.copy()
        im[:, step, 8 * r:8 * r + 8, 8 * c:8 * c + 8] = 255 - im[:, step, 8 * r:8 * r + 8, 8 * c:8 * c + 8]
        return im

    def moved(cfg, im):
        agent = agent_lib.Agent(cfg, seed=3)
        m = cuda_lib.CudaModel(agent)
        if cfg.get("attn_tube"):
            assert m.tube_dense(dense)
        a = m.forward_uni_step(img, drv, act, es, T - 1, mode=0)["values_t"][:, q].copy()
        b = m.forward_uni_step(im, drv, act, es, T - 1, mode=0)["values_t"][:, q].copy()
        m.close()
        agent.close()
        return float(np.abs(a - b).max())

    far, own, beside = flip(0, 0, 3), flip(0, 3, 1), flip(0, 2, 2)
    one = dict(UNI, n_layer=1, in_bins=1, attn_tube=1)
    assert moved(one, far) == 0.0 and moved(one, beside) == 0.0
    assert moved(one, own) > 1e-7
    assert moved(one, flip(T - 1, 0, 3)) > 1e-7                  # the last step's own frame is read whole
    three = dict(one, attn_tube=3)
    assert moved(three, far) == 0.0 and moved(three, beside) > 1e-7
    assert moved(dict(one, attn_tube=0), far) > 1e-7
    assert moved(dict(one, attn_ages=1), flip(1, 3, 1)) > 1e-7 and moved(dict(one, attn_ages=1), own) == 0.0   # two steps back


@pytest.mark.skipif(not cuda_lib.available(), reason="libvmcuda.so not built")
@pytest.mark.parametrize("cfg", [CFGS[2], dict(CFGS[2], attn_tube=3)], ids=["small_age_chan_1", "small_age_chan_3"])
def test_a_step_mask_with_a_tube_matches_the_reference(cfg):
    """With a step mask (task 00089: a missed step is no key) a tube model takes the masked dense attention, whose mask
    knows both; the loss and the gradients are the reference's."""
    from test_cuda_model import _ref_flat_grads, compare
    from test_outage import a_mask, batches, gpu_loss
    agent = agent_lib.Agent(cfg, seed=4)
    b, batch = batches(agent)
    mask = a_mask(*b[0].shape[:2])
    st, g = gpu_loss(agent, b, mask)
    want_l, want_g = _ref_flat_grads(agent, dict(batch, step_mask=mask.astype(bool)))
    assert abs(st["loss"] - want_l) < 1e-4 * max(1.0, abs(want_l))
    compare(agent, want_g, g, 1e-4)
    l0, _ = _ref_flat_grads(agent, batch)
    assert abs(want_l - l0) > 1e-3 * abs(l0)                       # the mask mattered
    agent.close()
