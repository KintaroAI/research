"""Synthetic handoffs, edge counts, component membership and proximity tests."""
import json

import numpy as np
import pytest

import coop_tracking as C


def geometry(xy, visible=None, future=None):
    xy = np.asarray(xy)
    if visible is None:
        visible = np.ones(xy.shape[:-1])
    if future is None:
        future = np.ones_like(visible[:, :, -1], dtype=bool)
    tile, clear = C.T.centers(xy, visible)
    idx = C.T.Index(tile, clear, xy[:, :, -1], future)
    return idx, C.cases(xy, visible, idx)


def test_near_inclusive_distance_and_targets_counted_once():
    # The first triple has two close pairs and one far pair. All three
    # targets have a close neighbor. The second uses a diagonal >16 pixels.
    xy = np.array([[[[[8, 8], [24, 8], [40, 8]]],
                    [[[8, 8], [21, 21], [56, 8]]]]])
    future = np.array([[[True, False, True], [True, True, True]]])
    _, geo = geometry(xy, future=future)
    counts = C.counts(geo)
    assert counts["near_pair"] == counts["near_component"] == [2]
    assert counts["far_pair"] == counts["far_component"] == [4]
    # The now-ineligible middle object still determines its neighbors' distances.
    assert counts["near16"] == [2] and counts["far16"] == [3]
    assert not (geo.masks["near16"] & geo.masks["far16"]).any()


def test_exclude_ambiguous_or_occluded_centers():
    xy = np.array([[[[[5, 5], [13, 13], [21, 13]]],
                    [[[8, 8], [24, 8], [48, 8]]]]])
    visible = np.ones(xy.shape[:-1])
    visible[0, 1, 0, 1] = 48/49
    _, geo = geometry(xy, visible)
    counts = C.counts(geo)
    # No two qualifying centers in the first, just the far pair in the second.
    assert counts["near_pair"] == [0] and counts["near16"] == [0]
    assert counts["far_pair"] == [1] and counts["far16"] == [2]


def test_split_crosses_one_pixel_at_an_edge_or_four_edges_at_a_corner():
    xy = np.array([[[[[15, 15], [29, 8], [44, 40]]]]])
    _, geo = geometry(xy)
    counts = C.counts(geo)
    assert counts["split_edge"] == [5] and counts["split_object"] == [2]
    picked = geo.edges[geo.masks["split_edge"]]
    assert set(zip(picked//16, picked % 16)) == {(0, 1), (0, 4), (1, 5), (4, 5), (1, 2)}
    # Four tiles around the corner agree except tile 5. The straight split
    # agrees. Two of the four edges at the corner agree.
    labels = np.arange(16)
    labels[[1, 2, 4]] = 0
    relation = (labels[:, None] == labels[None, :])[None, None, None, None]
    rates = C.agreement(relation, geo)
    assert rates == pytest.approx(dict(split_edge=.6, split_object=.5, near_pair=1, far_pair=0))
    _, occluded = geometry(xy, np.array([[[[.99, 1., 1.]]]]))
    assert C.counts(occluded)["split_edge"] == [1]


def synthetic():
    xy = np.zeros((4, 128, 6, 3, 2), dtype=int)
    xy[..., 0, 0] = [15, 25, 38, 55, 38, 25]
    xy[..., 0, 1] = 15
    xy[..., 1, :] = [24, 24]
    xy[..., 2, :] = [56, 56]
    idx, geo = geometry(xy)
    paths = np.zeros((4, 6, 128, 8, 16, 2), dtype=np.uint8)
    # Invalid blank and seen assignments must be ignored. Each tile has its
    # own pair on the unseen assignments, with order reversed every other grid.
    paths[:, 3:, :, :6, :, 0] = np.arange(16)
    paths[:, 3:, :, :6, :, 1] = 19
    paths[:, 3:, :, 1:6:2] = paths[:, 3:, :, 1:6:2, :, ::-1]
    truth = np.full((4, 6, 128, 3, 3, 2), -1.)
    truth[:, 3, :, 1, 0] = idx.xy16[:, :, 0]
    hit = truth[..., 0] >= 0
    return idx, geo, dict(paths=paths, xy=truth, hit=hit, eligible=np.ones_like(hit))


def test_reject_choices_disagreeing_inside_a_component(tmp_path):
    _, geo, data = synthetic()
    path = tmp_path / "forecast.npz"
    np.savez_compressed(path, **data)
    group = np.ones((4, 3, 128, 6, 16, 16), dtype=bool)
    with pytest.raises(ValueError, match="within a component"):
        C.read(path, "Coop", geo, group, {})


def test_four_arms_report_and_distinct_sources_of_agreement(tmp_path, monkeypatch):
    idx, geo, data = synthetic()
    graph = np.broadcast_to(np.eye(16, dtype=bool), (4, 3, 128, 6, 16, 16))
    monkeypatch.setattr(C.T, "index", lambda: idx)
    monkeypatch.setattr(C, "inputs", lambda _: (geo, graph))
    np.savez_compressed(tmp_path / "distinct.npz", **data)
    data["paths"][..., 0::2, :] = [15, 19]
    data["paths"][..., 1::2, :] = [19, 15]
    np.savez_compressed(tmp_path / "equal.npz", **data)
    out, prev, motion = (tmp_path / name for name in ("coop", "prev", "motion"))
    for arm, root in (("Dense", prev), ("Fixed", prev), ("Persist", motion), ("Coop", out)):
        for seed in (1, 2):
            folder = root / f"{arm}_s{seed}"
            folder.mkdir(parents=True)
            for tick in C.T.SAVES:
                key = "equal" if tick == 35000 and arm == "Coop" else "distinct"
                (folder / f"forecast_{tick}.npz").symlink_to(tmp_path / f"{key}.npz")
    C.analyze(out, prev, motion)
    tracking = json.loads((out / "tracking.json").read_text())
    report = json.loads((out / "cooperation.json").read_text())
    assert report["runs"].keys() == tracking["runs"].keys()
    assert len(report["runs"]) == 8
    for name, record in report["runs"].items():
        scores = record["mean"]
        assert scores["near16"] == pytest.approx(1/6)
        assert scores["far16"] == 0
        if name.startswith("Dense"):
            assert len(scores) == 2
        elif name.startswith("Coop"):
            for metric, component in C.COMPONENT.items():
                assert scores[component] == 0
                assert scores[metric] == pytest.approx(1/6)
                assert record["by_save"]["35000"][metric] == 1
            assert tracking["runs"][name]["mean"]["pooled4"]["cross"]["adjusted"] == 0
        else:
            assert len(scores) == 6 and scores["near_pair"] == 0
