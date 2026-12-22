"""Independent coverage and attribution checks for delayed routing memory."""
import numpy as np

import guard_check as G


def opening():
    # Follows an uninterrupted D writer, but with no inherited key buffers.
    return dict(sums=(np.eye(4, 4096, dtype=np.float32)*100)[None],
                counts=np.full((1, 4), 100, np.int64),
                high=np.array([[0, 100, 100, 100]], np.int64),
                mapping=np.array([[3, 0, 1, 2]], np.uint8),
                chosen=np.full(31, 2, np.uint8))


def test_delayed_first_block_and_multiple_promotions():
    data = opening()
    x = np.eye(4, 4096)[2]
    ticks = (0, 31, 32, 63, 64, 95, 96)
    rows = G.replay(iter([x]*96), np.ones(96, bool), data, ticks, (1,), True)
    np.testing.assert_array_equal(rows["age"], ticks)
    np.testing.assert_array_equal(rows["counts"][:, 2], [100, 100, 100, 100, 132, 132, 164])
    np.testing.assert_array_equal(rows["counts"][:, 2], rows["high"][:, 2])
    np.testing.assert_array_equal(rows["work"][:, 2], [0, 31, 0, 31, 0, 31, 0])
    np.testing.assert_array_equal(rows["pending"][:, 2], [0, 0, 32, 32, 32, 32, 32])
    np.testing.assert_array_equal(np.flatnonzero(rows["promoted"]), [63, 95])
    np.testing.assert_array_equal(np.flatnonzero(rows["incorporated"]), np.arange(64))


def test_refusal_cancels_first_block_and_restarts_write_wait():
    x, refused = np.eye(4, 4096)[[2, 0]]
    points = [x]*63+[refused]+[x]*95
    rows = G.replay(iter(points), np.ones(159, bool), opening(), (0, 64, 95, 159), (1,), True)
    np.testing.assert_array_equal(rows["age"], [0, 0, 0, 64])
    np.testing.assert_array_equal(np.flatnonzero(rows["promoted"]), [158])
    np.testing.assert_array_equal(np.flatnonzero(rows["incorporated"]), np.arange(95, 127))
    assert rows["chosen"][63] == 255 and (rows["writes"][63:95] == 3).all()


def test_labels_distinguish_mixed_input_from_target_and_wrong_pure():
    fields = opening()
    n = 64
    record = dict(fields, writes=np.full(n, 1, np.uint8), chosen=np.full(n, 2, np.uint8))
    record["counts"] = np.repeat(fields["counts"], 2, axis=0)
    record["counts"][1, 2] += n
    result = G.contributions(record, np.full(31, 3, np.uint8), np.full(n, 5), (0, 1, 2))
    assert result["mixed"] == 31 and result["mixed_input"] == 23
    assert result["wrong"] == 33 and result["correct"] == 0
    assert result["by_slot"]["D"]["retained"] == 0


def test_same_writes_with_changed_queries_require_revalidation():
    ticks = [0, 500]
    before = dict(ticks=ticks, chosen=np.ones(500, int), writes=np.zeros(500, int))
    before.update({w+"_route": np.ones((2, 4), np.uint8) for w in G.WORLDS})
    after = {k: np.copy(v) for k, v in before.items()}
    after["F_route"][1, 2:] = 3
    result = G.compare(before, after)
    assert result["queries_changed"] == 2 and result["writes_changed"] == 0
    assert result["first_query"] == dict(tick=500, world="F", row=2, before=1, after=3)
    assert result["first_write"] is None and not result["equivalent"]
