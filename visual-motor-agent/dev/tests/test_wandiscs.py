"""Check open row selection and the anchor/history/tail boundary."""
import numpy as np
import cross_discs as discs
import wandiscs


def test_matched_rows():
    ids = wandiscs.indices()
    assert len(np.unique(ids)) == 180 and ids.dtype == np.int64
    np.testing.assert_array_equal(ids//256, np.repeat(np.arange(4), 45))
    np.testing.assert_array_equal(ids % 256, np.tile(np.floor((np.arange(45)+.5)*256/45), 4))


def test_source_includes_exact_previous_frame(monkeypatch):
    class Frames:
        def __getitem__(self, coords):
            e, t = coords
            return ((t+e*11) % 256).astype(np.uint8)[..., None, None]

    class Fake:
        frames = Frames()

    calls = []
    def recording(seed):
        calls.append(seed)
        return Fake(), np.repeat(np.arange(16), 16), np.tile(np.arange(200, 2076, 125), 16)
    monkeypatch.setattr(discs, '_recording', recording)
    data = wandiscs.source()
    assert tuple(calls) == discs.OPEN
    for i, index in enumerate(data['indices']):
        episode, moment = divmod(index % 256, 16)
        tick = 200+125*moment+episode*11
        assert data['frames'][i, 0, 0, 0] == (tick-24) % 256
        assert data['frames'][i, 24, 0, 0] == tick % 256
        assert data['frames'][i, -1, 0, 0] == (tick+8) % 256
