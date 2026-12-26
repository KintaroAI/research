"""Task 00462. Verify the live and matched-input media on tiny synthetic sequences."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import eight
import eightlong_media as media


def stream(n=64):
    game = eight.Game("play")
    game.current = (0, 2, 1)
    d = eight.stream("play", n)
    actions = [3, 1, 3, 3, 0, 4]+[4]*(n-6)
    outcomes = np.stack([eight.advance(game, d, i, a) for i, a in enumerate(actions)])
    predictions = np.stack([np.roll(outcomes, -j, axis=0) for j in range(8)], axis=1)
    return d, outcomes, predictions


def unpack(encoded):
    pixels = np.asarray(Image.open(BytesIO(base64.b64decode(encoded))))
    return pixels.reshape(-1, 64, 8, 64).transpose(0, 2, 1, 3).reshape(-1, 64, 64)


def test_frozen_split_motion_collision_hit_and_timeout():
    data, _, forecast = stream()
    frames, events = media.live.observed(data, forecast)
    assert events[0] == "Blocked" and events[5] == "Hit" and data["timeout"][17]
    moved = media.activity(data, forecast, frames)[0]
    assert moved["hits"] == 1 and moved["moving"] == [4, 4]
    assert moved["timeouts"] == 4 and moved["still"] == [55, 55]
    forecast[1, 0, 17:24, 9:16] = 122  # One new obstacle on a move.
    forecast[0, 0, 17:24, 9:16] = 37   # Erase the cursor on collision.
    forecast[5, 0, 17:24, 9:16] = 122  # Random refresh stays excluded.
    counts = media.activity(data, forecast, frames)[0]
    assert counts["moving"] == [3, 4] and counts["still"] == [54, 55]


def test_chapter_windows_first_command_and_atlas_order():
    data, outcomes, forecast = stream()
    chapters, intervals, count = media.sample_stream(data, forecast, split=12, repeated=6)
    first = chapters[0]
    assert count == len(chapters)
    assert chapters[-1]["focus"]+chapters[-1]["start"] == 12
    np.testing.assert_array_equal(chapters[2]["recorded"][-1], outcomes[-1])
    run = dict(chapters=chapters, intervals=intervals, highlights=count)
    html = media.dashboard([run], [], [])
    d = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    assert len(d["banks"]) == len({c["start"] for c in chapters})
    assert len(d["banks"]) < count
    panels = unpack(d["banks"][0])
    np.testing.assert_array_equal(panels[:55], first["recorded"])
    np.testing.assert_array_equal(panels[56:].reshape(24, 8, 64, 64), forecast[:24])
    forecast[2, 0] = outcomes[4]
    with pytest.raises(ValueError, match="First forecast"):
        media.sample_stream(data, forecast)


def test_matched_predictions_use_separate_offsets_for_games_and_frames():
    probes = dict(starts=np.zeros((504, 3), int), future=np.zeros((180, 8, 3), int),
                  teacher=np.zeros((180, 8), int))
    probes["teacher"][0, 1] = 4
    data = dict(starts=probes["starts"].copy(), decoded=np.zeros((360, 8, 3), int),
                predicted=np.zeros((360, 8), int), hit=np.zeros(504, int))
    data["decoded"][0, 0, 2] = 2
    data["predicted"][181, 1] = 2
    data["hit"][[180, 225, 324]] = 3
    row = media.checkpoint(data, probes)
    assert row["reset"] == dict(first=179, prefix=179, eligible=179, hits=0)
    assert row["warm"] == dict(first=180, prefix=178, eligible=179, hits=1)


def test_probe_atlas_compares_checkpoints_without_changing_inputs(monkeypatch):
    def images(n, shade):
        return np.full((n, 64, 64), shade, np.uint8)
    probes = dict(starts=np.array([[0, 35, 7]]), teacher=np.zeros((1, 8), int),
                  target=images(8, 2)[None], future=np.zeros((1, 8, 3), int))
    monkeypatch.setattr(media, "matched_inputs", lambda p: (images(24, 1)[None], images(1, 7)))
    def model(value):
        return {field: {0: content, 180: content+2}
                for field, content in [("images", images(8, value)), ("sums", np.array([1])),
                                       ("locations", np.array([2])), ("wrong", np.array([0])),
                                       ("hits", value)]}
    row = media.matched(probes, [model(3), model(4)])[0]
    assert row["hits"] == [3, 4, 5, 6]
    tiles = unpack(row["images"])
    assert tiles[:, 0, 0].tolist() == [1]*24+[2]*8+[3]*8+[4]*8+[5]*8+[6]*8+[7]*8
