"""Task 00452. Replay real commands and show eight separate frames per decision."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from boardvision_eval import load, reconstruct
from command_media import page
from cursor_media import BLUE, DIRECTIONS, INK, NOTE, PINE, RUST, png
from cursorhorizon import PARENT
from cursorhorizon_media import panel
from cursortemp_media import video
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_eval
import square_world as world


def replay(parent):
    """Use the first archived game. The original policy had real feedback after each move."""
    source = verified(parent, manifest(parent, PARENT), "demos/Ramp/forecasts/1000000.npz")
    with np.load(source, allow_pickle=False) as f:
        require(f["examples"][0] == 0 and f["hit"][0].tolist() == [7, 14], "Wrong replay")
        boards = f["boards"][0, :15]
        light = square_eval.feedback(len(f["starts"]))[0]
        predicted = f["forecasts"][0, :14]
        actions = world.read(world.extract(predicted))
        np.testing.assert_array_equal(actions, f["actions"][0, :14].astype(str))
        require(set(actions) == set(DIRECTIONS), "Expected all five commands")
    frames = np.empty_like(predicted)
    for t, act in enumerate(actions):
        c, g = boards[t].tolist()
        new, target = boards[t+1].tolist()
        require(new == world.world.move(c, act) and (act != "C" or c == g), "Replay diverged")
        require((target != g) == (t == 6), "Unexpected change of target")
        frames[t, :4] = world.signal(c, g, act, light[t])
        frames[t, 4:] = world.draw(new, target)
    return predicted, actions, frames


def noise(clean):
    draws = np.random.default_rng(45207).standard_normal(clean.shape, dtype=np.float32)
    return np.rint(clean+50*draws).clip(0, 255).astype(np.uint8)


def caption(i, command):
    if command == "C":
        return "Target clicked. A new target appears." if i == 6 else "Second target clicked. Game complete."
    return "The cursor moves one cell "+DIRECTIONS[command].lower()+"."


def scenes(actions, panels):
    titles = ("Original forecast", "Game", "Noisy game", "Denoised")
    subtitles = ("vm-00435 Transformer", "Clean reference", "Added noise   σ = 50", "New vision   /   20k")
    for i, command in enumerate(actions):
        for j in range(8):
            phase = "Command" if j < 4 else "Outcome"
            p = page(dict(number=437), f"Move {i+1} of {len(actions)}    /    {DIRECTIONS[command]}",
                     f"{phase}    /    Frame {j+1} of 8")
            p.text(40, 132, "The old Transformer chose the moves. The new encoder and decoder restore the noisy game frames.", 18, NOTE)
            panel(p, [(title, x[i, j], desc, color) for title, x, desc, color in
                      zip(titles, panels, subtitles, (BLUE, INK, RUST, PINE), strict=True)])
            p.text(40, 606, "Command squares    /    Up    Down    Left    Right    Click" if j < 4 else
                   caption(i, command), 22, PINE, True)
            p.text(40, 658, "One decision contains four command frames and four copies of the resulting board. Each frame is shown separately.", 18, NOTE)
            yield p, 4 if (i, j) != (len(actions)-1, 7) else 18


@torch.inference_mode()
def render(out, parent):
    predicted, actions, clean = replay(parent)
    noisy = noise(clean)
    restored = reconstruct(load(out), torch.from_numpy(noisy.reshape(-1, 4, 64, 64))).reshape(clean.shape)
    panels = (predicted, clean, noisy, restored)
    for label, data in zip(("Forecast", "Game", "Noisy", "Denoised"), panels, strict=True):
        matched = int((world.read(world.extract(data)) == actions).sum())
        repeats = int((data[:, 4:] == data[:, 4:5]).all(axis=(1, 2, 3)).sum())
        print(label, "matched commands", matched, "identical sets of four outcomes", repeats, "of", len(actions))
    rows = [dict(move=DIRECTIONS[a], outcome=caption(i, a),
                 frames=[[png(x[i, j]) for x in panels] for j in range(8)]) for i, a in enumerate(actions)]
    template = Path(__file__).with_suffix(".html").read_text()
    (out/"moves.html").write_text(template.replace("__REPLAY__", json.dumps(rows, separators=(",", ":"))))
    (out/"videos").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as d:
        path = Path(d)/"videos"
        path.mkdir()
        video(Path(d), scenes(actions, panels))
        (path/"forecast.mp4").replace(out/"videos/moves.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
