"""Task 00451. Compare a frozen cursor model's imagined boards with simulator outcomes."""
import argparse
from pathlib import Path

import numpy as np

from command_media import page
from cursor_media import BLUE, FPS, INK, NOTE, PALE, PINE, RUST, chart
from cursortemp_media import video
from priming_audit import require


def difference(dream, real):
    """Unsigned board differences at four times the natural contrast, clipped for display."""
    for board in (dream, real):
        require(board.shape == (64, 64) and board.dtype == np.uint8, "Expected 64×64 byte images")
    error = np.abs(dream.astype(np.int16)-real)
    return np.minimum(255, error*4).astype(np.uint8)


def panel(p, images):
    for i, (label, image, caption, color) in enumerate(images):
        x = 38+304*i
        p.box(x, 178, 292, 385, "white", 12)
        p.text(x+146, 211, label, 20, color, True, "mm")
        p.tile(x+18, 242, 256, image)
        p.text(x+146, 529, caption, 17, NOTE, False, "mm")


GROUPS = (("empty", "Open board"), ("clear", "Clear route"), ("blocked", "Forced detour"))


def mean_image(frames):
    require(frames.shape == (4, 64, 64) and frames.dtype == np.uint8, "Expected four frames")
    return np.rint(frames.mean(0)).astype(np.uint8)


def count(group, rows, valid, correct, prefix):
    """The three columns share one denominator at each horizon, excluding successful clicks."""
    take = rows == group.encode()
    require(take.any(), "Missing group")
    active, exact, sustained = [a[take] for a in (valid, correct, prefix)]
    require(not (exact & ~active).any() and np.array_equal(np.logical_and.accumulate(exact, axis=1), sustained),
            "Inconsistent horizon flags")
    return np.stack([a.sum(0) for a in (active, exact, sustained)], axis=1)


def horizon(values):
    """Stop at the first failed threshold, even if accuracy later increases."""
    for i, (n, _, full) in enumerate(values):
        if n < 30 or 10*full < 9*n:
            return i
    return len(values)


def evaluate(data, decoder):
    match = (data[decoder] == data["actual"][:, 1:]).all(-1)
    exact = data["valid"] & match & (data["actions"] != b"?")
    return dict(data, correct=exact, prefix=np.logical_and.accumulate(exact, axis=1))


def overview(data, title):
    p = page(dict(number=436), title, "Frozen Ramp    /    1M demonstrations")
    p.text(40, 133, "Each decision predicts four command frames and four board frames. Only the initial board comes from the world.", 18, NOTE)
    p.text(40, 205, "Step", 18, NOTE, True)
    for j, (group, label) in enumerate(GROUPS):
        x = 113+j*378
        values = count(group, *(data[k] for k in ("group", "valid", "correct", "prefix")))
        steps = horizon(values)
        p.text(x+171, 170, f"{label}   ·   {steps} step" + ("" if steps == 1 else "s"), 19, INK, True, "mm")
        for k, title in enumerate(("N", "Exact now", "All steps")):
            p.text(x+55+115*k, 205, title, 17, NOTE, True, "mm")
        for i, (n, exact, full) in enumerate(values):
            y = 238+29*i
            if not j:
                p.text(65, y, str(i+1), 17, INK, True, "mm")
            p.text(x+55, y, str(n), 17, NOTE, False, "mm")
            for k, value in enumerate((exact, full), 1):
                left = x+115*k
                p.box(left, y-12, 110, 24, PALE, 3)
                if value:
                    p.box(left, y-12, 110*value/n, 24, "#c5dff0" if k == 1 else "#b8e2d3", 3)
                p.text(left+55, y, f"{value/n:.1%}" if n else "—", 17, INK, True, "mm")
    p.text(40, 605, "N counts games still before a successful click. Both percentages use this changing set, including blocked moves.", 18, NOTE)
    p.text(40, 643, "Exact means a readable command and correct object positions. All steps means no error yet.", 18, NOTE)
    p.text(40, 681, "The horizon ends before the first step with fewer than 30 games or less than 90% correct through all steps.", 18, NOTE)
    return p


def scene(data, label, index, t):
    import cursorblock_world as world
    from cursorfork_media import WORD

    require(data["valid"][index, t], "Frame after completion")
    forecast = data["predictions"][index, t]
    command, dream = mean_image(forecast[:4]), mean_image(forecast[4:])
    action = data["actions"][index, t].decode()
    c, g, b = map(int, data["actual"][index, t+1])
    real = world.draw(c, g, b) if b >= 0 else world.squares.draw(c, g)
    exact, full = (data[k][index, t] for k in ("correct", "prefix"))
    p = page(dict(number=436), label, f"Calibrated decoder    /    Game {index+1}    /    Imagined step {t+1}")
    p.text(40, 132, "First longest example in this group. Scoring stops after 12 decisions or just before a successful click.", 18, NOTE)
    panel(p, [("Predicted command", command, WORD[action], BLUE),
              ("Imagined board", dream, "Mean of four frames", BLUE),
              ("Simulator board", real, "Same command", PINE),
              ("Absolute difference", difference(dream, real), "4× contrast", RUST)])
    status = "Exact board and command readable" if exact else "Board mismatch or unreadable command"
    streak = "All steps correct so far" if full else "At least one error so far"
    p.text(40, 606, status, 21, PINE if exact else RUST, True)
    p.text(1240, 606, streak, 20, PINE if full else RUST, True, "rm")
    p.text(40, 651, "The simulator executes the imagined commands independently. Its boards never return to the student.", 18, NOTE)
    p.text(40, 686, "Exact means matching positions. A visible pixel difference can remain even when the positions agree.", 18, NOTE)
    return p


def sequence(data, results):
    yield results[1], 12*FPS
    for group, label in GROUPS:
        ids = np.flatnonzero(data["group"] == group.encode())
        lengths = data["valid"][ids].sum(1)
        i = ids[lengths.argmax()]
        print(group, int(i)+1, int(lengths.max()), flush=True)
        for t in range(int(lengths.max())):
            yield scene(data, label, i, t), (3 if not t or t == lengths.max()-1 else 1)*FPS
    yield results[0], 12*FPS
    yield results[1], 14*FPS


def render(out):
    with np.load(out/"dreams.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in ("predictions", "actual", "hit", "valid", "correct", "prefix", "actions", "group", "decoded", "calibrated")}
    hit = data["hit"][:, None]
    np.testing.assert_array_equal(data["valid"], (hit == 0) | (np.arange(1, 13) < hit))
    raw = evaluate(data, "decoded")
    calibrated = evaluate(data, "calibrated")
    for k in ("correct", "prefix"):
        np.testing.assert_array_equal(raw[k], data[k])
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    results = [overview(raw, "Raw decoder   /   Board accuracy by step"),
               overview(calibrated, "Calibrated decoder   /   Board accuracy by step")]
    chart(results, out/"images/accuracy.png")
    video(out, sequence(calibrated, results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
