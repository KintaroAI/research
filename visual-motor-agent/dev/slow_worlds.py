"""Replay the frozen vm-00200 two-path control on 500 consecutive observations.

Show copy 0 of the working stream. World labels are for display and counting.
The lights follow saved choices, including errors and the initial wait for
32 observations. All frame numbers in the movie and JSON start at one.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import auto_mask as A
from auto_mask_media import FPS, MASKS, NAMES, RECORDING, SEED, bold, tile
import wm_video as V


COUNT, COPY = 500, 0
COLORS = ("#70c8ff", "#ffb067")
BG, MUTED, PANEL = "#101620", "#c0cad6", "#202c3c"


def read(mixed, automatic):
    pair = A.exams(mixed, RECORDING)
    frames = A.stream(pair)[COPY, :COUNT].copy()
    all_choices, errors = A.read(automatic, mixed, SEED, RECORDING)
    choices = all_choices[COPY, :COUNT]
    error = errors[COPY, :COUNT]
    # The source schedule never supplies a choice. Check the displayed labels
    # against the pixels and the saved choices against their observed errors.
    worlds = (np.arange(COUNT)//A.VISIT + COPY) % 2
    for visit, start in enumerate(range(0, COUNT, A.VISIT)):
        exam = pair[A.ROUTES[worlds[start]]]
        local = A.E.W.STARTS[visit//2]-A.ANCHOR
        np.testing.assert_array_equal(frames[start:start+A.VISIT], exam.frames[COPY, local:local+A.VISIT])
    eligible = choices >= 0
    np.testing.assert_array_equal(eligible, np.arange(COUNT) >= A.WIDTH-1)
    np.testing.assert_array_equal(choices[eligible], error[eligible].argmin(-1))
    return frames, worlds, choices, error


def summary(worlds, choices, error):
    valid = choices >= 0
    match = worlds == choices
    switches = np.flatnonzero((choices[1:] != choices[:-1]) & valid[:-1])+1
    changes = np.flatnonzero(worlds[1:] != worlds[:-1])+1
    visits = []
    for start in range(0, COUNT, A.VISIT):
        stop = start+A.VISIT
        hits = np.flatnonzero(match[start:stop])
        first = int(hits[0])+1 if hits.size else None
        visits.append(dict(world=NAMES[worlds[start]], start_frame=start+1, end_frame=stop,
                           eligible=int(valid[start:stop].sum()), correct=int(hits.size),
                           first_match_in_visit=first, first_match_frame=start+first if first else None))
    return dict(experiment="vm-00200", seed=SEED, checkpoint=A.STEP, recording=A.E.EXAMS[RECORDING],
                copy=COPY, frames=COUNT, fps=FPS, frame_numbers="one-based", visit_length=A.VISIT,
                context=A.CONTEXT, observed_targets=A.RECENT, warmup=int((~valid).sum()),
                first_choice_frame=int(np.flatnonzero(valid)[0])+1,
                eligible=int(valid.sum()), correct=int(match.sum()), incorrect=int((valid & ~match).sum()),
                ties=int((error[valid, 0] == error[valid, 1]).sum()),
                selected={name: int((choices == i).sum()) for i, name in enumerate(NAMES)},
                world_switches=(changes+1).tolist(), path_switches=(switches+1).tolist(), visits=visits)


def template():
    im = Image.new("RGB", (1280, 720), BG)
    d = ImageDraw.Draw(im)
    d.text((28, 35), "Choosing one path for the whole world", font=bold(25), fill=V.INK, anchor="lm")
    d.text((1252, 35), "vm-00200   /   Two-path control   /   Seed 1   /   240k training ticks",
           font=V.font(17), fill=MUTED, anchor="rm")
    for j, name in enumerate(NAMES):
        x = 653+380*j
        d.text((x, 88), f"{name} path", font=bold(22), fill=COLORS[j], anchor="mm")
    d.text((843, 439), "Both paths predict the last 8 frames from the previous 24.",
           font=V.font(19), fill=MUTED, anchor="mm")
    d.text((843, 472), "Lower pixel error wins. The selector receives no world labels.",
           font=V.font(19), fill=MUTED, anchor="mm")
    for y, label in ((553, "World"), (599, "Selected path")):
        d.text((28, y+12), label, font=bold(18), anchor="lm", fill=V.INK)
        d.rectangle((216, y, 1215, y+24), fill=PANEL)
    d.text((28, 685), f"Recording {A.E.EXAMS[RECORDING]}   /   Copy {COPY}   /   Frame numbers start at 1",
           font=V.font(16), fill=MUTED, anchor="lm")
    return im


def light(d, j, choice, error):
    selected = choice == j
    x = 653+380*j
    ink = BG if selected else MUTED
    d.rectangle((x-124, 117, x+123, 364), fill=COLORS[j] if selected else PANEL,
                outline=COLORS[j] if selected else "#405065", width=2)
    d.text((x, 213), MASKS[j], font=bold(91), fill=ink, anchor="mm")
    state = "Waiting" if choice < 0 else "Selected" if selected else "Not selected"
    d.text((x, 310), state, font=bold(21), fill=ink, anchor="mm")
    value = "—" if choice < 0 else f"{np.sqrt(error[j]/(A.RECENT*64**2)):.2f}"
    d.text((x, 393), f"Pixel RMSE   {value}", font=bold(19), fill=COLORS[j] if selected else MUTED, anchor="mm")


def movie(frames, worlds, choices, error):
    # Advance the two rows by one frame at a time. No future switch positions
    # appear in either row until the corresponding event actually happens.
    canvas = template()
    history = ImageDraw.Draw(canvas)
    correct = eligible = 0
    for t, (frame, world, choice, err) in enumerate(zip(frames, worlds, choices, error)):
        f, x = t+1, 216+2*t
        for y, row, label_y in ((553, worlds, 530), (599, choices, 645)):
            r = row[t]
            color = COLORS[r] if r >= 0 else "#58616e"
            history.rectangle((x, y, x+1, y+24), fill=color)
            if r >= 0 and (not t or row[t-1] != r):
                history.text((x, label_y), str(f), font=bold(16), anchor="mm", fill=color)
                history.line((x, y-4, x, y+28), fill=V.INK)
        if choice >= 0:
            eligible += 1
            correct += int(choice == world)
        im = canvas.copy()
        d = ImageDraw.Draw(im)
        d.text((28, 88), NAMES[world], font=bold(22), fill=COLORS[world], anchor="lm")
        d.text((411, 88), f"Frame {f} of {COUNT}", font=V.font(18), fill=V.INK, anchor="rm")
        im.paste(tile(frame, 384), (28, 117))
        for j in (0, 1):
            light(d, j, choice, err)
        d.polygon(((x-5, 584), (x+6, 584), (x, 594)), fill=V.INK)
        if choice < 0:
            status = f"Warm-up    /    {f} of {A.WIDTH} frames collected    /    No choice yet"
            color = MUTED
        else:
            same = choice == world
            status = f"{'Matches world' if same else 'Different world'}    /    {correct} of {eligible} choices matched"
            color = "#7bded1" if same else "#ff9989"
        d.text((1252, 685), status, font=bold(17), anchor="rm", fill=color)
        yield np.asarray(im)


def render(out, mixed, automatic):
    data = read(mixed, automatic)
    report = summary(*data[1:])
    path = out / "videos" / "worlds.mp4"
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), movie(*data), fps=FPS)
    if count != COUNT:
        raise ValueError(f"Expected {COUNT} frames, got {count}")
    temp.replace(path)
    (out / "worlds.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(path, count, "frames", report["correct"], "matches in", report["eligible"], "choices")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed", "automatic"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
