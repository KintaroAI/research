"""Task 00228. Show actual next-block dispatches at every frame of two continuous streams."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

import auto_mask as A
import composite_world as W
import latest_eval as E
import slow_eval as S
import wm_video as V


LENGTH, VISIT, WINDOW, WATCH = 500, 125, 24, 5  # B2 in row-major order.
TICK, SEED = 480000, 1
NAMES = {"switch": ("Breakout", "Discs"), "shades": ("Shades A", "Shades B")}
VIEWS = ("Live", "Slow")
COLORS = ("#69dfc4", "#a9baff")
BG, CARD, INK, DIM, GOLD = "#101923", "#233241", "#f4f8fc", "#b2c2d1", "#ffce71"


def streams(mixed):
    # The same open recording, copy and 125-tick visits as the whole-path control.
    novel = A.stream(A.exams(mixed, "work"))[0, :LENGTH].copy()
    first, second = (W.exam(1001, p) for p in (0, 1))
    np.testing.assert_array_equal(first.xy, second.xy)
    np.testing.assert_array_equal(first.depth, second.depth)
    # Recolour in place along one continuous trajectory, with no reset of the 24-frame context.
    shade = np.where((np.arange(LENGTH)//VISIT % 2)[:, None, None],
                     second.frames[0], first.frames[0])
    return dict(switch=novel, shades=shade)


@torch.inference_mode()
def decisions(base, banks, frames):
    """A 24-frame context ending at each observed tick, with no truth from the future."""
    if frames.shape != (LENGTH, 64, 64) or frames.dtype != np.uint8:
        raise ValueError("Expected the 500-frame stream")
    device = next(base.parameters()).device
    windows = torch.from_numpy(frames).to(device).unfold(0, WINDOW, 1).movedim(-1, 1)
    pairs = np.full((2, LENGTH, 16, 2), -1, dtype=np.int8)
    gains = np.zeros(pairs.shape, dtype=np.float32)
    start = WINDOW-1
    for obs in windows.split(64):
        history = base.codes(obs.contiguous())
        draft = base.block_codes(history)
        for i, bank in enumerate(banks):
            _, (ids, weights), _, counts = bank(history, draft)
            pairs[i, start:start+len(obs)] = ids.cpu().numpy()
            gains[i, start:start+len(obs)] = weights.cpu().numpy()
            hist = np.bincount(pairs[i, start:start+len(obs)].ravel(), minlength=20)
            np.testing.assert_array_equal(hist, counts.cpu().numpy())
        start += len(obs)
    if start != LENGTH:
        raise ValueError("Missing decisions")
    return dict(frames=frames, pairs=pairs, gains=gains)


def trace(out, previous, mixed, verify=False):
    base, digest = S.M.L.M.frozen(previous, SEED, "cuda")
    banks = [E.load(out / "Latest_s1", SEED, TICK, digest, "cuda"),
             S.load(out / "Slow_s1", SEED, TICK, digest, "cuda")]
    for key, frames in streams(mixed).items():
        data = decisions(base, banks, frames)
        E.S.archive(out / f"{key}.npz", data, verify)
        print(key, "all continuous routing decisions verified" if verify else "recorded", flush=True)


def changes(pairs):
    """Compare unordered pairs at each fixed spatial location, ignoring startup."""
    ids = np.sort(pairs, axis=-1)
    changed = np.zeros(ids.shape[:-1], dtype=bool)
    changed[WINDOW:] = (ids[WINDOW:] != ids[WINDOW-1:-1]).any(-1)
    return changed


def summarize(pairs):
    if (pairs.shape != (LENGTH, 16, 2) or (pairs[:WINDOW-1] != -1).any()
            or (pairs[WINDOW-1:] < 0).any() or (pairs >= 20).any()
            or (pairs[WINDOW-1:, :, 0] == pairs[WINDOW-1:, :, 1]).any()):
        raise ValueError("Invalid pair trace")
    positions = np.arange(LENGTH)
    changed = changes(pairs)
    # A transition can affect the difference until *both* consecutive histories are pure.
    valid = positions >= WINDOW
    within = positions % VISIT >= WINDOW
    transition = valid & ~within
    active = (pairs[..., None] == np.arange(20)).any((1, 2))
    activation_change = (active[1:] != active[:-1]).any(-1)

    def stats(mask):
        flips = changed[mask]
        return dict(steps=int(mask.sum()), changed=int(flips.sum()), total=flips.size,
                    any_pair=int(flips.any(1).sum()), watched=int(flips[:, WATCH].sum()),
                    active_set=int(activation_change[mask[1:]].sum()), share=float(flips.mean()))

    counts = active[WINDOW-1:].sum(-1)
    return dict(mean_active=float(counts.mean()), min_active=int(counts.min()), max_active=int(counts.max()),
                within=stats(within), transition=stats(transition), visits=[
                    stats(within & (positions//VISIT == i)) for i in range(4)])


@lru_cache(None)
def face(size, heavy):
    from auto_mask_media import bold
    return bold(size) if heavy else V.font(size)


def label(d, x, y, text, size=18, color=INK, heavy=False, anchor="lm"):
    d.text((x, y), text, font=face(size, heavy), fill=color, anchor=anchor)


def history_strip(ids, color):
    """One column per actual frame. Bright squares in each row show membership at B2."""
    trace = Image.new("RGB", (LENGTH, 200), CARD)
    d = ImageDraw.Draw(trace)
    for t in range(0, LENGTH, VISIT):
        d.line((t, 0, t, 199), fill="#627283")
    for t, pair in enumerate(ids[:, WATCH]):
        for expert in pair:
            if expert >= 0:
                y = int(expert)*10
                d.line((t, y, t, y+8), fill=color)
    return trace


def dashboard(key, frames, pairs, gains, ticks=range(LENGTH)):
    """Draw the input, every tile decision, all active IDs and the history of a fixed tile."""
    labels = NAMES[key]
    strips = [history_strip(p, color) for p, color in zip(pairs, COLORS)]
    changed = [changes(p) for p in pairs]
    template = Image.new("RGB", (1600, 960), BG)
    d = ImageDraw.Draw(template)
    label(d, 38, 40, "Which experts are active?", 34, INK, True)
    domain = ("Breakout and Discs are new to this model." if key == "switch"
              else "One continuous trajectory. The shades change every 125 ticks.")
    label(d, 40, 84, f"{domain}   Seed 1    /    480k training ticks", 18, DIM)
    d.line((40, 113, 1560, 113), fill=CARD, width=2)
    label(d, 40, 149, "Observed frame", 23, INK, True)
    label(d, 40, 620, "How to read the squares", 22, INK, True)
    for j, text in enumerate(("Lit squares are active expert IDs.",
                              "Each tile picks two for the next 8 frames.",
                              "The bar shows the first ID’s weight.",
                              "The yellow tile is always B2.",
                              "The charts follow its two selected IDs.",
                              "Each column is one tick. Vertical lines",
                              "mark changes to the input stream.")):
        label(d, 40, 661+j*32, text, 17, GOLD if j == 3 else DIM)
    label(d, 40, 919, "Full shared model active throughout", 17, INK, True)
    for j, (x, color) in enumerate(zip((500, 1060), COLORS)):
        label(d, x, 149, ("Live weights", "Slow average")[j], 23, color, True)
        label(d, x, 319, "Expert pair at each tile", 18, INK, True)
        label(d, x, 652, "B2 over time", 18, GOLD, True)
        for i in range(20):
            label(d, x-9, 705+i*10, str(i), 10, DIM, anchor="rm")
        for i in range(4):
            label(d, x+62+i*125, 683, labels[i%2], 14, DIM, anchor="mm")
        for i in (1, 125, 250, 375, 500):
            label(d, x+i-1, 921, str(i), 14, DIM, anchor="mm")
    for t in ticks:
        im = template.copy()
        d = ImageDraw.Draw(im)
        label(d, 1560, 42, f"{labels[t//VISIT%2]}    /    Frame {t+1:03d} of 500", 25, GOLD, True, "rm")
        label(d, 1560, 83, f"Visit {1+t//VISIT} of 4     •     {t%VISIT+1} / 125", 18, DIM, anchor="rm")
        im.paste(Image.fromarray(frames[t]).resize((400, 400), Image.Resampling.NEAREST), (40, 190))
        for i in range(5):
            d.line((40+100*i, 190, 40+100*i, 590), fill="#4b5a67")
            d.line((40, 190+100*i, 440, 190+100*i), fill="#4b5a67")
        d.rectangle((140, 290, 239, 389), outline=GOLD, width=3)
        ready = t >= WINDOW-1
        for j, (x, color) in enumerate(zip((500, 1060), COLORS)):
            picked = pairs[j, t]
            active = set(picked.flat) if ready else set()
            label(d, x+500, 149, f"{len(active)} / 20 active" if ready else "Gathering 24 frames",
                  18, DIM, anchor="rm")
            for e in range(20):
                left, top = x+(e%10)*50, 184+(e//10)*51
                d.rounded_rectangle((left, top, left+44, top+44), 6, fill=color if e in active else CARD)
                label(d, left+22, top+22, str(e), 18, BG if e in active else DIM, True, "mm")
            if t >= WINDOW:
                label(d, x+500, 319, f"{int(changed[j][t].sum())} / 16 pairs changed", 16, DIM, anchor="rm")
            for tile, (a, b) in enumerate(picked):
                left, top = x+tile%4*126, 347+tile//4*62
                d.rounded_rectangle((left, top, left+120, top+56), 5, fill=CARD,
                                    outline=GOLD if tile == WATCH else None, width=3)
                if ready:
                    label(d, left+60, top+23, f"{a}  ·  {b}", 20, INK, True, "mm")
                    divide = left+11+round(98*float(gains[j, t, tile, 0]))
                    d.line((left+11, top+43, left+109, top+43), fill="#566678", width=4)
                    d.line((left+11, top+43, divide, top+43), fill=color, width=4)
            if ready:
                a, b = picked[WATCH]
                label(d, x+500, 652, f"B2 uses {a} and {b}", 17, color, True, "rm")
            for edge in range(0, LENGTH+1, VISIT):
                d.line((x+edge, 700, x+edge, 899), fill="#627283")
            im.paste(strips[j].crop((0, 0, t+1, 200)), (x, 700))
            d.line((x+t+1, 700, x+t+1, 899), fill=GOLD)
        yield np.asarray(im)


def render(out, mixed, images):
    import readme_images as R
    result = {}
    for key, frames in streams(mixed).items():
        with np.load(out / f"{key}.npz") as data:
            np.testing.assert_array_equal(data["frames"], frames, strict=True)
            pairs, gains = data["pairs"], data["gains"]
        result[key] = {view: summarize(p) for view, p in zip(VIEWS, pairs, strict=True)}
        weights = gains[:, WINDOW-1:]
        if (weights.shape != (2, 477, 16, 2) or (weights[..., 0] < weights[..., 1]).any()
                or (weights < 0).any() or not np.allclose(weights.sum(-1), 1.)):
            raise ValueError("Invalid mixing weights")
        output = out / "videos" / f"{key}.mp4"
        if V.write_mp4(str(output), dashboard(key, frames, pairs, gains), fps=12) != LENGTH:
            raise ValueError("Incomplete switch video")
        if key == "switch":
            still = next(dashboard(key, frames, pairs, gains, ticks=[374]))
            R.fit(Image.fromarray(still), str((images / "switch.png").absolute()))
        print(key, result[key], flush=True)
    (out / "switch.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mixed", type=Path, required=True)
    p.add_argument("--previous", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--mode", choices=("trace", "verify", "render"), required=True)
    a = p.parse_args()
    if a.mode == "render":
        if a.images is None:
            p.error("Rendering requires --images")
        render(a.out, a.mixed, a.images)
    else:
        if a.previous is None:
            p.error("Tracing requires --previous")
        torch.use_deterministic_algorithms(True)
        trace(a.out, a.previous, a.mixed, a.mode == "verify")
