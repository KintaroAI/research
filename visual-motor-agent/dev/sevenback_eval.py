"""Task 00379. Score only visual readouts, once per world and distinct private vector."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

import cede_eval as C
from folio_eval import archive, decode
from priming_audit import require
from sevenback_inputs import ARMS, TICKS, WORLDS
import seventh_eval as S
from stream_live import save
from trace_train import original
from veto_eval import fingerprint


def routes(out, arms=ARMS):
    result = {}
    for arm in arms:
        with np.load(out/arm/"selection.npz") as data:
            np.testing.assert_array_equal(data["ticks"], np.asarray(TICKS, np.int64), strict=True)
            for w in WORLDS:
                x = data[w+"_route"]
                require(x.shape == (len(TICKS), S.ROWS[w]) and x.dtype == np.uint8 and (x <= 5).all(),
                        "Bad visual routes")
                np.testing.assert_array_equal(x, result.setdefault(w, x), strict=True)
    return result


def predictors(path, ids, frozen):
    with np.load(path) as data:
        np.testing.assert_array_equal(data["indices"], ids, strict=True)
        values = data["values"]
    require(values.shape == (5, C.vectors.PRIVATE) and values.dtype == np.float32
            and np.isfinite(values).all(), "Bad private vectors")
    return np.vstack((values, frozen[ids]))


def layout(world):
    return "Discs" if world in ("Breakout", "Discs") else "D"


def encode(codec, world):
    if world == "Breakout":
        frames = C.court.visible()
    elif world in C.base.WORLDS:
        frames = C.base.visible(world)
    else:
        source = {"E":C.letters.exam, "F":S.N.I.exam, "G":S.exam}[world]
        frames = S.cross_data.render(source()["history"].reshape(896, 24, 16))
    require(frames.shape == (S.ROWS[world], 24, 64, 64), "Invalid histories")
    return [codec.codes(torch.from_numpy(part).cuda()) for part in np.split(frames, len(frames)//64)]


def forecast(codec, net, inputs, world):
    full = torch.cat([C.base.predict(codec, net, batch)[1] for batch in inputs])
    require(torch.isfinite(full).all().item(), "Nonfinite forecast")
    kind = layout(world)
    return (C.base.image(full[:, C.base.HORIZON[kind]-1]),
            C.base.image(full[list(C.base.SAMPLES[kind])]))


def pack(name, pixels, sample, anchor):
    """Use unsigned byte arithmetic. Every delta refers directly to the opening image set."""
    base, initial = anchor
    if name == base:
        return dict(pixels=pixels, sample=sample)
    delta = pixels-initial
    np.testing.assert_array_equal(delta+initial, pixels, strict=True)
    return dict(delta=delta, base=np.asarray(base), sample=sample)


def answers(folder, world, name, pixels, sample, anchor):
    kind = layout(world)
    require(pixels.dtype == sample.dtype == np.uint8 and pixels.shape == (S.ROWS[world], 64, 64)
            and sample.shape == (len(C.base.SAMPLES[kind]), 8, 64, 64), "Bad prediction")
    np.testing.assert_array_equal(sample[:, C.base.HORIZON[kind]-1],
                                  pixels[list(C.base.SAMPLES[kind])], strict=True)
    save(folder/f"{world}_{name}.npz", pack(name, pixels, sample, anchor))
    if world == "Breakout":
        return C.veto.detect(pixels)
    if world == "Discs":
        observed = C.cross_discs.read(np.arange(len(pixels)), pixels)
        return np.stack([observed[k]["hits"] for k in ("food", "poison")], axis=1)
    cells = np.broadcast_to(np.arange(16), (7, 128, 16))
    return decode(pixels.reshape(7, 128, 64, 64), cells)[0].reshape(896, 16)


def scores(selected, key, truth):
    """The exact vm-00363 Key fields without running unselected predictors or suffix probes."""
    a, d, e, f, g = (selected[w] == truth[w] for w in ("A", "D", "E", "F", "G"))
    ad = truth["A"] != truth["D"]
    dg, fg = (truth[w] != truth["G"] for w in ("D", "F"))
    require((dg.sum(1) == 3).all() and (fg.sum(1) == 6).all(), "Invalid conflict sets")
    food, poison = selected["Discs"].sum(0)
    both = int((d & e).sum())
    pct = dict(A=100*int(a.sum())/a.size, D=100*int(d.sum())/d.size,
               E=100*int(e.sum())/e.size, Discs=100*int(food)/2048,
               poison=100*int(poison)/2048, joint=100*int((a & d & ad).sum())/int(ad.sum()),
               DE=100*both/d.size)
    old, df = S.N.conflict(selected["D"], selected["F"], truth)
    counts = dict(DG=int((d & g & dg).sum()), FG=int((f & g & fg).sum()),
                  DFG=int((d & f & g & fg).sum()))
    pct.update(old, G=100*float(g.mean()), G_conflict=100*float(g[dg].mean()),
               D_on_G=100*float(d[dg].mean()), DG=100*counts["DG"]/2688,
               FG=100*counts["FG"]/5376, DFG=100*counts["DFG"]/5376)
    result = dict(pct=pct, choice={w:np.bincount(key[w], minlength=6).tolist() for w in WORLDS},
                  D=int(d.sum()), E=int(e.sum()), both=both, DF=df, **counts,
                  replacement=int((selected["D"] == truth["E"]).sum()),
                  reverse=int((selected["E"] == truth["D"]).sum()))
    for k, values in zip(C.court.KINDS, selected["Breakout"].sum(0), strict=True):
        result[k] = dict(zip(("n", "hits", "misses"), values.tolist(), strict=True))
    return result


def gather(cache, world, names, choices):
    rows = np.unique(choices)
    first = cache[world, names[rows[0]]].result()
    if len(rows) == 1:
        return first
    result = first.copy()
    for i in rows[1:]:
        use = choices == i
        result[use] = cache[world, names[i]].result()[use]
    return result


@torch.inference_mode()
def evaluate(out, vision, discs, seventh, workers, arms=ARMS):
    require(workers > 0, "Expected positive workers")
    torch.use_deterministic_algorithms(True)
    readings = routes(out, arms)
    state, _ = original(discs, 960000)
    frozen = state["weights"].numpy()
    codec, net = C.initial(vision, "cuda")
    ids = C.vectors.indices("Vectors", net)
    device_ids = torch.from_numpy(ids).cuda()
    weights = torch.from_numpy(frozen).cuda()
    C.base.M.bind(weights, net.parameters())
    inputs = {w:encode(codec, w) for w in WORLDS}
    truth = C.letters.targets()
    for w, source in (("F", S.N.I.exam), ("G", S.exam)):
        truth[w] = S.GLYPHS[source()["future"][:, :, 6]].reshape(896, 16)
    folder = out/"forecasts"
    folder.mkdir(exist_ok=True)
    anchors, cache, queue = {}, {}, deque()

    def publish():
        arm, report, tick, names, key = queue.popleft()
        selected = {w:gather(cache, w, names, key[w]) for w in WORLDS}
        row = scores(selected, key, truth)
        if tick == 0:
            baseline = json.loads((seventh/"Trade"/f"{report}score_6000.json").read_text())
            require(row == baseline["Key"], "Different vm-00363 opening scores")
        archive(out/arm/f"{report}score_{tick}.json", dict(Key=row), False)
        if not report:
            print(arm, tick, len(cache), "distinct forecasts", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, tick in enumerate(TICKS):
            key = {w:v[i] for w, v in readings.items()}
            for arm in arms:
                for prefix, report in (("", ""), ("slow_", "permanent_")):
                    values = predictors(out/arm/f"{prefix}{tick}.npz", ids, frozen)
                    names = tuple(fingerprint(v) for v in values)
                    for w in WORLDS:
                        for j in np.unique(key[w]):
                            name = names[j]
                            if (w, name) in cache:
                                continue
                            weights.index_copy_(0, device_ids, torch.from_numpy(values[j]).cuda())
                            pixels, sample = forecast(codec, net, inputs[w], w)
                            if tick == 0:
                                with np.load(seventh/"forecasts"/f"{name}.npz") as old:
                                    np.testing.assert_array_equal(pixels, old[w+"_pixels"], strict=True)
                                    np.testing.assert_array_equal(sample, old[w+"_sample"], strict=True)
                            parent = anchors.setdefault(w, (name, pixels))
                            cache[w, name] = pool.submit(answers, folder, w, name, pixels, sample, parent)
                    queue.append((arm, report, tick, names, key))
                    if tick == 0 or len(queue) >= workers*2:
                        publish()
        while queue:
            publish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "seventh"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    evaluate(**vars(p.parse_args()))
