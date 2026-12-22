"""Task 00378. Live and confirmed open forecasts after the seventh arrival."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import cede_eval as C
import cross_data
from folio_eval import archive, decode
import nearby_eval as N
from priming_audit import require
from repack_eval import ROWS as FAMILIAR
from seventh_inputs import ARMS, TICKS, exam
from shift_scores import GLYPHS
from stream_live import save
from trace_train import original
from veto_eval import fingerprint


ROWS = {**FAMILIAR, "G": 896}


def inventory(out, frozen, arms=ARMS, ticks=TICKS):
    """Route 5 always names the fixed reference. Append it after the actual private rows."""
    ids, unique, records = None, {}, {}
    for arm in arms:
        folder = out/arm
        with np.load(folder/"selection.npz") as data:
            np.testing.assert_array_equal(data["ticks"], np.asarray(ticks, np.int64), strict=True)
            routes = {w:data[w+"_route"] for w in ROWS}
        for w, routes_w in routes.items():
            require(routes_w.shape == (len(ticks), ROWS[w]) and routes_w.dtype == np.uint8,
                    "Unexpected visual routes")
        count = 4
        for i, tick in enumerate(ticks):
            for prefix, report in (("", ""), ("slow_", "permanent_")):
                with np.load(folder/f"{prefix}{tick}.npz") as data:
                    current, values = data["indices"], data["values"]
                if ids is None:
                    ids = current
                    require(ids.dtype == np.int64 and ids.shape == (C.vectors.PRIVATE,)
                            and 0 <= ids[0] and ids[-1] < len(frozen) and (np.diff(ids) > 0).all(),
                            "Invalid private coordinates")
                np.testing.assert_array_equal(current, ids, strict=True)
                n = len(values)
                require(n == count or (not prefix and arm == "Trade" and tick > 0 and count == 4 and n == 5),
                        "Invalid number of private predictors")
                count = n
                require(values.shape == (n, len(ids)) and values.dtype == np.float32
                        and np.isfinite(values).all(), "Bad private vector")
                key = {}
                for w, route in routes.items():
                    row = route[i]
                    require(((row < n) | (row == 5)).all(), "Unavailable private slot")
                    key[w] = np.where(row == 5, np.uint8(n), row)
                predictors = np.vstack((values, frozen[ids]))
                names = tuple(fingerprint(v) for v in predictors)
                unique.update(zip(names, predictors, strict=True))
                records[arm, report, tick] = names, key
    return ids, unique, records


def queries(codec):
    """The automatic reader predicts the final eight observed images from the first 16."""
    chunks = []
    for pages in np.split(exam()["history"].reshape(896, 24, 16), 14):
        x = torch.from_numpy(cross_data.render(pages)).cuda()
        masked = x.clone()
        masked[:, 16:] = 0
        prefix = codec.codes(masked)[:, :4].contiguous()
        masked[:, :16] = 0
        masked[:, 16:] = x[:, 16:]
        target = codec.codes(masked)[:, 4:]
        whole = codec.codes(x)
        require(torch.equal(torch.cat((prefix, target), 1), whole), "Evidence crossed the split")
        chunks.append((prefix, target, x[:, 16:], whole))
    return chunks


@torch.inference_mode()
def forecasts(out, vision, frozen, ids, unique):
    folder = out/"forecasts"
    folder.mkdir(exist_ok=True)
    torch.use_deterministic_algorithms(True)
    codec, net = C.initial(vision, "cuda")
    np.testing.assert_array_equal(ids, C.vectors.indices("Vectors", net), strict=True)
    cases = {w:C.base.inputs(codec, w) for w in C.base.WORLDS}
    extra = {"D":C.letters.extra_inputs(codec), "Discs":C.veto.court_inputs(codec)}
    nearby = {"F":N.nearby_queries(codec), "G":queries(codec)}
    for i, (name, values) in enumerate(unique.items(), 1):
        weights = C.reconstruct(frozen, ids, values)
        data = C.base.candidate(codec, net, weights, cases)
        for k, v in C.base.candidate(codec, net, weights, extra).items():
            w, field = k.split("_")
            data[{"D":"E", "Discs":"Breakout"}[w]+"_"+field] = v
        for w, inputs in nearby.items():
            for k, v in C.base.candidate(codec, net, weights, {"D":inputs}).items():
                data[w+k[1:]] = v
        save(folder/f"{name}.npz", data)
        print("Saved predictor", i, "of", len(unique), name, flush=True)


def unpack(data):
    result = N.unpack(data)
    loss, pixels, sample = (data["G_"+k] for k in ("loss", "pixels", "sample"))
    require(loss.shape == (896, 2) and loss.dtype == np.float32 and (loss >= 0).all()
            and np.isfinite(loss.sum(1)).all(), "Invalid G evidence")
    require(pixels.shape == (896, 64, 64) and sample.shape == (2, 8, 64, 64)
            and pixels.dtype == sample.dtype == np.uint8, "Invalid G forecast")
    np.testing.assert_array_equal(sample[:, 6], pixels[list(C.base.SAMPLES["D"])], strict=True)
    cells = np.broadcast_to(np.arange(16), (7, 128, 16))
    answers = decode(pixels.reshape(7, 128, 64, 64), cells)[0].reshape(896, 16)
    result["G"] = loss.sum(1), answers
    return result


def table(slots, key, truth, copy):
    rows = N.table(slots, key, truth, copy)
    dg = truth["D"] != truth["G"]
    fg = truth["F"] != truth["G"]
    require((dg.sum(1) == 3).all() and (fg.sum(1) == 6).all()
            and np.array_equal(fg, dg | (truth["D"] != truth["F"])), "Wrong G conflict cells")
    answers = {w:np.stack([s[w][1] for s in slots]) for w in ("D", "F", "G")}
    auto = {w:np.stack([s[w][0] for s in slots]).argmin(0) for w in answers}
    choices = {"Key":key, "Auto":auto}
    for i, name in enumerate(C.veto.methods(len(slots))):
        choices[name] = {w:np.full(896, i) for w in answers}
    for method, ids in choices.items():
        d, f, g = (answers[w][ids[w], np.arange(896)] == truth[w] for w in ("D", "F", "G"))
        counts = dict(DG=int((dg & d & g).sum()), FG=int((fg & f & g).sum()),
                      DFG=int((fg & d & f & g).sum()))
        row = rows[method]
        row.update(counts)
        row["pct"].update(G=100*float(g.mean()), G_conflict=100*float(g[dg].mean()),
                          D_on_G=100*float(d[dg].mean()),
                          DG=100*counts["DG"]/2688, FG=100*counts["FG"]/5376,
                          DFG=100*counts["DFG"]/5376)
        row["choice"]["G"] = np.bincount(ids["G"], minlength=len(slots)).tolist()
    return rows


def evaluate(out, vision, discs, workers):
    require(workers > 0, "Need CPU workers for scoring")
    state, _ = original(discs, 960000)
    frozen = state["weights"].numpy()
    ids, unique, records = inventory(out, frozen)
    pending = {k:v for k, v in unique.items() if not (out/"forecasts"/f"{k}.npz").is_file()}
    if pending:
        forecasts(out, vision, frozen, ids, pending)
    truth = C.letters.targets()
    for w, source in (("F", N.I.exam), ("G", exam)):
        truth[w] = GLYPHS[source()["future"][:, :, 6]].reshape(896, 16)
    C.cross_discs.cases()
    copy = C.court.measure(C.court.visible()[:, -1])

    def read(name):
        with np.load(out/"forecasts"/f"{name}.npz") as f:
            return unpack(f)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cache = dict(zip(unique, pool.map(read, unique), strict=True))
    for (arm, report, tick), (names, key) in records.items():
        rows = table([cache[k] for k in names], key, truth, copy)
        archive(out/arm/f"{report}score_{tick}.json", rows, False)
        print(arm, report or "live", tick, rows["Key"]["pct"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    evaluate(**vars(p.parse_args()))
