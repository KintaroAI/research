"""Score vm482 endpoint archives. Labels enter after decoding, never during prediction."""
import json

import numpy as np

import cross_data
import cross_discs as discs
import shift_scores
import twins
import vision_drift as study


def letters(images):
    study.require(images.shape == (896,64,64) and images.dtype == np.uint8, "Letter endpoint shape")
    ids, clear = study.glyph_read(images)
    page = cross_data.exam("A")["future"][:, :, 6]
    hits = ids.reshape(7,128,16) == shift_scores.GLYPHS[page]
    return dict(hit=hits, clear=hits & clear.reshape(hits.shape))


def motion(images):
    study.require(images.shape == (1024,64,64) and images.dtype == np.uint8, "Discs endpoint shape")
    records = []
    for seed, block in zip(study.PROBES, np.split(images, 4), strict=True):
        exam, e, s = discs._recording(seed)
        # Keep individual object identities for paired retention.
        row = {name: [] for name in ("hit", "missing", "centre", "area", "poison", "poison_missing")}
        for th in exam.things(e, s+8):
            study.require(th["ok"].all(), "Expected every disc to be visible")
            shift, gain = discs.W.locate(block, th)
            found = gain > 0
            held = found & (np.hypot(*shift.T) <= discs.W.HOLD)
            if th["kind"] == "food":
                d, detected, area = twins.centre(block, th)
                np.testing.assert_array_equal(found, detected)
                row["hit"].append(held)
                row["missing"].append(~found)
                row["centre"].append(detected & (d <= discs.W.HOLD))
                row["area"].append(area)
            else:
                study.require(th["kind"] == "poison", "Unexpected object")
                row["poison"].append(held)
                row["poison_missing"].append(~found)
        records.append({k: np.stack(v, 1) for k,v in row.items()})
    result = {k: np.concatenate([d[k] for d in records]) for k in records[0]}
    study.require(all(x.shape == (1024,2) for x in result.values()), "Invalid object count")
    return result


def metrics(signals, original):
    hit = signals["hit"]
    values = dict(n=hit.size, hits=int(hit.sum()), paired=shift_scores.paired(original, hit))
    if "clear" in signals:
        values.update(pages=int(hit.all(axis=2).sum()), clear=int(signals["clear"].sum()),
                      by_age=hit.sum((1,2)).tolist(),
                      by_recording=hit.reshape(7,4,32,16).sum((0,2,3)).tolist())
    else:
        for name in ("missing", "centre", "poison", "poison_missing"):
            values[name] = int(signals[name].sum())
        values["area_mean"] = float(signals["area"].mean())
        values["by_recording"] = hit.reshape(4,256,2).sum((1,2)).tolist()
    return values


def comparison(reference, row):
    n = reference["forecast"]["n"]
    drop = reference["forecast"]["hits"] - row["forecast"]["hits"]
    optics = reference["optical"]["hits"] - row["optical"]["hits"]
    big, preserved = 10*drop >= n, 50*optics <= n
    return dict(forecast_loss=drop, optical_loss=optics, substantial=big,
                recognition_preserved=preserved, separated=big and preserved)


def score(out, data):
    study.sources(data)
    config = json.loads((out/"config.json").read_text())
    study.require(config["inputs"] == study.SOURCES, "Wrong source manifest")
    summary, outcomes = {}, {}
    for world, (history, future) in study.observations().items():
        read = letters if world == "A" else motion
        reference, rows, checks = {}, {}, {}
        for name in study.ARMS:
            rows[name] = {}
            with np.load(out/"pixels"/f"{world}_{name}.npz", allow_pickle=False) as archive:
                for kind in study.KINDS:
                    signals = read(archive[kind])
                    if name == "Original":
                        reference[kind] = signals["hit"]
                    rows[name][kind] = metrics(signals, reference[kind])
                    for k, x in signals.items():
                        outcomes[f"{world}_{name}_{kind}_{k}"] = x
            checks[name] = comparison(rows["Original"], rows[name])
            print(world, name, {k: row["hits"] for k,row in rows[name].items()}, flush=True)
        controls = {}
        for kind, pixels in (("actual", future[:, study.endpoint(world)]), ("copy", history[:, -1])):
            controls[kind] = metrics(read(pixels), reference["forecast"])
        study.require(controls["actual"]["hits"] == controls["actual"]["n"], "True-answer control failed")
        for key in ("forecast", "optical"):
            study.require(rows["Original"][key]["hits"] == config["original"][world][key]["current"],
                          "Changed original scores")
        summary[world] = dict(controls=controls, arms=rows, comparisons=checks,
                              primary=checks["Both20000"])
    with (out/"outcomes.npz").open("xb") as handle:
        np.savez_compressed(handle, **outcomes)
    study.write(out/"summary.json", summary)


if __name__ == "__main__":
    score(*study.arguments())
