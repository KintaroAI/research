"""Target-matched vision failures and group-only choices on fixed open observations."""
import json

import numpy as np


def paired(before, after, old_read, new_read):
    """P4, both new modules at 20k. Keep the full denominator even when few targets survive."""
    if not all(x.shape == before.shape and x.dtype == bool for x in (before, after, old_read, new_read)):
        raise ValueError("Need aligned binary measurements")
    readable = old_read & new_read
    lost, gained = before & ~after, after & ~before
    loss, gain = int((lost & readable).sum()), int((gained & readable).sum())
    groups = {"lost": lost & old_read, "kept": before & after & old_read}
    return {
        "targets": before.size, "forecast_loss": int(lost.sum()), "forecast_gain": int(gained.sum()),
        "readable_both": int(readable.sum()), "loss_readable": loss, "gain_readable": gain,
        "net_points": 100 * (loss - gain) / before.size,
        "substantial_on_readable": (loss - gain) * 10 >= before.size,
        "optical_loss_over_total_by_forecast": {
            name: [int((mask & ~new_read).sum()), int(mask.sum())] for name, mask in groups.items()
        },
    }


def drift(folder):
    summary = json.loads((folder / "summary.json").read_text())
    result = {}
    with np.load(folder / "outcomes.npz") as data:
        for world in ("A", "Discs"):
            result[world] = row = paired(
                data[f"{world}_Original_forecast_hit"], data[f"{world}_Both20000_forecast_hit"],
                data[f"{world}_Original_optical_hit"], data[f"{world}_Both20000_optical_hit"])
            # The two published marginal tables constrain, but do not give, their intersection.
            old = summary[world]["arms"]["Both20000"]
            assert row["forecast_loss"] == old["forecast"]["paired"]["lost"]
            assert row["forecast_gain"] == old["forecast"]["paired"]["gained"]
            assert row["readable_both"] == old["optical"]["paired"]["both"]
    return result


def routing(folder):
    # P6. Routing was saved in random presentation order. Targets are in original order.
    with np.load(folder / "routing.npz") as rows:
        order = rows["order"]
        np.testing.assert_array_equal(np.sort(order), np.arange(3144))
        delta = (rows["original"] - rows["standard"])[np.argsort(order)]
        chosen = rows["choice"][np.argsort(order)]
        np.testing.assert_array_equal(delta > 0, chosen)
    with np.load(folder / "observed.npz") as frames:
        clips = frames["clips"].astype(np.int16)
        original_error = np.abs(frames["original"] - clips).sum(axis=(1, 2, 3))
        standard_error = np.abs(frames["standard"] - clips).sum(axis=(1, 2, 3))
        np.testing.assert_array_equal(original_error - standard_error, delta)
    with np.load(folder / "outcomes.npz") as outputs:
        np.testing.assert_array_equal(chosen, outputs["Chosen"])
        result = {}
        for world, start, n, width in (("A", 0, 896, 16), ("Discs", 896, 1024, 2)):
            select = chosen[start:start + n]
            # Seven ages of four recording blocks for A. One block per recording for Discs.
            by_record = np.arange(n).reshape(-1, 4, 32 if world == "A" else 256).transpose(1, 0, 2)
            original, standard, deployed = [
                outputs[f"{world}_{arm}_forecast_hit"].reshape(n, width)
                for arm in ("Original", "Standard", "Chosen")
            ]
            np.testing.assert_array_equal(np.where(select[:, None], standard, original), deployed)
            expected, counts = 0.0, []
            for ids in by_record.reshape(4, -1):
                rate = select[ids].mean()
                expected += (1 - rate) * original[ids].sum() + rate * standard[ids].sum()
                counts.append(int(select[ids].sum()))
            # On this archive no old history used Standard, so no lost/gained margin comparison exists.
            if any(counts):
                raise ValueError("Nonempty comparison needs per-history margins")
            result[world] = dict(standard_by_record=counts, expected_hits=float(expected),
                                 chosen_hits=int(deployed.sum()), targets=deployed.size,
                                 losing_vs_gaining_margin=None)

    # Every cursor clip selected Standard. Each group's rate is therefore exactly one.
    # Group weighting collapses to the fixed Standard arm, including its pixel denominators.
    if not chosen[1920:].all():
        raise ValueError("Mixed cursor groups require weights")
    summary = json.loads((folder / "summary.json").read_text())
    arms = summary["arms"]
    cursor = arms["Standard"]["mixed_cursor"]
    if cursor != arms["Chosen"]["mixed_cursor"] or not summary["passes"]:
        raise ValueError("Cursor equivalence or the original gates failed")
    result["cursor"] = {k: cursor[k] for k in ("clips", "exact_clips", "edge_mae", "object_mae")}
    result["cursor"]["group_standard"] = {g: row["clips"] for g, row in cursor["groups"].items()}
    return result


def analyze(root):
    return {"V482": drift(root / "V482"), "V484": routing(root / "V484")}
