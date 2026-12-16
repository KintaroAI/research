"""Check the layout independently from the scoring and rendering processes."""
import json

import numpy as np

import forecast_report as R


def test_report_distinguishes_mean_end_seed_and_earlier_saves(tmp_path, capsys):
    numbers = np.zeros((4, 2, 12, 5))
    numbers[:, 1, -1, :] = .5
    numbers[:, :, :6, :] = 1
    fields = ("food", "line", "rmse", "centre", "lost", "poison", "small", "large", "straight",
              "turn", "still", "area", "along", "aside")
    data = {"A_" + key: numbers for key in fields}
    data["A_unique"] = np.full((4, 2, 12), 256)
    np.savez(tmp_path / "forecast.npz", **data, steps=np.arange(5, 61, 5)*1000, ticks=[8,16,32,64,100])
    result = dict(mean=[.031, -.021], verdict="unresolved", omissions=["unresolved"] * 4 + ["ahead"] * 2)
    (tmp_path / "decisions.json").write_text(json.dumps({f"A minus B {key} +8": result for key in ("food", "centre")}))
    R.report(tmp_path)
    text = capsys.readouterr().out
    assert "| A | 4.2 | 4.2 | 4.2 | 4.2 | 4.2 |" in text
    assert "| A | 2 | 8.3 | 8.3 | 50.0 | 50.0 |" in text
    assert "| A minus B | +8 | +3.1 | -2.1 | unresolved | 4/6 | unresolved |" in text
