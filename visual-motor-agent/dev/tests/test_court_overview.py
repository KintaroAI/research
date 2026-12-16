"""The summary figure uses the right offset and domain-specific controls."""
import json

from PIL import Image
import pytest

import court_overview as O


def test_pair_order_figure_and_missing_offset(tmp_path):
    groups = ((179, "Camera", "Silent", ("Given",)),)
    for number, kind, change in [(169, "food", -.05), (179, "ball", .12)]:
        root = tmp_path / f"exp_{number:05d}"
        root.mkdir()
        def record(x):
            verdict = "behind" if x < 0 else "ahead"
            return dict(mean=[x, x], delta=[[x, x]]*4, verdict=verdict, omissions=[verdict]*6)
        d = {f"Given minus Silent {kind} +8": record(-change), f"Given minus Silent {kind} +16": record(change)}
        (root / "decisions.json").write_text(json.dumps(d))
    rows = O.collect(tmp_path, groups)
    assert rows == [("Camera", "Given", "Silent", (-5, "behind", 6), (12, "ahead", 6))]
    target = tmp_path / "example.png"
    O.draw(rows, target)
    with Image.open(target) as image:
        assert image.width <= 960 and target.stat().st_size <= 200000
    del d["Given minus Silent ball +16"]
    (root / "decisions.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="Different comparisons"):
        O.collect(tmp_path, groups)
