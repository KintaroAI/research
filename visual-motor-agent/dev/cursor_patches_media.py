"""Task 00502. Show the same maze times and visual readouts as in the vm486 design."""
import json

import numpy as np

from boardvision_media import BG, save_chart
from cursortemp_media import video
import cursor_memory_media as media
import cursor_patches as study
from cursor_memory import EXAMPLES, digest, read_arrays, read_frames, truth
from priming_audit import require


def collect(out, source):
    study.admitted(out, source)
    report = json.loads((out / "verified.json").read_text())
    require(report == json.loads((out / "summary.json").read_text()), "Verify before viewing")
    data = read_arrays(source)
    cases = list(EXAMPLES)
    frames = dict(Source=np.repeat(data["frames"][cases, :, None, 8:64],2,axis=2))
    traces = dict(Source=np.repeat(truth(data)[cases, :, None],2,axis=2))
    maps = {}
    for name, count in study.ARMS.items():
        path = out / (name + ".bin")
        require(digest(path) == json.loads((out / (name + ".json")).read_text())["record_sha256"],
                "Different memory records")
        wire = np.memmap(path, "u1", "r", shape=(study.N,2,2,16+4096*count))
        maps[name] = np.array(wire[cases, :, :, :16])
        recorded = read_arrays(out / (name + ".npz"))
        frames[name], traces[name] = recorded["clips"], recorded["readings"][cases]
    for name in media.NAMES:
        np.testing.assert_array_equal(read_frames(frames[name]), traces[name])
    return dict(frame=frames,trace=traces,maps=maps,scores=report["results"])


def chart(rows):
    p = media.chart(rows)
    p.box(0,0,500,50,BG)
    p.text(28,28,"VM 00487    /    CURSOR PATCHES",15,media.MINT,True)
    return p


def scene(rows,i,o,a,t):
    p = media.scene(rows,i,o,a,t)
    p.box(0,0,500,58,BG)
    p.text(25,34,"VM 00487    /    CURSOR PATCHES",16,media.MINT,True)
    return p


def dashboard(rows):
    title = "VISUAL MOTOR &nbsp; / &nbsp; 00486"
    caption = "Each slot holds 1,024 FP32 numbers."
    page = media.dashboard(rows)
    require(title in page and caption in page, "Changed viewer template")
    return page.replace(title,"VISUAL MOTOR &nbsp; / &nbsp; 00487").replace(
        caption,"A record stores its first retained frame plus exact 4 × 4 patch changes. "
        "Each slot is budgeted at 4,096 bytes including padding. The selector sees raw pixels. "
        "Averaged slots are rounded to grayscale bytes.")


def render(out, source):
    rows = collect(out, source)
    (out / "videos").mkdir(exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    save_chart(chart(rows).image, out / "images/accuracy.png")
    (out / "comparison.html").write_text(dashboard(rows))
    sequence = ((0,0,0), (0,0,1), (0,1,1), (1,0,1), (1,1,1))
    video(out, ((scene(rows,i,o,a,t), 7 if t in (0,55) else
                 2 if media.event(rows,i,o,a,t) == "Idle click" else 6)
                for i,o,a in sequence for t in range(56)))


if __name__ == "__main__":
    render(**vars(study.arguments(None)))
