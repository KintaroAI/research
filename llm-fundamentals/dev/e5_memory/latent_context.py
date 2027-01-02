"""F625. Paragraph contexts in F619 article order, without similarity sorting."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .audit import load, log, require
from .model import digest


MANIFEST = "df9478b01097f0df9d178f2a52b753dd4d5f679e30461aeb8258c5b8b4d13f16"
COUNTS = {"train":13684, "dev":1707, "test":1693}


def _source(work, split):
    require(split in COUNTS, "unknown F619 split")
    path = Path(work)/"manifest.json"
    require(digest(path) == MANIFEST, "changed F619 manifest")
    meta = load(path)
    sidecar = path.with_name(split+".jsonl")
    require(digest(sidecar) == meta["provenance"][sidecar.name], "changed context provenance")
    return meta, sidecar


def contexts(work, split):
    """Columns are j-2, j-1, j+1, j+2, j, then the center k//2 places ahead."""
    meta, sidecar = _source(work, split)
    articles = {a:{} for a in meta["articles"][split]}
    for row in log(sidecar):
        paragraphs = articles[row["article"]]
        j = row["paragraph"]
        candidate = (row["start"], row["pos"])
        paragraphs[j] = min(paragraphs.get(j, candidate), candidate)

    output = []
    for paragraphs in articles.values():
        counts = Counter(pos for _,pos in paragraphs.values())
        # Leave gaps at ambiguous or missing paragraphs. Never close them up.
        rep = {j:pos for j,(_,pos) in paragraphs.items() if counts[pos] == 1}
        centers = [j for j in sorted(rep) if all(i in rep for i in range(j-2, j+3))]
        k = len(centers)
        if k < 6:
            continue
        for i,j in enumerate(centers):
            other = centers[(i+k//2) % k]
            output.append([rep[t] for t in (j-2, j-1, j+1, j+2, j, other)])
    indices = np.asarray(output, dtype=np.int64)
    require(indices.shape == (COUNTS[split], 6) and
            np.all(np.diff(np.sort(indices, axis=1), axis=1) > 0), (split, "context selection"))
    return indices


def audit_contexts(work, split, indices):
    """Replay the table from archive ownership, paragraph runs and target rotations."""
    meta, sidecar = _source(work, split)
    require(isinstance(indices, np.ndarray) and indices.dtype == np.int64
            and indices.shape == (COUNTS[split], 6), (split, "context layout"))
    archive = sidecar.with_suffix(".npz")
    require(digest(archive) == meta["files"][archive.name], "changed F619 archive")
    with np.load(archive) as data:
        positions, owners = data["pos"], data["article"]
    require(np.all((indices >= 0) & (indices < len(owners))), "invalid window position")

    # Let archive rows identify windows and their articles. Multiple questions
    # about one window in a paragraph do not make its provenance ambiguous.
    locations = defaultdict(set)
    choices = defaultdict(set)
    for pos,row in zip(positions, log(sidecar), strict=True):
        article, paragraph = int(owners[pos]), row["paragraph"]
        require(pos == row["pos"] and article == row["article"], "annotation alignment")
        locations[int(pos)].add((article, paragraph))
        choices[article, paragraph].add((row["start"], int(pos)))
    require(len(locations) == len(owners), "incomplete window provenance")
    documents = defaultdict(list)
    for (article, paragraph), options in sorted(choices.items()):
        _, pos = sorted(options)[0]
        if len(locations[pos]) == 1:
            documents[article].append((paragraph, pos))

    # A sliding run of five distinct paragraph numbers fits exactly when its
    # endpoints differ by four. Rotate the complete list of hidden windows.
    offset = 0
    for article in meta["articles"][split]:
        doc = documents[article]
        spans = [doc[j:j+5] for j in range(len(doc)-4) if doc[j+4][0]-doc[j][0] == 4]
        if len(spans) < 6:
            continue
        targets = [span[2][1] for span in spans]
        half = len(targets)//2
        for span, displaced in zip(spans, targets[half:]+targets[:half], strict=True):
            left, before, center, after, right = (pos for _,pos in span)
            actual = indices[offset].tolist()
            require(len(set(actual)) == 6 and actual ==
                    [left, before, after, right, center, displaced],
                    (split, article, span[2][0], "context provenance"))
            offset += 1
    require(offset == len(indices) == len(set(indices[:,4])) and
            set(indices[:,4]) == set(indices[:,5]), (split, "target permutation"))
    return offset
