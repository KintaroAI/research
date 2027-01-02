"""F647. Certify close FP64 winners without changing any F644 decision."""
from decimal import Decimal, localcontext
from functools import cmp_to_key
import math

import torch

from .audit import require
from .canonical import ATOL, BATCH, _unit

BAND = 1.e-10


def _integers(row):
    """Scale one finite binary vector by a common power of two, exactly."""
    values = row.tolist()
    require(values and all(map(math.isfinite, values)), "nonfinite coordinate")
    parts = [x.as_integer_ratio() for x in values]
    scale = max(d for _,d in parts)  # Every denominator divides the largest.
    v = [n*(scale//d) for n,d in parts]
    norm2 = sum(x*x for x in v)
    require(norm2 > 0, "zero vector")
    return v, norm2


def _compare(a, b):
    """Positive iff the signed cosine of a is larger for the shared query."""
    x, r = a
    y, s = b
    sign = (x > 0) - (x < 0)
    other = (y > 0) - (y < 0)
    if sign != other:
        return sign - other
    return sign * (x*x*s - y*y*r)


def _gap(q, a, b):
    # For close values of matching sign, divide the exact difference of squares
    # by their sum. Decimal reporting is separate from the integer decision.
    x, r = a
    y, s = b
    with localcontext() as ctx:
        ctx.prec = 80
        u = Decimal(x)/Decimal(q*r).sqrt()
        v = Decimal(y)/Decimal(q*s).sqrt()
        if x*y > 0:
            return Decimal(x*x*s - y*y*r)/Decimal(q*r*s)/(u+v)
        return u-v


def _leaders(query, candidates):
    x, q = _integers(query)
    products = []
    for candidate in candidates:
        v, r = _integers(candidate)
        products.append((sum(a*b for a,b in zip(x, v, strict=True)), r))
    # Input is in increasing ID order. Sorting stays stable on runner-up ties.
    order = sorted(range(len(products)), key=cmp_to_key(
        lambda i,j: _compare(products[j], products[i])))
    i, j = order[:2]
    a, b = products[i], products[j]
    require(_compare(a,b) > 0, "exact cosine tie at first place")
    return i, j, str(_gap(q,a,b))


@torch.no_grad()
def certify(v, weight, slots, ids, scores, near, *, force=None):
    """Certify flagged rows from v.search(slots). Index raw weight by ordinary token ID.

    force additionally selects slots flagged by the independent tiled scan.
    The certificate covers all representatives in the wider FP64 candidate band.
    """
    shape = slots.shape[:-1]
    require(slots.is_floating_point() and slots.numel() and slots.ndim > 0 and
            weight.ndim == 2 and weight.is_floating_point() and
            str(weight.dtype) == v.info["source_dtype"] and
            weight.shape[1] == slots.shape[-1] == v.table.shape[1] and
            weight.device == slots.device == v.table.device and v.ids[-1].item() < len(weight),
            "slot and source alignment")
    require(ids.shape == scores.shape == (*shape,2) and near.shape == shape and
            ids.dtype == near.dtype == torch.long and scores.dtype == torch.float64 and
            ids.device == scores.device == near.device == slots.device, "ranking layout")
    require(torch.isfinite(slots).all().item() and (slots != 0).any(-1).all().item(),
            "invalid cosine vector")
    gap = scores[...,0] - scores[...,1]
    require(torch.isfinite(scores).all().item() and (gap >= 0).all().item() and
            ((near >= 0) & (near < len(v.ids))).all().item() and
            torch.equal(near > 0, gap <= ATOL) and (ids[...,0] != ids[...,1]).all().item(),
            "invalid ranking or near flag")
    flagged = near > 0
    if force is not None:
        require(force.shape == shape and force.dtype == torch.bool and force.device == slots.device,
                "additional flag layout")
        flagged = flagged | force

    flat = slots.reshape(-1,slots.shape[-1])
    indices = flagged.flatten().nonzero().flatten()
    cases = []
    with torch.autocast(device_type=slots.device.type, enabled=False):
        for batch in indices.split(BATCH):
            if not len(batch):
                continue
            cosine = _unit(flat[batch]) @ v.table.T
            for index, row in zip(batch.tolist(), cosine, strict=True):
                columns = (row.max()-row <= BAND).nonzero().flatten()
                chosen = v.ids[columns]
                candidates = chosen.tolist()
                first, second = ids.reshape(-1,2)[index].tolist()
                count = int(near.flatten()[index])
                require(first in candidates and second in candidates and len(candidates) > count,
                        (index, "missing FP64 contenders"))
                pair = columns[[candidates.index(first), candidates.index(second)]]
                require((row[pair]-scores.reshape(-1,2)[index]).abs().max().item() <= ATOL,
                        (index, "changed FP64 pair"))
                raw = weight.index_select(0, chosen)
                require((_unit(raw)-v.table[columns]).abs().max().item() <= ATOL,
                        (index, "changed input rows"))
                win, runner, margin = _leaders(flat[index].cpu(), raw.cpu())
                require(candidates[win] == first, (index, "exact winner disagrees with FP64",
                                                   first, candidates[win]))
                cases.append(dict(index=index, winner=first, runner=second, near=count,
                                  ids=candidates, scores=row[columns].tolist(),
                                  exact_runner=candidates[runner], gap=margin,
                                  fp64_gap=float(gap.flatten()[index])))
    return dict(slots=len(flat), flagged=len(indices), extra_scores=len(indices)*len(v.ids),
                exact_scores=sum(len(c["ids"]) for c in cases), cases=cases)


def search(v, weight, slots):
    """Keep F644's FP64 choices and near counts, adding a certificate for each flag."""
    ids, scores, near = v.search(slots)
    return ids, scores, near, certify(v, weight, slots, ids, scores, near)
