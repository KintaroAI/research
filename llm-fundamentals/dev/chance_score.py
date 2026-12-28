"""F140. Compare a second opportunity with the original calls and a blind assignment."""
from pathlib import Path
import json
import sys

import numpy as np

from return_score import score as original, LOG, N, STREAMS, PARTS, SEEDS


def late_outcome(raw, busy):
    """Counterfactual on a skipped call. No retrospective mixing of targets 33–64."""
    observed = raw[:,32:64].sum(1,dtype=float)
    winner = observed.argmin(1)
    totals = np.cumsum(raw[:,64:],axis=1,dtype=float)
    i = np.arange(len(raw))
    lead = totals[i,:,1-winner] - totals[i,:,winner]
    hit = lead >= 8*LOG
    duration = np.where(hit.any(1),1+hit.argmax(1),64)
    seen = totals[i,duration-1]
    together = LOG-np.logaddexp(-seen[:,0],-seen[:,1])
    rest = totals[i,-1,winner]-seen[i,winner]
    loss = (observed[:,busy]+together+rest)/(96*LOG)
    return winner, duration, loss


def on_stream(raw, busy, cutoff, late_cutoff):
    scores, prefixes, early_steps, winner = original(raw, busy, cutoff)
    late_winner, late_steps, conditional = late_outcome(raw, busy)
    early = prefixes == 2
    late = ~early & (raw[:,32:64,busy].mean(1,dtype=float)/LOG > late_cutoff)
    calls = np.where(early,32,np.where(late,64,0))
    duration = np.where(late,late_steps,early_steps)
    bpc = np.empty((len(raw),7))
    bpc[:,[0,1,2,5,6]] = scores
    bpc[:,3] = np.where(late,conditional,scores[:,2])
    # Reserve column 4 for the result IF all first skips get a late call.
    # The blind control is applied after computing the call rate for the pair.
    bpc[:,4] = np.where(early,scores[:,2],conditional)
    bills = np.full(bpc.shape,128.)
    bills[:,0] = 256
    bills[:,1] = 160
    bills[:,2] = np.where(early,160+early_steps.astype(int),128)
    bills[:,3] = np.where(late,192+late_steps,bills[:,2])
    bills[:,4] = np.where(early,bills[:,2],192+late_steps)
    return bpc, bills, calls, duration, winner, late_winner


def blind(calls, bpc, forecasts):
    """Exact expectation when matching late counts among the same pair's initial skips."""
    eligible = calls[:,:,64:] != 32
    p = float((calls[:,:,64:]==64).sum()/eligible.sum()) if eligible.any() else 0.
    for values in (bpc,forecasts):
        values[...,4] = values[...,2]+p*(values[...,4]-values[...,2])
    return p
