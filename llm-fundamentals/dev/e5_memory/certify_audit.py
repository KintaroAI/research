"""F647. Independent CPU verification of close class decisions and owner outcomes.

Reproduce the F644 ledger. For each flagged slot, rescan the BF16 bank to
check membership of the candidate band. Order those rows by signed rational
squared cosine and compare the unique maximum and margin to the archive.
Unflagged slots retain F644's strict margins and two-score checks.
"""
from decimal import Decimal, localcontext
from fractions import Fraction
import math
from pathlib import Path
import sys

import numpy as np
import torch

from . import canonical_audit as ledger
from . import vocab_audit as old
from .audit import load, require, save
from .campaign import verify
from .canonical_audit import ATOL, CLASSES, SEED, V, WIDTH
from .graph_audit import digest
from .read_audit import archive, requests

BAND = 1.e-10


def integers(row):
    """Align each exact binary significand to a common exponent for this row."""
    parts = [math.frexp(z) for z in row.tolist()]
    require(all(math.isfinite(m) for m,_ in parts), "invalid coordinate")
    e = min(exponent for _,exponent in parts)
    u = [int(math.ldexp(m,53)) << (exponent-e) for m,exponent in parts]
    norm = sum(i*i for i in u)
    require(norm > 0, "zero vector")
    return u,norm


def exact(query, table, ids):
    """The signed square is strictly increasing on the entire real line."""
    x,xx = integers(query)
    def value(k):
        y,yy = integers(table[k])
        dot = sum(i*j for i,j in zip(x,y,strict=True))
        return Fraction(dot*abs(dot),xx*yy)
    ranked = sorted(((value(k),k) for k in ids), key=lambda p:(-p[0],p[1]))
    (a,winner),(b,runner) = ranked[:2]
    require(a>b,"exact top tie")
    # Rationalize subtraction so the decimal margin retains precision even
    # when the angular separation is smaller than the reporting precision.
    def dec(r):
        return Decimal(r.numerator)/Decimal(r.denominator)
    with localcontext() as ctx:
        ctx.prec = 110
        total = dec(abs(a)).sqrt()+dec(abs(b)).sqrt()
        gap = total if a>0>b else dec(a-b)/total
    return winner,runner,gap


def rescan(table, representatives, query):
    """Keep one score per class without materializing the full float64 bank."""
    x = query.double().numpy()
    norm = np.linalg.norm(x)
    require(0 < norm < math.inf, "invalid query norm")
    values = np.empty(len(representatives), dtype=np.float64)
    for start in range(0,len(values),2048):
        sl = slice(start,start+2048)
        block = table[representatives[sl]].double().numpy()
        dots = np.einsum("ij,j->i",block,x)
        lengths = np.sqrt(np.einsum("ij,ij->i",block,block))
        values[sl] = dots/(norm*lengths)
    require(np.isfinite(values).all(), "invalid class cosines")
    kept = values.max()-values <= BAND
    return representatives[kept].tolist(), values[kept]


def check_case(table, reps, query, ids, scores, near, record, verify_layout):
    winner,runner = ids.tolist()
    diff = float(scores[0]-scores[1])
    require((winner,runner,int(near),diff) == (record["winner"],record["runner"],record["near"],
            record["fp64_gap"]), "leader identity or gap")
    kept,measured = rescan(table,reps,query)
    stored = np.asarray(record["scores"],dtype=np.float64)
    require(kept == record["ids"] and len(kept)>near and {winner,runner} <= set(kept) and
            stored.shape == measured.shape and np.isfinite(stored).all() and
            np.allclose(measured,stored,rtol=0,atol=ATOL), "candidate set or scores")
    lookup = dict(zip(kept,measured,strict=True))
    top = np.sort(measured)[-2:][::-1]
    require(np.allclose(top,scores,rtol=0,atol=ATOL), "rescanned leaders")
    secondary = None
    if verify_layout:
        i,j = record["independent_ids"]
        a,b = record["independent_scores"]
        require(i == winner and i!=j and j in lookup and a>=b and
                np.allclose([a,b],[lookup[i],lookup[j]],rtol=0,atol=ATOL) and
                np.allclose([a,b],scores,rtol=0,atol=ATOL), "second-layout winners")
        secondary = a-b
    require(diff<=ATOL or (secondary is not None and secondary<=ATOL),"unflagged extra case")
    chosen,second,gap = exact(query,table,kept)
    saved = Decimal(record["gap"])
    require(chosen==winner and record["exact_runner"]==second and saved.is_finite() and
            saved>0 and abs(saved-gap)<=gap*Decimal("1e-74"), "exact certification mismatch")
    return dict(index=record["index"],winner=chosen,runner=runner,exact_runner=second,
                gap=str(gap),fp64_gap=diff,independent_gap=secondary,
                candidates=len(kept),max_error=float(np.max(np.abs(measured-stored))))


def certificates(table,canonical,x,ids,scores,near,cert,layout=None):
    """Account for the union of flags in both layouts, without duplicating a slot."""
    queries = torch.as_tensor(x).reshape(-1,table.shape[1])
    count = len(queries)
    reps = np.flatnonzero(canonical==np.arange(len(canonical)))
    require(len(reps)==CLASSES, "class set")
    saved = cert["cases"]
    indices = [r["index"] for r in saved]
    flags = near.ravel()
    deployed = set(np.flatnonzero(flags))
    require(cert["slots"]==count and len(saved)==cert["flagged"] and indices==sorted(set(indices)) and
            all(type(i) is int and 0<=i<count for i in indices) and deployed<=set(indices),
            "flag coverage")
    report = [check_case(table,reps,queries[i],ids.reshape(-1,2)[i],scores.reshape(-1,2)[i],
                         flags[i],r,layout is not None) for i,r in zip(indices,saved,strict=True)]
    extra = len(saved)*len(reps)
    exact_count = sum(r["candidates"] for r in report)
    require(cert["extra_scores"]==extra and cert["exact_scores"]==exact_count, "certificate work")
    if layout is not None:
        independent = [r["independent_gap"] for r in report if r["independent_gap"]<=ATOL]
        require(layout["near"]==len(deployed) and layout["verify_near"]==len(independent) and
                (layout["verify_min_gap"]==min(independent) if independent
                 else layout["verify_min_gap"]>ATOL), "independent flag coverage")
    return dict(slots=count,flagged=len(saved),extra_scores=extra,exact_scores=exact_count,cases=report)


def probes(lexical, aliases, previous, out, proof, table):
    require(proof["files"].keys()=={"aliases.json","canonical.npy","probe.json","certs.json"} and
            all(digest(previous/k)==h for k,h in proof["previous"].items()) and
            all(proof["files"][k]==digest(previous/k)
                for k in ("aliases.json","canonical.npy","probe.json")), "F644 replay files")
    before = load(previous/"qualification.json")
    require(all(proof[k]==before[k] for k in ("reader","class_info","vocabulary","lexical")),
            "previous eligibility")
    canonical,sample = ledger.classes(table,aliases,out,proof)
    details = ledger.probes(lexical,out,table,canonical,sample)
    frozen = load(previous/"audit.json")
    require(frozen["stopped"] and frozen["failed"]=="self/unseen" and
            not details["known"]["near"] and details["known"]["literal"]==81 and
            details["unseen"]["literal"]==252 and len(details["unseen"]["near"])==2,
            "prior probe counts")
    recorded,certs = load(out/"probe.json"),load(out/"certs.json")
    require(recorded.keys()==certs.keys()==details.keys()=={"known","unseen"},"probe coverage")
    for group,archive in recorded.items():
        top = np.stack((archive["winners"],archive["runners"]),axis=-1)
        ids = np.asarray(archive["ids"])
        info = certificates(table,canonical,table[ids],top,np.asarray(archive["scores"]),
                            np.asarray(archive["near"]),certs[group])
        expected = frozen["probe"][group]
        current = details[group]
        require(all(current[k]==expected[k] for k in ("n","literal","bytes","changed","min_gap",
                    "direct_sha256","reconstructed_sha256","repaired")), (group,"F644 ledger"))
        for case,old_case in zip(info["cases"],expected["near"],strict=True):
            original = int(ids[case["index"]])
            require(original==old_case["id"] and case["winner"]==old_case["winner"] and
                    case["exact_runner"]==case["runner"]==old_case["runner"] and
                    abs(Decimal(case["gap"])-Decimal(old_case["decimal_gap"]))<Decimal("1e-85"),
                    (original,"original blocked probes"))
            case["id"] = original
        current["certificates"] = info
    return canonical,details


def roundtrip(out,table,canonical):
    cert = load(out/"roundtrip.json")
    names = {c+"_"+k for c in old.CELLS for k in old.CELLS[c]}
    require(cert["files"]=={f:digest(out/f) for f in ("words.npz","rankings.npz")} and
            cert["labels"].keys()==names and cert["ordinary"]==V and
            cert["vocabulary"]==CLASSES and cert["atol"]==ATOL and cert["verify_tile"]==2048,
            "exhaustive search certificate")
    checked = {}
    with (np.load(out/"words.npz",allow_pickle=False) as words,
          np.load(out/"rankings.npz",allow_pickle=False) as ranks):
        fields = {p+"_"+f for p in names for f in ("ids","scores","near")}
        require(len(ranks.files)==len(fields) and set(ranks.files)==fields,"ranking coverage")
        for name in sorted(names):
            x = words[name+"Slots"]
            ids,scores,near = (ranks[name+"_"+k] for k in ("ids","scores","near"))
            require(x.shape==(384,5,WIDTH) and x.dtype==np.float32 and
                    np.array_equal(ids[...,0],words[name+"Open"][:,old.SLOTS]),
                    (name,"deployed class IDs"))
            details,_ = ledger.verify_pair(table,canonical,x,ids,scores,near)
            row = cert["labels"][name]
            check = certificates(table,canonical,x,ids,scores,near,row["near_certificates"],row)
            require(row["slots"]==row["float64_checks"]==1920 and row["disagreements"]==0 and
                    row["comparisons"]==row["verify_comparisons"]==1920*CLASSES and
                    row["extra_scores"]==1920*CLASSES+check["extra_scores"]+check["exact_scores"] and
                    0<=row["runner_up_changes"]<=1920 and 0<=row["max_error"]<=ATOL and
                    row["min_gap"]==details["min_gap"] and 0<=row["verify_min_gap"] and
                    abs(row["verify_min_gap"]-row["min_gap"])<=2*ATOL and
                    all(0<row[k]<math.inf for k in ("search_seconds","verify_seconds")),
                    (name,"independent class check"))
            checked[name] = dict(details,certificates=check,runner_up_changes=row["runner_up_changes"],
                                 verification_error=row["max_error"],near=row["near"],
                                 verify_near=row["verify_near"],verify_min_gap=row["verify_min_gap"])
    work = 11520*CLASSES
    extra,exact_count = (sum(r["certificates"][k] for r in checked.values())
                         for k in ("extra_scores","exact_scores"))
    require(cert["slots"]==11520 and cert["comparisons"]==cert["verify_comparisons"]==work and
            cert["extra_scores"]==extra and cert["exact_scores"]==exact_count and
            cert["total_comparisons"]==2*work+extra+exact_count and cert["peak_bytes"]>0,
            "deployment and verification cost")
    for key in ("search_seconds","verify_seconds"):
        require(math.isclose(cert[key],sum(r[key] for r in cert["labels"].values()),rel_tol=1.e-12),
                (key,"timing"))
    return checked,dict(search_comparisons=work,roundtrip_comparisons=work,
                        extra_scores=extra,exact_scores=exact_count,total_comparisons=2*work+extra+exact_count)


@torch.no_grad()
def run(prior,codes,books,incoming,moments,lexical,aliases,previous,qwen,out,spec):
    from .certify_gate import sources, PREVIOUS
    torch.set_num_threads(1)
    proof = verify(out,spec)
    require(proof["previous"]==PREVIOUS and proof["reader"]==sources(prior,codes,books,incoming,
            moments,lexical,aliases,previous), "admitted F644 ledger")
    tokenizer,reference,soft,discrete = old.sources(
        prior,codes,books,incoming,moments,lexical,qwen,proof)
    table = ledger.source_table(qwen)
    canonical,probe = probes(lexical,aliases,previous,out,proof,table)
    rankings,work = roundtrip(out,table,canonical)
    del table
    panels, events = archive(False)
    choices, mapping = old.words(prior, incoming, moments, lexical, out, events, tokenizer)
    doc = load(out/"test.json")
    require(doc["cells"].keys() == old.CELLS.keys() and
            doc["decision"].keys() == doc["composition"].keys() == set(old.LABELS), "outcome coverage")
    weights = old.paired.resamples(SEED)
    scores, complete, shared = {}, {}, {}
    for cell, kinds in old.CELLS.items():
        trial = doc["cells"][cell]
        schedule = requests("owner", False, panels, events)
        arms, paths = old.answer_checks(cell, trial["rows"], reference[cell]["rows"], soft, discrete,
                                        schedule, choices[cell], tokenizer, shared)
        scores[cell], complete[cell] = old.recount(cell, trial, arms, paths, weights)
        for kind in kinds:
            changed = old.swapped(trial["rows"], choices[cell], kind)
            mapping[cell+"_"+kind]["swap_by_changed_actors"] = changed
    decisions = {k:old.lexical.decide(doc,k,scores,complete) for k in old.LABELS}
    crossed = {k:old.composition(doc,k,scores,complete) for k in old.LABELS}
    solved = {cell:{k:sorted(s) for k,s in groups.items()} for cell,groups in complete.items()}
    files = {k:digest(out/k) for k in (*proof["files"], "qualification.json", "roundtrip.json",
                                      "words.npz", "rankings.npz", "test.json")}
    save(out/"audit.json", dict(files=files, decisions=decisions, composition=crossed, scores=scores,
         mapping=mapping, successful_panels=solved, unique_token_prompts=len(shared),
         ordinary=V, vocabulary=CLASSES, class_info=proof["class_info"], probe=probe, rankings=rankings,
         previous=proof["previous"], threshold=ATOL, band=BAND, seed=SEED, draws=20000, **work))
    print("F647 verified class identities, certified close winners and checked ownership decisions",
          decisions, crossed)


if __name__ == "__main__":
    if len(sys.argv) != 12:
        sys.exit("usage: python -m e5_memory.certify_audit PRIOR CODES BOOKS INCOMING MOMENTS "
                 "LEXICAL ALIASES PREVIOUS QWEN OUT SPEC")
    run(*map(Path, sys.argv[1:]))
