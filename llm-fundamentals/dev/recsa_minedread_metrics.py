"""F523. What happened to the same stories, addresses and correct answers?"""
import numpy as np
from relocate_results import wins

CASES = ('Gap','Lead')
SEARCH = ('Scan','Group')
LOCATORS = ('Base','Random','Hard')
DRAWS = np.random.default_rng(5231).integers(384,size=(5000,384))


def contrast(a,b):
    delta = a.astype(int)-b.astype(int)
    return dict(same=int((a&b).sum()),new=int((a&~b).sum()),lost=int((~a&b).sum()),
                change=[int(delta.sum()),*np.percentile(delta[DRAWS].sum(1),[2.5,97.5]).tolist()])


def new_access(current,previous,now,before,oracle):
    add,drop = current&~previous,previous&~current
    return dict(add=int(add.sum()),add_expected=int(sum(add&oracle)),add_won=int(sum(add&now)),
                drop=int(drop.sum()),drop_expected=int(sum(drop&oracle)),drop_won=int(sum(drop&before)))


def matched(work):
    return 100*max(work)<101*min(work)


def gate(deltas,age4,base,total,budget):
    if not budget:
        return 'unmatched'
    if age4<266 or 10*base<9*total or min(d[0] for d in deltas)<10:
        return 'negative'
    return 'success' if all(d[1]>0 for d in deltas) else 'inconclusive'


def summary(a):
    result = {}
    for c in CASES:
        y = wins(a[c+'Age4_scores']).astype(bool)
        first = a[c+'Age4_first']==a['tgt']
        rows = result[c] = dict(Age4=dict(wins=int(y.sum()),first=int(first.sum()),
                                         both=int(first.all(1).sum())))
        for search in SEARCH:
            view = rows[search] = {}
            addresses,read = {},{}
            for lab in LOCATORS:
                p = c+lab+search
                scores = a[p+'_scores']
                win = read[lab] = wins(scores).astype(bool)
                ok = a[p+'_first']==a['tgt']
                src,dst,slot = a[p+'_address'].T
                hit = addresses[lab] = src//8==a[c+'_cue']//8
                r = view[lab] = dict(wins=int(win.sum()),first=int(ok.sum()),both=int(ok.all(1).sum()),
                    first_new=int((ok&~first).sum()),first_lost=int((~ok&first).sum()),
                    hits=int(hit.sum()),used=int(sum(hit&win)),other=int(sum(~hit&win)),
                    work=int(a[p+'_work'].sum()),fallback=int((slot<0).sum()),
                    Age4=contrast(win,y),preserved=int(sum(win&y&read['Base'])))
                for ref in ('Base','Random'):
                    if ref not in read or ref==lab:
                        continue
                    r[ref] = contrast(win,read[ref])
                    if c=='Gap':
                        r[ref].update(new_access(hit,addresses[ref],win,read[ref],a['oracle']))
                if c=='Gap':
                    expected = hit&a['oracle']
                    r.update(expected=int(expected.sum()),unpredicted=int((~expected&win).sum()),
                             missing=int((expected&~win).sum()),
                             hit_scores_differ=int(np.any(a['oracle_scores'][hit]!=scores[hit],axis=(1,2)).sum()),
                             hit_first_differ=int(np.any(a['oracle_first'][hit]!=a[p+'_first'][hit],axis=1).sum()))
                if search=='Group':
                    scan = wins(a[c+lab+'Scan_scores']).astype(bool)
                    r['Scan'] = contrast(win,scan)
                    r['efficient'] = bool(scan.any() and 5*r['Scan']['same']>=4*scan.sum()
                                          and r['work']<rows['Scan'][lab]['work'])
    result['decision'] = {}
    for search in SEARCH:
        g = result['Gap'][search]['Hard']
        l = result['Lead'][search]
        work = all(matched([result[c][search][lab]['work'] for lab in LOCATORS]) for c in CASES)
        result['decision'][search] = gate([g[v]['change'] for v in ('Base','Random')],
            l['Hard']['Age4']['same'],l['Hard']['Base']['same'],l['Base']['wins'],work)
    return result
