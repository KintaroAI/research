"""F132. Attribute the alarm and check F131 criteria separately for each seed."""
import json
from pathlib import Path
import sys

import numpy as np

from first_gradual import ARMS, SEEDS
from rare_passages import flag, losses
from rolling_loss import OFFSETS, CLOCK, save
from rolling_score import decision, evaluate
from twice_score import verdict

START = OFFSETS['Fresh']


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0])+1 if len(idx) else None


def evidence(events, labels, t):
    assert first(events['Twice']) == t
    if t is None:
        return None
    hits = np.flatnonzero(events['Both'][:t])+1
    assert hits[-1] == t and t-hits[-2] < 128
    backup = CLOCK*((t-1)//CLOCK)
    return dict(previous=int(hits[-2]), backup=backup, age=t-backup,
                plays=int(labels[:max(0, t-START)].sum()),
                saved=int(labels[:max(0, backup-START)].sum()))


def gates(scores, onset, control, rolling):
    r = decision(dict(scores, Loss=scores['Rolling']), dict(Loss=rolling, Rolling=rolling), START)['Rolling']
    if r['timely'] and scores['Rolling']['trigger'] < onset:
        r.update(timely=False, passed=False, saved=False)
    return r, verdict(scores, START, onset, control, r['passed'])


def viewer(payload):
    # Reuse F131's interactive probe and assignment explorer for these two cases.
    page = Path(__file__).with_name('twice_score.html.in').read_text()
    edits = [
        ('F131', 'F132'),
        ('Two unusually hard passages', 'A gradual first encounter'),
        ('SG/Gradual', '02/Gradual'),
        ('Prior training and schedule', 'Stories-only initialization'),
        ('<p>Twice waits', '<p>Each reader practiced on 32,768 stories before this stream. '
         'Shakespeare now rises from 32 to 480 passages per 1,024.</p><p>Twice waits'),
        ('<div class="summary"', '<p id="alarm"></p><div class="summary"'),
        ('const time=t===', """const a=c.evidence
 el('alarm').textContent=(a?'Twice found hard passages at '+fmt(a.previous)+' and '+fmt(c.arms.Twice.trigger)+
  '. The snapshot was '+fmt(a.age)+' passages old and had seen '+fmt(a.saved)+' of the '+fmt(a.plays)+
  ' Shakespeare passages so far.':'Twice never split.')+' Rolling '+(c.rolling.passed?'passed':'missed')+
  ' its criteria. Its plain control '+(c.rollingControl?'alerted at '+fmt(c.rollingControl):'stayed quiet')+'.'
 const time=t==="""),
        ("const failures=Object.keys({...labels,rolling:'versus Rolling',saved:'savings'}).filter(k=>!c.gates[k])",
         "const terms={...labels,rolling:'versus Rolling',saved:'savings'}\n"
         " const failures=Object.keys(terms).filter(k=>!c.gates[k]).map(k=>terms[k])")]
    for old, new in edits:
        assert old in page
        page = page.replace(old, new)
    return page.replace('@DATA@', json.dumps(payload, allow_nan=False))


def main(root):
    with np.load(root/'data.npz') as z:
        flags = z['fresh_labels']
    onset = START+first(flags)
    cases, choices, labels = {}, {}, {}
    for s in SEEDS:
        key = s+'/Gradual'
        labels[key] = ''.join(map(str, flags.astype(int)))
        base = root/s/'Fresh'
        arms = {k: evaluate(base/k, 'Fresh', flags) for k in ARMS}
        choices[key] = {}
        for k in ARMS:
            with np.load(base/k/'trace.npz') as z:
                choices[key][k] = ''.join(map(str, z['updates']))
                if k == 'Single':
                    events = flag(losses(z['online'][:, :, 0]))
        with np.load(root/s/'Control'/'Monitor'/'trace.npz') as z:
            quiet = flag(losses(z['online'][:, :, 0]))
        ctrl, ctl_mean = first(quiet['Twice']), first(quiet['Mean'])
        assert first(events['Mean']) == arms['Rolling']['trigger']
        detail = evidence(events, flags, arms['Twice']['trigger'])
        rolling, result = gates(arms, onset, ctrl, ctl_mean)
        cases[key] = dict(offset=START, first=onset, control=ctrl, rollingControl=ctl_mean, arms=arms,
                          comparison=rolling['passed'], evidence=detail, rolling=rolling, gates=result)
        print(key, 'Twice', arms['Twice']['trigger'], detail, 'controls', ctrl, ctl_mean,
              'criteria', result, 'Rolling', rolling, flush=True)
    report = dict(cases=cases)
    save(root/'summary.json', report)
    (root/'comparison.html').write_text(viewer(dict(result=report, choices=choices, labels=labels)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
