"""F00077 offline replay of the two first transitions and all pre-answer weights."""
import json
from pathlib import Path


def render(out):
    summary = json.loads((out/'summary.json').read_text())
    checks = json.loads((out/'audit.json').read_text())
    assert summary['decisions']['256']==dict(passed=True,explanation=True)
    assert summary['memory']['age']==summary['memory']['limit']
    for name,data in summary['cases'].items():
        for rate,case in data['rates'].items():
            audit = checks[name][rate]
            assert max(audit['maximum_error'].values())<.0001
            case['joins'] = audit['exploratory']
            # The interactive chart shows targets 1–16. Keep the later mean in groups.
            case['ages'] = case['ages'][:16]
            for i,snip in enumerate(case['snippets']):
                assert snip['start']==(i+1)*int(name.split('-')[0])
                for j,entry in enumerate(snip['items']):
                    assert entry['position']==snip['start']-8+j
                    assert abs(sum(sum(p) for p in entry['state'])-1.)<1e-12
                    if j:
                        before = snip['items'][j-1]
                        assert before['context'][1:]+before['answer']==entry['context']
    text = json.dumps(summary,separators=(',',':'),allow_nan=False)
    assert '</' not in text
    template = Path(__file__).with_suffix('.html.in').read_text()
    assert template.count('/*DATA*/')==1
    (out/'comparison.html').write_text(template.replace('/*DATA*/',text))
