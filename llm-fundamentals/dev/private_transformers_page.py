"""F00062 portable report. The attention examples are frozen CPU audit observations."""
import json
from pathlib import Path


def render(out):
    info = json.loads((out/'summary.json').read_text())
    audit = json.loads((out/'audit.json').read_text())
    assert not info['decision']['stopped'] and audit['targets'] == 524232
    models = [
        (str(n), 'Transformer', n, entry)
        for n,entry in info['arms'].items()
    ]+[
        ('mlp'+str(n),'MLP',n,entry)
        for n,entry in info['mlp'].items()
    ]+[('counts','Counts',None,info['counts'])]
    series = []
    for key,title,n,model in models:
        checks = model['checks']
        damage = checks['G4']['S'] - checks['S4']['S']
        if key != 'counts':
            assert damage == model['damage']
        series.append(dict(key=key,title=title,n=int(n) if n else None,checks=checks,damage=damage,
                           passes=model['passes'],age=model.get('age'),usage=model.get('usage')))
    page = dict(series=series,decision=info['decision'],audit=audit)
    payload = json.dumps(page,separators=(',',':'),allow_nan=False)
    assert '</' not in payload
    template = Path(__file__).with_suffix('.html.in').read_text()
    assert template.count('/*DATA*/') == 1
    (out/'comparison.html').write_text(template.replace('/*DATA*/',payload))
