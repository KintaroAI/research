"""Plot online costs and individual learning decisions. No input text embedded."""
import json
from pathlib import Path
import numpy as np


def render(out,title='A single new excerpt',code='F00040'):
    d=json.loads((out/'summary.json').read_text())
    d.update(title=title,code=code)
    for key,arms in d['arms'].items():
        for kind,record in arms.items():
            with np.load(out/f'{key}-{kind}.npz') as saved:
                record['log']={k:saved[k].round(6).tolist() for k in saved.files}
    page=Path(__file__).with_suffix('.html.in').read_text()
    page=page.replace('__TITLE__',title).replace('__CODE__',code).replace('__DATA__',json.dumps(d,separators=(',',':')))
    (out/'comparison.html').write_text(page)
