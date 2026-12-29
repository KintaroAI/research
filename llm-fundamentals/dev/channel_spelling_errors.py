"""Descriptive F170 inspection. No fitting, rescoring or exclusions."""
import json
from pathlib import Path
import sys


def details(report):
    # Count the direction of each choice, plus changes in odds that stop short.
    pairs = report['info']['pairs']
    assert len(pairs) == 16 and len(report['pair_ids']) == 225
    rows = []
    for label, fit in report['fits'].items():
        raw = fit['invented']['raw']
        total = 0
        for i, (first, second) in enumerate(pairs):
            margins = [(a[0]-a[1], b[0]-b[1]) for index,(a,b)
                       in zip(report['pair_ids'],raw,strict=True) if index == i]
            both = sum(x > 0 and y < 0 for x,y in margins)
            total += both
            prefer_second = sum(x < 0 and y < 0 for x,y in margins)
            follows = sum(x > y for x,y in margins)
            rows.append((label,first,second,len(margins),both,prefer_second,follows))
        assert total == fit['invented']['stats'][0]['both']
    return rows


if __name__ == '__main__':
    result = json.loads((Path(sys.argv[1])/'verified.json').read_text())
    print('reader,first,second,stories,both_correct,always_second,odds_follow_first_mention')
    for row in details(result):
        print(*row,sep=',')
