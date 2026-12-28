"""Report-only summaries from verified scores. Run with the path to summary.json."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys


def summarize(report):
    stats = defaultdict(list)
    assert set(report['cases']) == {f'{t:02}' for t in range(12)}
    print('| Trial | Delay | Age | Backup S | Backup return | Switches | Single Δ | Permanent Δ | Twice Δ | Story price |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for name, row in sorted(report['cases'].items()):
        arms = row['arms']
        twice = arms['Twice']
        p = twice['probes']
        final = p['16384']
        online = twice['online']
        w = online['play']['writes']
        r = online['return']['writes']
        specialist = 'second' if w > 1024 else 'first'
        other = 'first' if specialist == 'second' else 'second'
        assert final['play'][specialist] < final['play'][other]
        assert final['story'][specialist] > final['story'][other]
        delay = twice['trigger'] - row['offset']
        age = twice['trigger'] - row['snapshot']
        switches = twice['cost']['switches']
        price = final['story']['pair'] - arms['Single']['probes']['16384']['story']['pair']
        changes = []
        for arm in ('Single','Permanent','Twice'):
            test = arms[arm]['probes']
            delta = test['16384']['play']['pair'] - test['12260']['play']['pair']
            changes.append(delta)
            stats[arm].append(delta)
            for group in ('story','play','mix','return'):
                stats[f'{group} versus {arm}'].append(
                    online[group]['pair'] - arms[arm]['online'][group]['pair'])
        print(f'| {name} | {delay} | {age} | {w:,} | {r:,} | {switches:,} | ' +
              ' | '.join(f'{v:+.5f}' for v in [*changes,price]) + ' |')
        stats['story price'].append(price)
        stats['Shakespeare gain'].append(p['4068']['play']['pair']-p['12260']['play']['pair'])
        stats['using only story reader on play'].append(final['play'][other]-final['play']['pair'])
        stats['using only story reader on stories'].append(final['story'][other]-final['story']['pair'])
        stats['specialist S'].append(max(w,2048-w))
        stats['specialist return'].append(r if specialist == 'second' else 4124-r)
        stats['backup took S'].append(int(specialist == 'second'))
        for k in ('targets','snapshots','checks','workspace_bytes'):
            stats[k].append(twice['cost'][k])
        for k in ('Single','Permanent'):
            stats[f'final Shakespeare versus {k}'].append(
                final['play']['pair'] - arms[k]['probes']['16384']['play']['pair'])
            stats[f'forecast savings versus {k}'].append(
                100*(1 - twice['cost']['targets']/arms[k]['cost']['targets']))
    print('\nMetric, minimum, average and maximum')
    for key, x in stats.items():
        print(key, *(round(f(x),6) for f in (min,mean,max)))


if __name__ == '__main__':
    summarize(json.loads(Path(sys.argv[1]).read_text()))
