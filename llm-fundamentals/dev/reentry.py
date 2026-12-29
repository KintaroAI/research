"""F142. Only change how predictions are combined at a subsequent invitation."""

import argparse
from pathlib import Path

from reader_trials import SEEDS, compare, run
from research_lab.pairs import mix


def reentry(loss, routes):
    return mix(loss, routes, restart=.9)


def decide(groups, recovery):
    def within(row):
        return row['Reentry'] <= row['Always'] + .03

    first, mixed = (groups['all'][k] for k in ('First', 'Mixed'))
    return dict(
        quality=all(within(groups[s][k]) for s in SEEDS
                    for k in ('First', 'Later', 'Story', 'Plain')),
        work=all(groups[s][k]['saved'] >= .35 for s in SEEDS for k in ('Plain', 'Mixed')),
        first=first['Reentry'] < first['Error'],
        mixed=mixed['Reentry'] <= mixed['Error'] + .003,
        transitions=all(r['Reentry'] < r['Second'] for r in recovery.values()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument('--compare', action='store_true')
    modes.add_argument('--page', action='store_true')
    cli.add_argument('directory', type=Path)
    cli.add_argument('second', type=Path, nargs='?')
    args = cli.parse_args()
    if args.page:
        from reader_page import page
        page(args.directory)
    elif args.second is None:
        cli.error('two directories required')
    elif args.compare:
        compare(args.directory, args.second)
    else:
        run(args.directory, args.second, reentry, decide)
