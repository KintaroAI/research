"""Task 478. Follow the same three mazes in two continuous lives, by local move."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate, totals
from eight_verify import load
from folio_eval import archive
import mazecursor as maze
from paired_eval import boards
from priming_audit import require
from wallpair_media import contact


GRID, PANEL, RED = '#304052', '#19232f', '#ff9c98'
NAMES = ('Frozen', 'Learn')
COLORS = (BLUE, AMBER)


def streak(data):
    """Find the maximal constant closing sequence and rule out tie breaking as its cause."""
    a = data['actions']
    totals_by_lamp = totals(data['policy'])
    margins = np.diff(np.sort(totals_by_lamp, axis=1)[:, -2:].astype(np.int64), axis=1).ravel()
    require(np.array_equal(a, totals_by_lamp.argmax(1)), 'Wrong policy readout')
    last = int(np.flatnonzero(data['hit'])[-1]+1) if data['hit'].any() else 0
    k = len(a)-1
    while k > 0 and a[k-1] == a[-1]:
        k -= 1
    return dict(final_action=WORDS[a[-1]], first_in_run=k+1, length=len(a)-k,
                ties=int((margins == 0).sum()), min_margin=int(margins[k:].min()), last_hit=last)


def chapters(frozen, learn, first):
    """Opening, the round where the final run started, then a late repeated collision."""
    game = learn['game']
    middle = int(game[first-1])
    for i in np.unique(game[10000:]):
        k = np.flatnonzero(game == i)
        j = frozen['game'] == i
        c, g, mask = map(int, learn['before'][k[0]])
        if (k[0] >= 10000 and learn['timeout'][k[-1]] and frozen['hit'][j].any()
                and contact(c, learn['actions'][k[0]], mask, g) == 'Wall'):
            return [0, middle, int(i)]
    raise ValueError('No late wall case')


def figure(report):
    p = sheet((960, 578))
    p.text(28, 28, 'VM 00463     /     ONLINE MAZE PLAY', 15, MINT, True)
    p.text(932, 28, '12,000 decisions per arm', 15, NOTE, False, 'rm')
    p.text(28, 67, 'The learner keeps choosing Up', 28, TEXT, True)
    p.text(28, 105, 'Successful clicks per 1,000 decisions', 17, TEXT, True)
    for j, x in enumerate((661, 792)):
        p.box(x, 99, 12, 12, COLORS[j], 2)
        p.text(x+20, 105, ('Frozen', 'Learning')[j], 15, COLORS[j], True)
    for level in (0, 20, 40, 60):
        y = 295-level*2
        p.box(58, y, 874, 1, GRID)
        p.text(47, y, str(level), 13, NOTE, False, 'rm')
    for i in range(12):
        x = 93+i*73
        for j, arm in enumerate(NAMES):
            clicks = report['played'][arm]['blocks'][i]['clicks']
            color = COLORS[j]
            p.box(x-24+j*25, 295-2*clicks, 21, max(2, 2*clicks), color, 1)
            p.text(x-13+j*25, 283-2*clicks, str(clicks), 12, color, True, 'mm')
        p.text(x, 318, str(i+1)+'k', 13, NOTE, True, 'mm')
    p.box(28, 344, 904, 1, GRID)
    p.text(28, 373, 'Frozen tests on the same 288 mazes', 18, TEXT, True)
    p.text(28, 404, 'Training decisions', 14, NOTE, True)
    p.text(28, 439, 'Solved / 288', 16, MINT, True)
    p.text(28, 474, 'Shortest / 288', 16, BLUE, True)
    p.text(28, 509, 'Exact legal moves / 562', 16, AMBER, True)
    for i, t in enumerate((0, 500, 3000, 6000, 12000)):
        now = report['held'][str(t)]
        x = 366+132*i
        p.text(x, 404, f'{t:,}', 14, NOTE, True, 'rm')
        for j, (key, color) in enumerate(zip(('solved', 'shortest', 'moved'), (MINT, BLUE, AMBER))):
            p.text(x, 439+j*35, str(now[key]), 19, color, True, 'rm')
    p.text(28, 550, 'Legal moves test the board after a supplied action. The predictor receives no updates during these tests.',
           15, NOTE)
    return p


def scene(plan, data, rows, chapter, game, t):
    p = sheet((1280, 720))
    p.text(32, 34, 'VM 00463     /     MATCHED MAZE PLAY', 17, MINT, True)
    p.text(1248, 34, f'Maze {game+1}     /     Move {t+1}', 18, NOTE, True, 'rm')
    p.text(32, 82, ('Both begin with the same trained predictor',
                    'Where the run of Up commands begins',
                    'The learner tries the same wall again')[chapter], 29, TEXT, True)
    p.text(1248, 82, 'Goal '+coordinate(plan['starts'][game, 1]), 21, MINT, True, 'rm')
    p.box(32, 117, 1216, 1, GRID)
    p.box(640, 148, 1, 447, GRID)
    for j, key in enumerate(NAMES):
        life, indices, color = data[key], rows[j], COLORS[j]
        left = 33+628*j
        k = min(t, len(indices)-1)
        ix = indices[k]
        a = int(life['actions'][ix])
        hit, timeout = life['hit'][ix], life['timeout'][ix]
        c, g, mask = map(int, life['before'][ix])
        status = contact(c, a, mask, g)
        frames = (life['policy'][ix], life['outcome'][ix],
                  maze.frame(life['actual'][ix], a, plan['lights'][game, k]))
        p.text(left, 157, ('Frozen', 'Learning')[j], 24, color, True)
        p.text(left+580, 157, f'Decision {ix+1:,}', 18, NOTE, False, 'rm')
        p.text(left, 205, WORDS[a]+'   ·   '+status, 20, TEXT, True)
        p.text(left+580, 205, coordinate(c)+'   →   '+coordinate(life['actual'][ix, 0]), 18, NOTE, True, 'rm')
        for b, label in enumerate(('Policy', 'Forecast', 'Simulator')):
            x = left+199*b
            p.text(x+93, 258, label, 17, NOTE, True, 'mm')
            p.tile(x-3, 280, 192, frames[b])
        exact = (boards(frames[1][None])[0] == life['actual'][ix]).all()
        if hit or timeout:
            message = f'Clicked on move {k+1}' if hit else 'Timed out after 32 moves'
        else:
            message = 'Exact board' if exact else 'Board mismatch'
        p.text(left, 504, message, 19, MINT if hit or (exact and not timeout) else RED, True)
        if hit or timeout:
            p.text(left+580, 504, 'Before reset', 16, NOTE, False, 'rm')
        for z, q in enumerate(indices[:k+1]):
            text = 'UDLRC'[life['actions'][q]]
            p.box(left+18*z, 540, 16, 26, color if z == k else PANEL, 2)
            p.text(left+8+18*z, 554, text, 13, PANEL if z == k else color, True, 'mm')
    p.box(32, 605, 1216, 1, GRID)
    p.text(32, 642, 'The brightest square selects Up, Down, Left, Right or Click. The forecast receives that move on the real board.',
           17, TEXT)
    p.text(32, 679, 'Each panel holds its last move at a click or timeout. The simulator image shows the result before the next maze opens.',
           16, NOTE)
    return p


def render(out):
    plan = load(out/'mazes.npz')
    data = {k: load(out/(k+'.npz')) for k in NAMES}
    report = json.loads((out/'summary.json').read_text())
    behavior = {k: streak(d) for k, d in data.items()}
    games = chapters(data['Frozen'], data['Learn'], behavior['Learn']['first_in_run'])
    behavior['examples'] = [k+1 for k in games]
    archive(out/'diagnostics.json', behavior, False)
    print(behavior)
    (out/'images').mkdir(exist_ok=True)
    (out/'videos').mkdir(exist_ok=True)
    graphic = figure(report)
    save_chart(graphic.image, out/'images/accuracy.png')

    def moments():
        for j, i in enumerate(games):
            rows = [np.flatnonzero(data[key]['game'] == i) for key in NAMES]
            n = max(map(len, rows))
            for t in range(n):
                duration = 2*FPS if t in (0, n-1) else 4 if j < 2 else 3
                yield scene(plan, data, rows, j, i, t), duration
        p = sheet((1280, 720))
        p.image.paste(graphic.image, (160, 71))
        yield p, 5*FPS

    video(out, moments())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    render(parser.parse_args().out)
