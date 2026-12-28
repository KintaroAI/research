"""F140. Fresh matched continuations, excluding both lanes of F139."""
from pathlib import Path
import sys

import return_text as rt

F139 = '32693e584b5f750fc559832b770b030b8bfaefbde251c5bd962bf5738a152056'
SEEDS = 1402701, 1402702, 1402800
SHARDS = {
    17: rt.SHARDS[17],
    18: 'd394383809d3797922580c65446e69b2eb53483f881a88feb00932321e19259c',
}


def prepare(tree, prior, pairs, old, out):
    rt.prepare(tree, prior, pairs, out, seeds=SEEDS, shards=SHARDS,
               previous={'F139': (old, F139)})


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
