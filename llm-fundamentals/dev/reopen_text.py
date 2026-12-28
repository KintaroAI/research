"""F141. New continuations with all previous training and paired streams excluded."""
from pathlib import Path
import sys

from chance_text import F139, SHARDS
from return_text import prepare as build

F140 = '7127b8217ceef6fbbcaa400573e1948fb946449f3e666834240756b5fcde9277'
FRESH = {18: SHARDS[18], 19: '9833219ba6b20ed0b348b1035c28223e2ca4c4e877bdef3dc23b27da5d437d53'}


def prepare(tree, prior, pairs, old, last, out):
    build(tree, prior, pairs, out, seeds=(1412701, 1412702, 1412800), shards=FRESH,
          previous={'F139': (old, F139), 'F140': (last, F140)})


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
