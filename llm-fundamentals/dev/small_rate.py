"""F00032. Only the peak learning rate changes from F00031."""
import argparse
from pathlib import Path
from small_specialist import run
from specialist_page import render

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['run','verify','page'])
    for key in ('source','small','ref','long','base','out'):
        p.add_argument('--'+key,type=Path,required=True)
    args = p.parse_args()
    if args.action == 'page':
        render(args.out, args.base)
    else:
        run(args, lr=.003, base=args.base)
