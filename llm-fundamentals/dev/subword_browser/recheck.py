"""Re-run the 67 study Makefiles' CPU tests and audits on existing evidence."""
import argparse
from ast import literal_eval
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

TOPIC = Path(__file__).resolve().parents[2]
REJECTION = 'ValueError: F309 blocked by exact training matches '


def expected_rejection(output,record):
    """Only accept the documented panel rejection, including the exact hit locations."""
    lines = [line[len(REJECTION):] for line in output.splitlines() if line.startswith(REJECTION)]
    if (len(lines)!=1 or record['decision']!='negative' or
            len(record['training']['F257']['hits'])!=25):
        return False
    try:
        return literal_eval(lines[0])==record['training']
    except (ValueError,SyntaxError):
        return False


def recheck(n,root,cache,logs):
    folder, = TOPIC.glob(f'{n:05d}-subword-*')
    data = root/'llm-fundamentals'
    args = ['make','--no-print-directory',f'PYTHON={sys.executable}',f'CACHE={cache}',f'DATA={data}']
    if n==267:
        args.append(f'OUT={data}/exp_00267/replay')
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1')
    for target in ('test','audit'):
        path = logs/f'F{n}-{target}.log'
        with path.open('xb') as log:
            proc = subprocess.run([*args,target],stdout=log,stderr=subprocess.STDOUT,
                                  cwd=folder,env=env)
        if n==309 and target=='audit':
            record = json.loads((data/'exp_00309/001_categories/verified.json').read_bytes())
            if proc.returncode!=0 and expected_rejection(path.read_text(),record):
                return 'reproduced the rejection of 25 overlapping excerpts'
            return 'FAILED to reproduce the F309 rejection'
        if proc.returncode!=0:
            return f'FAILED {target} · see {path}'
    return 'passed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path.home()/'data/research',
                        help='Parent of the original llm-fundamentals data directory')
    parser.add_argument('--cache',type=Path,required=True,help='F146 cache directory')
    parser.add_argument('--logs',type=Path,required=True,help='New directory for per-study logs')
    parser.add_argument('--jobs',type=int,default=1,help='Number of concurrent studies')
    args = parser.parse_args()
    root,cache,logs = [p.expanduser().resolve() for p in (args.data,args.cache,args.logs)]
    if args.jobs<1:
        parser.error('Use at least one worker')
    if not cache.is_dir() or not (root/'llm-fundamentals').is_dir():
        parser.error('Supply the original data and F146 cache directories')
    if not (TOPIC/'dev/data/tinystories/TinyStories_all_data/data30.json').is_file():
        parser.error('Restore the original TinyStories JSON shards under dev/data/tinystories')
    logs.mkdir(parents=True,exist_ok=False)
    failed = []
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = [(n,pool.submit(recheck,n,root,cache,logs)) for n in range(257,324)]
        for n,task in tasks:
            status = task.result()
            print(f'F{n} · {status}',flush=True)
            if status.startswith('FAILED'):
                failed.append(n)
    if failed:
        raise SystemExit(f'Failed studies {failed}. See {logs}')
    print(f'Reproduced all 67 CPU checks, including the expected rejection. Logs in {logs}')


if __name__=='__main__':
    main()
