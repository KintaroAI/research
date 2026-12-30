"""Repeat each experiment's local tests and CPU audit without training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from site_core import require

TOPIC=Path(__file__).resolve().parents[2]


def run(n,data,cache,logs):
    folder,=TOPIC.glob(f'{n:05d}-subword-*')
    archive=data/'llm-fundamentals'/f'exp_{n:05d}'
    setup,=archive.glob('001_*/setup.json')
    info=setup.parent
    if n==372:
        require((info/'blocked.npz').is_file() and not (info/'scores.json').exists(),
                'F372 must remain a blocked setup')
    else:
        require((info/'scores.json').read_bytes()==(info/'verified.json').read_bytes(),
                f'F{n} unverified scores')
    args=['make','--no-print-directory','PYTHON='+sys.executable,'OUT='+str(info),
          'CACHE='+str(cache),'DATA='+str(data/'llm-fundamentals')]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH='',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2')
    for step in ('test','audit'):
        path=logs/f'F{n}-{step}.log'
        with path.open('xb') as h:
            p=subprocess.run(args+[step],cwd=folder,stdout=h,stderr=subprocess.STDOUT,env=env)
        require(p.returncode==0,f'F{n} {step} failed, see {path}')
    if n==372:
        require('CPU confirmed setup failure' in path.read_text(),'Expected F372 failure was not reproduced')
    record=dict(id=n,test='passed',audit='blocked as expected' if n==372 else 'passed')
    with (logs/f'F{n}.json').open('x') as h:json.dump(record,h,sort_keys=True)
    print(n,record['audit'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('logs',type=Path)
    p.add_argument('numbers',type=int,nargs='+')
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    require(len(a.numbers)==len(set(a.numbers)) and min(a.numbers)>=324,'Invalid study list')
    a.logs.mkdir(exist_ok=True,parents=True)
    failed=0
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        jobs=[pool.submit(run,n,a.data.resolve(),a.cache.resolve(),a.logs) for n in a.numbers]
        for job in jobs:
            try:job.result()
            except Exception as error:
                print('ERROR',repr(error),flush=True)
                failed+=1
    if failed:sys.exit(1)


if __name__=='__main__':
    if not __debug__:sys.exit('Assertions must be enabled')
    main()
