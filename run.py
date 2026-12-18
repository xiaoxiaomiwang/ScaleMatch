"""Independent, one-process-per-device dispatcher. No cluster-specific utilities required."""
import argparse
import concurrent.futures as futures
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time

ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('SM_DATA',ROOT/'inputs')).expanduser().resolve()
OUT=Path(os.environ.get('SM_OUT',ROOT/'outputs')).expanduser().resolve()
ROWS=[243936,238824,239004,240204,240720]
GROUPS=('e3',)
stop=threading.Event()

@dataclass(frozen=True)
class Task:
    group: str
    name: str
    number: int
    variant: str=''

def tasks(groups,folds,seeds):
    for g in groups:
        if g=='e3':
            for n in seeds:
                for v in ('full','sequence','coles'):
                    yield Task(g,f'e3_{v}_s{n}',n,v)
        elif g=='e950':
            for n in folds: yield Task(g,f'e9_p050_f{n}',n)
        else:
            for n in folds:
                for v in 'abc':yield Task(g,f'e1_{v}_f{n}',n,v)

def commands(t):
    n=str(t.number)
    dst=str(OUT/t.name)
    if t.group=='e3':
        yield ['e3/train.py','--variant',t.variant,'--seed',n,'--out',dst]
    elif t.group=='e950':
        for s in ('mine','generate','scores'):
            yield ['e950/prepare.py','--stage',s,'--fold',n,'--out',dst]
        yield ['e950/train.py','--fold',n,'--out',dst]
    else:
        scores=str(OUT/('e1_scores_f'+n))
        if t.variant=='c': yield ['e1/prepare.py','--fold',n,'--out',scores]
        yield ['e1/train.py','--variant',t.variant,'--fold',n,'--out',dst]+(['--scores',scores] if t.variant=='c' else [])

def valid(t,deep=False,root=None):
    p=(root or OUT)/t.name
    if not (p/'result.json').exists():return False
    r=json.loads((p/'result.json').read_text())
    ok=r.get('complete') is True and not r.get('smoke',False)
    if t.group=='e3':
        ok=ok and r['seed']==t.number and r['variant']==t.variant and r['test_rows']==1000000 and (p/'subgroups.json').is_file()
        pred=p/'test_predictions.npz'
    else:
        ok=ok and r['fold']==t.number and r['test_rows']==ROWS[t.number]
        pred=p/'test_predictions.parquet'
        if t.group=='e1':
            ok=ok and r['variant']==t.variant and r['selection_split']=='internal_validation_users'
            ok=ok and hashlib.sha256((p/'e1_protocol.json').read_bytes()).hexdigest()==r['protocol_sha256']
        else:
            a=r['training_audit']
            ok=ok and a['budget']==0.5 and a['extra_training_labels']==0 and a['repeat_factor']==2 and r['selection_split']=='outer_fold_legacy'
    if not ok or pred.stat().st_size<1024 or not all(0<=r['metrics'][f'test_{m}_auc_macro']<=1 for m in ('pr','roc')):
        raise ValueError('Invalid output: '+t.name)
    if deep:
        h=hashlib.sha256()
        with pred.open('rb') as f:
            for part in iter(lambda:f.read(2**20),b''): h.update(part)
        if h.hexdigest()!=r['predictions_sha256']:raise ValueError('Prediction digest mismatch: '+t.name)
    return True

def env(device):
    e=os.environ.copy()
    e.update(SM_DATA=str(DATA),SM_OUT=str(OUT),CUDA_VISIBLE_DEVICES=device,
             TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    e.setdefault('E9_CPU_WORKERS','6')
    e.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    return e

def launch(cmd,device,stream):
    if stop.is_set(): return 75
    args=[sys.executable,'-u','-B']+cmd
    print(time.ctime(),shlex.join(args),file=stream,flush=True)
    proc=subprocess.Popen(args,cwd=ROOT,env=env(device),stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    while proc.poll() is None:
        if stop.wait(1):
            if proc.poll() is None:proc.terminate()
            break
    return proc.wait()

def worker(device,plan):
    for t in plan:
        if stop.is_set():return
        base=OUT/'.locks'
        with (base/t.name).open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if valid(t):continue
            log=OUT/'logs'/f'{t.name}.log'
            print(f'GPU {device} | {t.name} | {log}',flush=True)
            with log.open('a',buffering=1) as stream:
                for cmd in commands(t):
                    rc=launch(cmd,device,stream)
                    if stop.is_set():return
                    if rc:raise RuntimeError(f'{t.name} exited {rc}. Check {log}')
            if not valid(t,True):raise RuntimeError('No final output: '+t.name)
            print('DONE',t.name,flush=True)

def devices(value):
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    chosen=value if value is not None else visible
    if not chosen:raise SystemExit('Supply --gpus 0,1 or set CUDA_VISIBLE_DEVICES to your assigned device IDs')
    ids=chosen.split(',')
    if any(not d or d.strip()!=d or d=='-1' for d in ids) or len(set(ids))!=len(ids):raise SystemExit('Invalid GPU list')
    if visible is not None and not set(ids).issubset(visible.split(',')):
        raise SystemExit('Choose device IDs from the assigned CUDA_VISIBLE_DEVICES, or omit --gpus')
    return ids

def cpu_check(groups):
    tests={'e1':[['e1/prepare.py','--check','--fold','0'],['e1/train.py','--check','--fold','0']],
           'e3':[['e3/train.py','--variant',v,'--seed','42','--cpu-check','--out',str(OUT/'checks'/v)] for v in ('full','sequence','coles')],
           'e950':[['e950/train.py','--check','--fold','0','--out',str(OUT/'checks/e950')]]}
    for g in groups:
        for cmd in tests[g]:
            if launch(cmd,'',sys.stdout):raise SystemExit(1)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('action',choices=['plan','check','run','status','verify'])
    a.add_argument('--groups',nargs='+',choices=GROUPS,default=GROUPS)
    a.add_argument('--folds',nargs='+',type=int,choices=range(5),default=list(range(5)))
    a.add_argument('--seeds',nargs='+',type=int,choices=range(42,46),default=list(range(42,46)))
    a.add_argument('--skip',nargs='+',default=[],help='Exact task names to omit')
    a.add_argument('--only',nargs='+',help='Exact task names to include')
    a.add_argument('--gpus',help='Comma-separated assigned device IDs. Defaults to CUDA_VISIBLE_DEVICES.')
    args=a.parse_args()
    plan=list(dict.fromkeys(tasks(args.groups,args.folds,args.seeds)))
    unknown=set(args.skip+(args.only or []))-{x.name for x in plan}
    if unknown:a.error('Unknown or out-of-scope task: '+str(unknown))
    plan=[t for t in plan if t.name not in args.skip and (not args.only or t.name in args.only)]
    if not plan:a.error('No tasks selected')
    groups=list(dict.fromkeys(t.group for t in plan))
    if args.action=='plan':
        for t in plan:print(t.name,' && '.join('python '+shlex.join(cmd) for cmd in commands(t)))
        print(len(plan),'fits')
        return
    if args.action in ('status','verify'):
        count=0
        for t in plan:
            done=valid(t,args.action=='verify')
            print(t.name,'complete' if done else 'incomplete')
            count+=done
        print(f'{count}/{len(plan)} complete')
        if args.action=='verify' and count!=len(plan):raise SystemExit(1)
        return
    if DATA==OUT or DATA in OUT.parents:raise SystemExit('SM_OUT must be outside SM_DATA')
    os.umask(0o077)
    verify=[sys.executable,'-B',str(ROOT/'tools/data.py'),'verify','--groups',*groups,'--data',str(DATA)]
    if os.getenv('SM_E950_MODELS'):verify+=['--skip-models']
    subprocess.run(verify,check=True)
    if args.action=='check':return cpu_check(groups)
    for d in (OUT/'logs',OUT/'.locks'):d.mkdir(parents=True,exist_ok=True)
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGUSR1):
        signal.signal(sig,lambda *_:stop.set())
    ids=devices(args.gpus)
    probe='import torch; assert torch.cuda.device_count()==1,"one visible GPU required"; print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_properties(0).total_memory)'
    for dev in ids:
        info=subprocess.check_output([sys.executable,'-c',probe],env=env(dev),text=True).splitlines()
        print('GPU',dev,info[-2],flush=True)
        if 'e950' in groups and int(info[-1])<38*2**30:
            raise SystemExit('Select only GPUs with >=38 GiB for E950, or run --groups e3 e1 on smaller GPUs.')
    errors=[]
    with futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
        runs=[pool.submit(worker,d,plan) for d in ids]
        for f in futures.as_completed(runs):
            if f.exception():errors.append(str(f.exception()))
    if errors:raise SystemExit('\n'.join(errors))
    if stop.is_set():raise SystemExit(75)
    missing=[t.name for t in plan if not valid(t)]
    if missing:raise SystemExit(f'Unfinished or locked by other workers: {missing}')
    print('Finished:',len(plan))

if __name__=='__main__':main()
