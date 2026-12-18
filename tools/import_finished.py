"""Copy final evaluation outputs only, with an atomic destination and prediction verification."""
import argparse
import fcntl
from pathlib import Path
import sys
import tempfile
import shutil
import os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path,help='Trusted directory containing completed task directories')
    p.add_argument('--groups',nargs='+',choices=run.GROUPS,default=run.GROUPS)
    args=p.parse_args()
    src=args.source.expanduser().resolve()
    dest=run.OUT
    if not src.is_dir() or dest==src or dest==run.DATA or run.DATA in dest.parents:raise SystemExit('Check source/SM_OUT')
    os.umask(0o077)
    locks=dest/'.locks'
    locks.mkdir(exist_ok=True,parents=True)
    for t in run.tasks(args.groups,range(5),range(42,46)):
        old=src/t.name
        if not (old/'result.json').is_file():continue
        with (locks/t.name).open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:print('busy',t.name);continue
            if (dest/t.name).exists():print('exists, skipped',t.name);continue
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                new=Path(tmp)/t.name
                new.mkdir()
                for name in ('result.json','test_predictions.npz','test_predictions.parquet','subgroups.json',
                             'protocol.json','e1_protocol.json','training_audit.json','mine.json','generate.json','scores.json'):
                    if (old/name).is_file():shutil.copyfile(old/name,new/name)
                if not run.valid(t,True,root=Path(tmp)):raise ValueError(t.name)
                new.rename(dest/t.name)
                print('imported',t.name)
if __name__=='__main__':main()
