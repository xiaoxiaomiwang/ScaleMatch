"""Copy only the selected files from a trusted SSH server. No Python packages required."""
import argparse
import json
import os
import subprocess
from pathlib import Path
import sys
from export_inputs import digest, ROOT

GROUPS = ('e3',)

def select(groups, skip_models=False):
    index = json.loads((ROOT/'manifest.json').read_text())
    if index['version']!=1: raise ValueError('Unknown manifest')
    for k,v in index['files'].items():
        if Path(k).is_absolute() or '..' in Path(k).parts or '\0' in k: raise ValueError(k)
        if skip_models and k.startswith('e950/models/'): continue
        if set(groups).intersection(v['groups']): yield k,v

def verify(base, entries, hash_files=True):
    errors=[]
    for name,meta in entries:
        p=base/name
        if not p.is_file() or p.stat().st_size!=meta['bytes']: errors.append(name)
        elif hash_files and 'sha256' in meta and digest(p)!=meta['sha256']: errors.append(name)
    if errors:
        raise SystemExit(f'{len(errors)} files missing, wrong size or digest. Re-run pull --checksum. First 8: {errors[:8]}')

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('action',choices=['size','verify','pull','push'])
    a.add_argument('--groups',nargs='+',default=GROUPS,choices=GROUPS)
    a.add_argument('--data',type=Path,default=Path(os.environ.get('SM_DATA',ROOT/'inputs')))
    a.add_argument('--peer',help='user@host:/absolute/data-directory or a local directory')
    a.add_argument('--skip-models',action='store_true',help='Use with SM_E950_MODELS on the target')
    a.add_argument('--checksum',action='store_true',help='Also compare contents of existing files on both rsync peers')
    a.add_argument('--dry-run',action='store_true')
    args=a.parse_args()
    os.umask(0o077)
    base=args.data.expanduser().resolve()
    entries=list(select(args.groups,args.skip_models))
    if not entries: a.error('Empty data selection')
    print(f"{len(entries)} files, {sum(v['bytes'] for _,v in entries)/2**30:.3f} GiB, {sum('sha256' in v for _,v in entries)} SHA-256 checks",flush=True)
    if args.action=='size':return
    if args.action in ('pull','push'):
        if not args.peer or args.peer.startswith('-') or any(c in args.peer for c in '\n\r\0'):
            a.error('Supply --peer HOST:/path or /path (trusted server only)')
        remote=args.peer.rstrip('/')+'/'
        local=str(base)+'/'
        if args.action=='pull':
            if not args.dry_run: base.mkdir(exist_ok=True,parents=True)
            if ':' not in remote and Path(remote).resolve()==base: a.error('Same directory')
            src,dst=remote,local
        else:
            verify(base,entries)
            src,dst=local,remote
        opts=['rsync','-rtL','-s','--chmod=D700,F600','--partial-dir=.rsync-partial',
              '--info=progress2','--no-inc-recursive','--from0','--files-from=-']
        if args.checksum:opts+=['--checksum']
        if args.dry_run:opts+=['--dry-run']
        subprocess.run(opts+['--',src,dst],input=b''.join(os.fsencode(k)+b'\0' for k,_ in entries),check=True)
        if args.dry_run or args.action=='push':return
    verify(base,entries)
    print('OK: all selected sizes and available SHA-256 values match.')
if __name__=='__main__':main()
