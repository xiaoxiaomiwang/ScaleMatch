"""Produce a local, private, read-only-by-convention symlink tree plus portable file inventory."""
import os, sys, argparse, json, hashlib
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]

def digest(p):
    with p.open('rb') as f:
        h = hashlib.sha256()
        for b in iter(lambda:f.read(1 << 20),b''):
            h.update(b)
        return h.hexdigest()

def files(group):
    module = __import__(group + '_inputs')
    for p, name in module.items():
        p = Path(p)
        if p.is_dir():
            for src in sorted(p.rglob('*')):
                if src.is_file():
                    yield src, str(Path(name) / src.relative_to(p))
        else:
            yield p, str(name)

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('destination',type=Path)
    a.add_argument('--groups',nargs='+',choices=['e3'],default=['e3'])
    a.add_argument('--manifest',type=Path,default=ROOT/'manifest.json')
    a.add_argument('--full-hash',action='store_true')
    args=a.parse_args()
    os.umask(0o077)
    dest=args.destination.expanduser().resolve()
    if dest == ROOT or ROOT in dest.parents: raise SystemExit('Export outside the code checkout.')
    dest.mkdir(exist_ok=True,parents=True)
    if dest.stat().st_mode & 0o077: raise SystemExit('Use a private directory (chmod 700).')
    index, sources = {}, {}
    for group in args.groups:
        for src,name in files(group):
            rel=Path(name)
            if rel.is_absolute() or '..' in rel.parts or any(ord(c)<32 for c in name):
                raise ValueError(f'Invalid name: {name}')
            src=src.resolve(strict=True)
            if not src.is_file(): raise FileNotFoundError(src)
            if name in sources and sources[name]!=src: raise ValueError(f'conflicting sources for {name}')
            if name in sources:
                if group not in index[name]['groups']:index[name]['groups'].append(group)
                continue
            if src.name != "LICENSE" and src.suffix.lower() not in {'.parquet','.npz','.npy','.json','.pkl','.txt','.yaml','.yml','.safetensors','.model','.jinja','.csv','.tiktoken','.md'}:
                raise ValueError(f'Unexpected input file: {src.name}')
            out=dest/rel
            out.parent.mkdir(parents=True,exist_ok=True)
            if dest not in out.parent.resolve().parents and out.parent.resolve()!=dest:raise ValueError(name)
            if out.is_symlink():
                if out.resolve()!=src:raise FileExistsError(out)
            else:
                out.symlink_to(src)
            sources[name]=src
            size=src.stat().st_size
            index[name]={'bytes':size,'groups':[group]}
            if args.full_hash or size < 2*1024**2 or src.suffix in ('.pkl','.json'):
                index[name]['sha256']=digest(src)
    if not index: raise ValueError('No inputs')
    for g in args.groups+['all']:
        chosen=[x for x in index.values() if g=='all' or g in x['groups']]
        print(g,len(chosen),round(sum(x['bytes'] for x in chosen)/2**30,3),'GiB')
    print('source content checksums', sum('sha256' in x for x in index.values()))
    tmp=args.manifest.with_suffix('.json.part')
    tmp.write_text(json.dumps({'version':1,'files':index},sort_keys=True,indent=1)+'\n')
    tmp.replace(args.manifest)
if __name__=='__main__': main()
