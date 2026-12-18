"""Paired macro metrics for completed groups. Only final, checksum-verified predictions count."""
import argparse
import csv
from itertools import product
import json
import statistics
import os
import run

def exact(ds):
    # Simultaneous test of a single paired contrast using all sign assignments.
    return sum(abs(sum(a*b for a,b in zip(ds,sgn)))>=abs(sum(ds))-1e-12
               for sgn in product((-1,1),repeat=len(ds))) / 2**len(ds)

def stats(name,metric,pairs):
    xs,ys=zip(*pairs)
    d=[x-y for x,y in pairs]
    return dict(comparison=name,metric=metric,n=len(pairs),left=statistics.mean(xs),right=statistics.mean(ys),
                delta=statistics.mean(d),sample_sd=statistics.stdev(d),wins=sum(x>0 for x in d),p_exact=exact(d))

def holm(rows):
    bound=0.
    for i,r in enumerate(sorted(rows,key=lambda x:x['p_exact'])):
        bound=max(bound,min(1.,(len(rows)-i)*r['p_exact']))
        r['p_holm']=bound

def aggregate(group):
    cells={}
    roster=list(run.tasks([group],range(5),range(42,46)))
    missing=[t.name for t in roster if not run.valid(t)]
    if missing:raise ValueError('Missing final results: '+', '.join(missing))
    for t in roster:
        run.valid(t,True)
        r=json.loads((run.OUT/t.name/'result.json').read_text())
        cells[t.number,t.variant]=r
    if group=='e3':
        cuts=[('full','sequence'),('full','coles')]
        ids=range(42,46)
        for n in ids:
            for k in ('train_sha256','inner_sha256','evaluable_labels'):
                if len({json.dumps(cells[n,v][k]) for v in ('full','sequence','coles')})!=1:
                    raise ValueError(f'Unmatched {k} at seed {n}')
    elif group=='e1':
        cuts=[('a','b'),('b','c'),('a','c')]
        ids=range(5)
    else:
        cuts=[('','fixed')]
        ids=range(5)
        for n in ids:
            base=run.DATA/f'mbd/project_v15_label_efficiency_fast/outputs_label_efficiency/mbd_mini_label_efficiency_full_p050/fold_{n}/result.json'
            ref=json.loads(base.read_text())
            if ref['fold']!=n or cells[n,'']['training_audit']['pt_reused'] is not False:
                raise ValueError('Invalid reference or reused pretraining')
            cells[n,'fixed']={'metrics':{k.replace('val_','test_',1):v for k,v in ref['best_metrics'].items()}}
    rows=[];details=[]
    for l,r in cuts:
        name=f'{group}_{l or "rebuilt"}_minus_{r}'
        for m in ['pr','roc']:
            key='test_'+m+'_auc_macro'
            pairs=[]
            for n in ids:
                x,y=[cells[n,v]['metrics'][key] for v in (l,r)]
                if not 0<=x<=1 or not 0<=y<=1:raise ValueError(name)
                pairs.append((x,y))
                details.append(dict(comparison=name,metric=m,replicate=n,left=x,right=y,delta=x-y))
            rows.append(stats(name,m,pairs))
    holm(rows)
    return rows,details

def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--groups',choices=run.GROUPS,nargs='+',default=run.GROUPS)
    for g in p.parse_args().groups:
        rows,details=aggregate(g)
        for kind,records in [('summary',rows),('paired',details)]:
            path=run.OUT/(g+'_'+kind+'.csv')
            tmp=path.with_suffix('.tmp')
            with tmp.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=records[0].keys())
                w.writeheader();w.writerows(records)
            tmp.replace(path)
        for row in rows:print(row['comparison'],row['metric'],f"delta={row['delta']:+.6f}",f"p_holm={row['p_holm']:.4f}")
if __name__=='__main__':main()
