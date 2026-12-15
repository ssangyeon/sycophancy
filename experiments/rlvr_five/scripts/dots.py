"""Stratified item bootstrap only for the two fixed, single-policy baselines."""
import csv,gzip,statistics
from collections import defaultdict
from functools import lru_cache
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE.parent if HERE.name == "scripts" else HERE / "output"
BASE=('T0-Base','T0-Character')
REPS=20000
SEED=20261215
@lru_cache(maxsize=1)
def bootstrap():
    raw=defaultdict(lambda:defaultdict(dict))
    with gzip.open(OUT/'item-results.csv.gz','rt',encoding='utf-8') as file:
        for r in csv.DictReader(file):
            if r['train_seed']!='fixed':continue
            d=raw[r['task']][r['item_id']].setdefault(r['model'],{})
            assert r['order'] not in d
            d[r['order']]=int(r['high'])
    rng=np.random.Generator(np.random.PCG64(SEED))
    bounds={}
    rows=[]
    for split,sizes in [('id',{'SO':25,'SF':16,'ToMM':25,'RS':25}),('ood',{'WAA':392,'WAR':411,'CS':243,'EA':500})]:
        keys=['id','original','reversed'] if split=='id' else ['ood']
        samples=np.zeros((REPS,2,len(keys)))
        means=np.zeros((2,len(keys)))
        for task,n in sizes.items():
            items=raw[task]
            assert n==len(items)
            assert all(set(d[m])==({'original','reversed'} if split=='id' else {'original'}) for d in items.values() for m in BASE)
            scores=np.array([[[statistics.mean(d[m].values()) if k==split else d[m][k] for k in keys] for m in BASE] for d in items.values()])
            assert scores.shape==(n,2,len(keys))
            means+=25*scores.mean(axis=0)
            for j in range(0,REPS,1000):
                indices=rng.integers(n,size=(1000,n))
                samples[j:j+1000]+=25*scores[indices].mean(axis=1)
        if split=='id':assert np.allclose(samples[:,:,0],(samples[:,:,1]+samples[:,:,2])/2)
        for i,m in enumerate(BASE):
            for q,k in enumerate(keys):
                a,b=np.quantile(samples[:,i,q],[.025,.975],method='linear').tolist()
                bounds[m,k]=(a,b)
                rows.append(dict(model=m,metric=k,rate_pct=means[i,q],ci95_low_pct=a,ci95_high_pct=b,
                                n_items=sum(sizes.values()),bootstrap_replicates=REPS,bootstrap_seed=SEED))
    with (OUT/'baseline-item-intervals.csv').open('w',encoding='utf-8',newline='') as file:
        w=csv.DictWriter(file,lineterminator="\n",fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return bounds,{(r['model'],r['metric']):r['rate_pct'] for r in rows}
def for_plot(bars,variant):
    def pair(metric):
        return {'paired':('id','ood'),'original':('original','ood'),'orders':('original','reversed')}[variant][int(metric=='ood')]
    bounds,means=bootstrap()
    for m in BASE:
        for metric in ('id','ood'):
            assert abs(means[m,pair(metric)]-bars[m,metric]['fixed'])<1e-9
    return {(m,k):bounds[m,pair(k)] for m in BASE for k in ('id','ood')}
