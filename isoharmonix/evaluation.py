"""Catalog-only controlled benchmark using the team's balanced allocator.
No participant or audio data are generated or inferred here.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from .planner import _assign_slots, Mood, iso_path

LENGTHS=(3,5,7)
SHAPES=('linear','early','late')
METHODS=('random','iso_first','direct_first','minimum_cost','balanced_joint')

def waypoints(start,target,n,shape):
    s,t=np.asarray(start,float),np.asarray(target,float)
    if shape not in SHAPES or n not in LENGTHS: raise ValueError('Invalid design')
    Mood(*s); Mood(*t)
    if shape=='linear': return iso_path(Mood(*s),Mood(*t),n)
    u=np.linspace(0,1,n)
    f=1-(1-u)**2 if shape=='early' else u**2
    return s+(t-s)*f[:,None]

def assign(coords,ids,points,n,method,rng):
    if method not in METHODS: raise ValueError('Unknown method')
    c=np.linalg.norm(points[:,None,:]-coords[None,:,:],axis=2)
    if len(coords)<2*n: raise ValueError('Insufficient songs')
    if method=='balanced_joint':
        slots=[dict(condition='iso' if i<n else 'direct',step=i%n+1,point=p) for i,p in enumerate(points)]
        out=np.array([j for j,_ in _assign_slots(coords,ids,slots)])
    elif method=='minimum_cost':
        r,j=linear_sum_assignment(c);out=np.empty(2*n,int);out[r]=j
    elif method=='random': out=rng.choice(len(coords),2*n,replace=False)
    else:
        order=list(range(2*n)) if method=='iso_first' else list(range(n,2*n))+list(range(n))
        remaining=np.ones(len(coords),bool);out=np.empty(2*n,int)
        for i in order:
            j=int(np.argmin(np.where(remaining,c[i],np.inf)));out[i]=j;remaining[j]=False
    return out,c[np.arange(2*n),out]

def benchmark(catalog,pairs=300,seed=42,source='synthetic'):
    frame=catalog[['song_id','valence','arousal']].copy().sort_values('song_id').reset_index(drop=True)
    if frame.song_id.isna().any() or frame.song_id.duplicated().any(): raise ValueError('Invalid song IDs')
    coords=frame[['valence','arousal']].to_numpy(float);ids=np.arange(len(frame))
    if len(coords)<14 or not np.isfinite(coords).all() or not ((coords>=1)&(coords<=9)).all(): raise ValueError('Invalid catalog')
    if pairs<1: raise ValueError('Positive scenario count required')
    grid=np.array([(v,a) for v in range(1,10) for a in range(1,10)],float)
    neighbors=(np.linalg.norm(grid[:,None,:]-coords[None,:,:],axis=2)<=1).sum(axis=1)
    targets=grid[neighbors>=8]
    if not len(targets): raise ValueError('No targets meet common 8-neighbor screen')
    coverage=pd.DataFrame(dict(valence=grid[:,0],arousal=grid[:,1],neighbors=neighbors,supported=neighbors>=8))
    rng=np.random.default_rng(seed);records=[];cases=[]
    for i in range(pairs):
        t=targets[rng.integers(len(targets))]; starts=grid[np.linalg.norm(grid-t,axis=1)>=2];s=starts[rng.integers(len(starts))]
        cases.append(dict(case=i+1,start_v=s[0],start_a=s[1],target_v=t[0],target_a=t[1],source=source))
        for n in LENGTHS:
            for shape in SHAPES:
                iso=waypoints(s,t,n,shape);points=np.vstack((iso,np.tile(t,(n,1))))
                for k,method in enumerate(METHODS):
                    ix,d=assign(coords,ids,points,n,method,np.random.default_rng(seed+i*10000+n*100+SHAPES.index(shape)*10+k))
                    if len(set(ix))!=2*n: raise AssertionError('Duplicate allocation')
                    records.append(dict(case=i+1,source=source,n=n,shape=shape,method=method,mean_gap=d.mean(),iso_gap=d[:n].mean(),direct_gap=d[n:].mean(),abs_imbalance=abs(d[:n].mean()-d[n:].mean()),warning_rate=(d>1).mean(),iso_first_gap=d[0],iso_max_jump=np.linalg.norm(np.diff(coords[ix[:n]],axis=0),axis=1).max(),planned_max_fraction=np.linalg.norm(np.diff(iso,axis=0),axis=1).max()/np.linalg.norm(t-s),nominal_clip_seconds=225/n))
    raw=pd.DataFrame(records); metrics=['mean_gap','iso_gap','direct_gap','abs_imbalance','warning_rate','iso_first_gap','iso_max_jump','planned_max_fraction','nominal_clip_seconds']
    summary=raw.groupby(['source','n','shape','method'],as_index=False)[metrics].mean();summary['cases']=pairs
    return raw,summary,pd.DataFrame(cases),coverage
