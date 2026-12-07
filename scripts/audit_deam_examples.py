"""Reproduce catalog exploration and inspect best/worst five-linear matches."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from isoharmonix.data import load_annotations, clean_songs
from isoharmonix.evaluation import assign, waypoints

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--deam-dir',type=Path,required=True);p.add_argument('--benchmark',type=Path,required=True);a=p.parse_args()
    cat,cleaning=clean_songs(load_annotations(a.deam_dir),{},require_audio=False)
    cat=cat.sort_values('song_id').reset_index(drop=True);xy=cat[['valence','arousal']].to_numpy();ids=np.arange(len(cat))
    raw=pd.read_csv(a.benchmark/'per_case.csv');cases=pd.read_csv(a.benchmark/'scenarios.csv').set_index('case');q=raw[(raw.n==5)&(raw['shape']=='linear')&(raw.method=='balanced_joint')].copy()
    out=[]
    for label,row in [('lowest_mean_gap',q.loc[q.mean_gap.idxmin()]),('highest_mean_gap',q.loc[q.mean_gap.idxmax()]),('highest_first_iso_gap',q.loc[q.iso_first_gap.idxmax()])]:
        c=cases.loc[row.case];s=c[['start_v','start_a']].to_numpy(float);t=c[['target_v','target_a']].to_numpy(float);pts=np.vstack([waypoints(s,t,5,'linear'),np.tile(t,(5,1))]);ix,gaps=assign(xy,ids,pts,5,'balanced_joint',np.random.default_rng(0));assert np.isclose(gaps.mean(),row.mean_gap)
        for i,(j,d) in enumerate(zip(ix,gaps)):
            out.append(dict(example=label,case=int(row.case),start_v=s[0],start_a=s[1],target_v=t[0],target_a=t[1],condition='iso' if i<5 else 'direct',step=i%5+1,song_id=int(cat.iloc[j].song_id),waypoint_v=pts[i,0],waypoint_a=pts[i,1],song_v=xy[j,0],song_a=xy[j,1],gap=d))
    pd.DataFrame(out).to_csv(a.benchmark/'case_examples.csv',index=False)
    cov=pd.read_csv(a.benchmark/'coverage.csv');merged=q.merge(cases.reset_index(),on='case');merged['start_neighbors']=[int((np.linalg.norm(xy-np.array([v,b]),axis=1)<=1).sum()) for v,b in zip(merged.start_v,merged.start_a)];merged['start_density']=np.where(merged.start_neighbors<8,'sparse (<8)','supported (>=8)');merged.groupby('start_density').agg(cases=('case','count'),mean_iso_first_gap=('iso_first_gap','mean'),mean_gap=('mean_gap','mean'),warning_rate=('warning_rate','mean')).to_csv(a.benchmark/'start_density.csv')
    stats={'cleaning':cleaning,'valence_mean':float(cat.valence.mean()),'arousal_mean':float(cat.arousal.mean()),'valence_arousal_pearson_r':float(cat.valence.corr(cat.arousal)),'six_neighbor_targets':int((cov.neighbors>=6).sum()),'eight_neighbor_targets':int((cov.neighbors>=8).sum()),'unique_mood_pairs':int(cases[['start_v','start_a','target_v','target_a']].drop_duplicates().shape[0]),'first_iso_gap_above_1':int((q.iso_first_gap>1).sum())};(a.benchmark/'exploration.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2))
if __name__=='__main__': main()
