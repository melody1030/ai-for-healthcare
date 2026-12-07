"""Offline paired analysis for IsoHarmonix. Never edits the study CSVs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata, mannwhitneyu, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CONDITIONS = {'iso', 'direct'}
MOOD = ['valence_before','arousal_before','valence_after','arousal_after']
TARGET = ['target_valence','target_arousal']

def required(df, cols, name):
    missing = set(cols) - set(df.columns)
    if missing: raise ValueError(f'{name}: missing columns {sorted(missing)}')

def paired_stats(differences):
    d = np.round(np.asarray(differences, dtype=float), 12)
    d = d[np.isfinite(d)]
    result = dict(n=int(len(d)), median_difference=float(np.median(d)) if len(d) else None,
                  mean_difference=float(np.mean(d)) if len(d) else None,
                  positive=int((d>0).sum()), negative=int((d<0).sum()), zero=int((d==0).sum()),
                  p_two_sided=None, statistic=None, z_approx=None, effect_r=None, rank_biserial=None)
    nz = d[d != 0]
    result['n_nonzero'] = int(len(nz))
    result['median_bootstrap_95_ci_exploratory'] = None
    if len(d) >= 2:
        rng = np.random.default_rng(2026)
        medians = np.median(rng.choice(d, size=(5000,len(d)), replace=True), axis=1)
        result['median_bootstrap_95_ci_exploratory'] = [float(x) for x in np.quantile(medians,[.025,.975])]
    if not len(nz): return result
    ranks = rankdata(abs(nz))
    pos = ranks[nz>0].sum(); neg = ranks[nz<0].sum()
    # Signed normal approximation with tie correction, zero_method='wilcox', no continuity correction.
    z = (pos-neg)/np.sqrt(np.sum(ranks**2))
    result.update(z_approx=float(z), effect_r=float(z/np.sqrt(len(nz))), rank_biserial=float((pos-neg)/(pos+neg)))
    if len(nz) >= 2:
        w = wilcoxon(d, alternative='two-sided', zero_method='wilcox', method='auto')
        result.update(statistic=float(w.statistic), p_two_sided=float(w.pvalue))
    return result

def audit(participants, ratings, songs, logs):
    required(participants,['participant_id','age_18_plus','consent','playlist_A_condition','playlist_B_condition',*TARGET], 'participants')
    required(ratings,['participant_id','condition','position',*MOOD,'satisfaction','perceived_fit'],'ratings')
    required(songs,['participant_id','condition','position','step','song_id',*TARGET,'song_valence','song_arousal','distance'],'songs_played')
    required(logs,['participant_id','end_time','notes'],'session_log')
    frames = [participants,ratings,songs,logs]
    for f in frames:
        if f['participant_id'].isna().any(): raise ValueError('Missing participant ID')
    if participants.participant_id.duplicated().any() or logs.participant_id.duplicated().any():
        raise ValueError('Duplicate participant or session log; resolve before analysis')
    if ratings.duplicated(['participant_id','condition']).any() or songs.duplicated(['participant_id','condition','step']).any():
        raise ValueError('Duplicate rating or planned song step; resolve before analysis')
    for f in [ratings,songs]:
        if not set(f.condition).issubset(CONDITIONS): raise ValueError('Unknown condition')
    # Private records may include unfinished sessions. Require consent, full pairs, and matching session logs.
    ids = set().union(*(set(f.participant_id) for f in frames))
    exclusions = {}; rows = []
    for pid in sorted(ids):
        p = participants[participants.participant_id==pid]
        r = ratings[ratings.participant_id==pid].copy()
        s = songs[songs.participant_id==pid].copy()
        l = logs[logs.participant_id==pid]
        reason = None
        if len(p)!=1 or len(r)!=2 or set(r.condition)!=CONDITIONS or len(l)!=1 or pd.isna(l.iloc[0].end_time) or not str(l.iloc[0].end_time).strip(): reason='incomplete_pair_or_session'
        elif str(p.iloc[0].consent).lower()!='yes' or str(p.iloc[0].age_18_plus).lower()!='yes': reason='eligibility_or_consent'
        if reason:
            exclusions[reason]=exclusions.get(reason,0)+1; continue
        p=p.iloc[0]; l=l.iloc[0]
        expected={'A':p.playlist_A_condition,'B':p.playlist_B_condition}
        if set(expected.values())!=CONDITIONS or set(r.position)!={'A','B'} or any(expected[x.position]!=x.condition for x in r.itertuples()): raise ValueError('Condition/order mismatch')
        target=pd.to_numeric(p[TARGET],errors='coerce').to_numpy(float)
        mood=r[MOOD].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        if not np.isfinite(target).all() or not ((target>=1)&(target<=9)).all() or not np.isfinite(mood).all() or not ((mood>=1)&(mood<=9)).all():
            exclusions['missing_or_invalid_mood']=exclusions.get('missing_or_invalid_mood',0)+1; continue
        # Missing song logs do not erase observed mood outcomes; audit separately.
        match={}; match_max={}; path_error=None
        if len(s)==10 and set(s.condition)==CONDITIONS and s.song_id.nunique()==10 and not s.song_id.isna().any():
            valid=True
            for c,g in s.groupby('condition'):
                steps=pd.to_numeric(g.step,errors='coerce')
                if set(steps)!={1,2,3,4,5} or len(g)!=5 or set(g.position)!={next(k for k,v in expected.items() if v==c)}: valid=False; break
                coords=g[[*TARGET,'song_valence','song_arousal','distance']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
                if not np.isfinite(coords).all() or not ((coords[:,:4]>=1)&(coords[:,:4]<=9)).all() or not (coords[:,4]>=0).all(): valid=False; break
                calc=np.linalg.norm(coords[:,:2]-coords[:,2:4],axis=1)
                if not np.allclose(calc,coords[:,4],atol=.002,rtol=0): valid=False; break
                match[c]=float(coords[:,4].mean())
                match_max[c]=float(coords[:,4].max())
                if c=='iso':
                    first=g.loc[steps==1,TARGET].to_numpy(float)[0]
                    before=r.loc[r.condition=='iso',MOOD[:2]].to_numpy(float)[0]
                    path_error=float(np.linalg.norm(first-before))
            if not valid: match={}; match_max={}; path_error=None
        try:
            note=json.loads(l.notes) if pd.notna(l.notes) else None
            skips=note.get('skipped_clips') if isinstance(note,dict) else None
            skip_count=len(skips) if isinstance(skips,list) else None
        except (ValueError,TypeError): skip_count=None
        for i,(_,rr) in enumerate(r.iterrows()):
            b,a=mood[i,:2],mood[i,2:]
            pre=float(np.linalg.norm(b-target)); post=float(np.linalg.norm(a-target))
            row=dict(participant_id=pid,condition=rr.condition,order=expected['A']+'_first', before=pre,after=post,improvement=pre-post,
                     match_mean=match.get(rr.condition,np.nan), match_max=match_max.get(rr.condition,np.nan), iso_start_mismatch=path_error,skip_count=skip_count,
                     valence_change=float(a[0]-b[0]), arousal_change=float(a[1]-b[1]))
            for col in ['satisfaction','perceived_fit']:
                value=pd.to_numeric(rr[col],errors='coerce'); row[col]=float(value) if pd.notna(value) and 1<=value<=7 else np.nan
            rows.append(row)
    return pd.DataFrame(rows), {'observed_ids':len(ids),'excluded_by_reason':exclusions,'complete_pairs':len(rows)//2}

def summarize(rows, flow):
    report={'flow':flow,'status':'no_complete_pairs' if rows.empty else 'complete_pairs_available'}
    if rows.empty: return report
    wide=rows.pivot(index='participant_id',columns='condition')
    d=wide.improvement.iso-wide.improvement.direct
    report['primary']=paired_stats(d)
    report['conditions']={c:{k:float(g[k].median()) if g[k].notna().any() else None for k in ['before','after','improvement','match_mean','match_max','valence_change','arousal_change']} for c,g in rows.groupby('condition')}
    report['secondary']={k:paired_stats(wide[k].iso-wide[k].direct) for k in ['satisfaction','perceived_fit']}
    order=wide.order.iso
    groups={o:d[order==o] for o in ['iso_first','direct_first']}
    report['order']={o:dict(n=len(x),median_difference=float(x.median()) if len(x) else None) for o,x in groups.items()}
    baseline_delta=wide.before.iso-wide.before.direct
    report['baseline']={'median_iso_minus_direct':float(baseline_delta.median()),'spearman_with_improvement_difference':None}
    if len(d)>=3 and baseline_delta.nunique()>1 and d.nunique()>1:
        report['baseline']['spearman_with_improvement_difference']=float(spearmanr(baseline_delta,d).statistic)
    report['first_period_descriptive']={c:{'n':int(len(g)), 'median_improvement':float(g.improvement.median()) if len(g) else None} for c in ['iso','direct'] for g in [rows[(rows.condition==c)&(rows.order==c+'_first')]]}
    report['order']['p_two_sided']=float(mannwhitneyu(*groups.values(),alternative='two-sided').pvalue) if all(len(x)>=2 for x in groups.values()) else None
    valid=wide.match_mean.iso.notna() & wide.match_mean.direct.notna()
    report['match_quality']={'auditable_pairs':int(valid.sum()),'median_iso_minus_direct':float((wide.match_mean.iso-wide.match_mean.direct)[valid].median()) if valid.any() else None,
                             'direct_mean_gt_1':int((valid & (wide.match_mean.direct>1)).sum())}
    report['sensitivity_direct_mean_le_1']=paired_stats(d[valid & (wide.match_mean.direct<=1)])
    # Descriptive aggregate-only demographic checks are generated separately below.
    report['sensitivity_no_logged_skips']=paired_stats(d[wide.skip_count.iso==0])
    report['unknown_skip_status']=int(wide.skip_count.iso.isna().sum())
    report['iso_start_mismatch']={}
    for o in groups:
        m=wide.iso_start_mismatch.iso[order==o].dropna(); report['iso_start_mismatch'][o]={'n':len(m),'median':float(m.median()) if len(m) else None}
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',required=True,type=Path,help='Private formal study CSV folder, not pilot')
    parser.add_argument('--out-dir',required=True,type=Path,help='New private output directory')
    parser.add_argument('--confirm-formal',action='store_true',help='Confirm protocol, consent, pilot exclusion and provenance reviewed')
    args=parser.parse_args()
    if not args.confirm_formal or 'pilot' in str(args.data_dir.resolve()).lower(): parser.error('Only confirmed formal data; pilot paths are rejected.')
    if args.out_dir.exists(): parser.error('Output directory must be new; previous results are never overwritten.')
    if args.data_dir.resolve() in args.out_dir.resolve().parents: parser.error('Output must be separate from raw data directory.')
    fs=[pd.read_csv(args.data_dir/f'{name}.csv',dtype={'participant_id':str}) for name in ['participants','ratings','songs_played','session_log']]
    if any(f.participant_id.str.upper().str.startswith(('SIM-', 'SYN-', 'PILOT')).any() for f in fs):
        parser.error('Synthetic/pilot IDs cannot be used as formal evidence.')
    for f in fs:
        if 'source' in f and f.source.astype(str).str.contains('synthetic|simulat|pilot',case=False,regex=True).any(): parser.error('Synthetic/pilot source rejected.')
    rows,flow=audit(*fs); result=summarize(rows,flow)
    songs=fs[2]
    result['exposure_audit']={'definition':'page elapsed time is not audio playback; unknown stays unknown','song_rows':len(songs)}
    for col in ('skipped','rapid_click_flag'):
        if col in songs:
            flags=songs[col].astype('string').str.lower()
            result['exposure_audit'][col]={'true':int(flags.isin(['true','1']).sum()),'false':int(flags.isin(['false','0']).sum()),'unknown':int((~flags.isin(['true','1','false','0'])).sum())}
        else: result['exposure_audit'][col]={'unknown':len(songs)}
    # Private descriptive summaries only. Small cells suppressed, never export IDs or free text.
    if not rows.empty:
        wide = rows.pivot(index='participant_id',columns='condition',values='improvement')
        difference = (wide.iso-wide.direct).rename('difference')
        combined = fs[0].set_index('participant_id').join(difference,how='inner')
        result['demographics_private_descriptive'] = {}
        for col in ['gender','ethnicity']:
            if col not in combined: continue
            result['demographics_private_descriptive'][col] = []
            for group, subset in combined.groupby(col,dropna=True):
                if len(subset)>=5:
                    result['demographics_private_descriptive'][col].append({'group':str(group),'n':len(subset),'median_difference':float(subset.difference.median())})
    args.out_dir.mkdir(parents=True, mode=0o700)
    (args.out_dir/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if not rows.empty:
        # No participant identifiers or individual rows exported; plot still contains individual values, keep private.
        wide=rows.pivot(index='participant_id',columns='condition',values='improvement')
        fig,ax=plt.subplots(figsize=(6,4))
        for _,r in wide.iterrows(): ax.plot([0,1],[r.direct,r.iso],marker='o',alpha=.45)
        ax.set(xticks=[0,1],xticklabels=['Direct','Iso'],ylabel='Pre − post target distance',title='Paired target-distance improvement')
        ax.axhline(0,linestyle='--',linewidth=.8); fig.tight_layout(); fig.savefig(args.out_dir/'paired_improvement.png',dpi=180); plt.close(fig)
    print(f"{result['status']}: {flow['complete_pairs']} complete pairs. Private summary: {args.out_dir/'summary.json'}")
if __name__=='__main__': main()
