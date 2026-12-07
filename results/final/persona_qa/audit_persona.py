"""Recalculate historical persona QA results from the supplied archive; no human inference."""
import json, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
archive=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(archive) as z:
    p,r,s,l=[pd.read_csv(z.open('persona_test/output/'+n+'.csv')) for n in ('participants','ratings','songs_played','session_log')]
assert p.participant_id.is_unique and l.participant_id.is_unique
assert not r.duplicated(['participant_id','condition']).any()
assert not s.duplicated(['participant_id','position','step']).any()
assert set(p.participant_id)==set(r.participant_id)==set(s.participant_id)==set(l.participant_id)
assert r.groupby('participant_id').size().eq(2).all() and s.groupby('participant_id').size().eq(10).all()
logs={a.participant_id:json.loads(a.notes) for a in l.itertuples()}
keys={(pid,x['playlist'],x['step'],x['song_id']):x['reason'] for pid,n in logs.items() for x in n['skipped_clips']}
s['skip_reason']=[keys.get((x.participant_id,x.position,x.step,x.song_id),'') for x in s.itertuples()];s['skipped']=s.skip_reason.ne('');s['source']='automated_persona_qa';s['playback_seconds']=np.nan
s['recomputed_distance']=np.hypot(s.song_valence-s.target_valence,s.song_arousal-s.target_arousal)
s['warning']=s.recomputed_distance.gt(1)
r['transition_naturalness']=[logs[x.participant_id]['transition_naturalness'].get(x.position) for x in r.itertuples()]
r=r.merge(p[['participant_id','target_valence','target_arousal']],on='participant_id',validate='many_to_one');r['improvement']=np.hypot(r.valence_before-r.target_valence,r.arousal_before-r.target_arousal)-np.hypot(r.valence_after-r.target_valence,r.arousal_after-r.target_arousal);r['source']='automated_persona_qa_generated_responses'
w=r.pivot(index='participant_id',columns='condition',values='improvement');w['iso_minus_direct']=w.iso-w.direct
b=r[(r.position=='B')&(r.condition=='iso')].merge(s[(s.position=='B')&(s.condition=='iso')&(s.step==1)][['participant_id','target_valence','target_arousal','song_valence','song_arousal']],on='participant_id',suffixes=('_goal','_waypoint'),validate='one_to_one');b['baseline_waypoint_gap']=np.hypot(b.valence_before-b.target_valence_waypoint,b.arousal_before-b.target_arousal_waypoint);b['baseline_song_gap']=np.hypot(b.valence_before-b.song_valence,b.arousal_before-b.song_arousal)
g=s.groupby(['participant_id','condition']).distance.mean().unstack();test=wilcoxon(w.iso,w.direct)
summary={'source':'Melody supplied persona_test.zip; historical automated app QA, real DEAM labels as reported by team, generated responses; no verified listening or human outcomes','participant_rows':len(p),'ratings':len(r),'assignments':len(s),'logs':len(l),'unique_catalog_ids_observed':int(s.song_id.nunique()),'duplicate_song_assignments_within_session':int(s.duplicated(['participant_id','song_id']).sum()),'order_counts':p.order.value_counts().to_dict(),'mean_logged_gap':s.groupby('condition').distance.mean().to_dict(),'maximum_distance_rounding_discrepancy':float(abs(s.recomputed_distance-s.distance).max()),'iso_lower_gap_cases':int((g.iso<g.direct).sum()),'tied_gap_cases':int((g.iso==g.direct).sum()),'warning_count_by_condition':s.groupby('condition').warning.sum().to_dict(),'iso_second_stale_waypoints':int(b.baseline_waypoint_gap.gt(0).sum()),'iso_second_total':len(b),'skip_count':int(s.skipped.sum()),'resume_count':sum(x['resume_count'] for x in logs.values()),'naturalness_recovered':int(r.transition_naturalness.notna().sum()),'generated_response_wilcoxon':{'W':float(test.statistic),'p':float(test.pvalue)},'actual_playback_duration':'not recorded'}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');s.to_csv(out/'audited_song_records.csv',index=False);r.to_csv(out/'audited_ratings.csv',index=False);b.to_csv(out/'iso_second_baseline_audit.csv',index=False);w.to_csv(out/'generated_response_paired.csv');g.to_csv(out/'per_case_matching.csv')
print(json.dumps(summary,indent=2))
