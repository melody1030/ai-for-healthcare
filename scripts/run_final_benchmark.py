"""Run 45 designs on a supplied catalog or the original DEAM ratings files."""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd
from isoharmonix.data import load_annotations,clean_songs
from isoharmonix.evaluation import benchmark

def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--synthetic',action='store_true');g.add_argument('--deam-dir',type=Path);g.add_argument('--clean-catalog',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--pairs',type=int,default=300);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):p.error('Use an empty/new result directory')
    if a.synthetic: cat=pd.read_csv(Path(__file__).resolve().parents[1]/'fixtures/synthetic/catalog.csv');source='synthetic';cleaning=None
    elif a.deam_dir: cat,cleaning=clean_songs(load_annotations(a.deam_dir),{},require_audio=False);source='deam_ratings_only'
    else: cat=pd.read_csv(a.clean_catalog);source='external_clean_catalog_unverified';cleaning=None
    raw,s,sc,c=benchmark(cat,a.pairs,a.seed,source);a.out.mkdir(parents=True,exist_ok=True)
    for name,df in [('per_case',raw),('summary',s),('scenarios',sc),('coverage',c)]:df.to_csv(a.out/f'{name}.csv',index=False)
    meta=dict(source=source,rows=len(cat),catalog_sha256=hashlib.sha256(cat[['song_id','valence','arousal']].to_csv(index=False).encode()).hexdigest(),seed=a.seed,scenarios=a.pairs,configurations=45,records=len(raw),supported_targets=int(c.supported.sum()),cleaning=cleaning,scope='Retrieval only, no audio or human outcome')
    (a.out/'manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
