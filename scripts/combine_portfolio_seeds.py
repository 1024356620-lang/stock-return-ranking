"""Combine predeclared seed batches with identical model and data settings."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd
from run_portfolio_upgrade import ROOT,load_inputs
from portfolio_evaluation import evaluate

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,default=ROOT/'results/portfolio_upgrade');args=p.parse_args()
    manifests=[json.loads((root/'manifest.json').read_text(encoding='utf-8')) for root in args.inputs]
    comparable=lambda m:{k:v for k,v in m.items() if k not in ['seeds','out']}
    if any(comparable(m)!=comparable(manifests[0]) for m in manifests):raise ValueError('Input configurations differ')
    frames=[]
    for root,m in zip(args.inputs,manifests):
        for year in m['years']:frames.append(pd.read_parquet(root/str(year)/'predictions.parquet'))
    pred=pd.concat(frames,ignore_index=True)
    key=['model','seed','date','code']
    duplicates=pred[pred.duplicated(key,keep=False)]
    if not duplicates.empty and (duplicates.groupby(key).score.nunique()>1).any():raise ValueError('Conflicting duplicate predictions')
    pred=pred.drop_duplicates(key).sort_values(key)
    args.out.mkdir(parents=True,exist_ok=True)
    m={**comparable(manifests[0]),'seeds':sorted(set(s for x in manifests for s in x['seeds'])),
       'input_manifests':[str(x) for x in args.inputs],
       'code_sha256':{n:hashlib.sha256((ROOT/'scripts'/n).read_bytes()).hexdigest() for n in ['run_portfolio_upgrade.py','portfolio_evaluation.py']}}
    (args.out/'manifest.json').write_text(json.dumps(m,indent=2),encoding='utf-8')
    _,prices,audit=load_inputs(ROOT/'seq_features.parquet',ROOT/'klines.pkl')
    (args.out/'data_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    evaluate(pred,prices,args.out)

if __name__=='__main__':main()
