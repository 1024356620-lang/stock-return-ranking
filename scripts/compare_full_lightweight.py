"""Compare training protocols under the same fixed calendar and portfolio costs."""
import json
from pathlib import Path
import pandas as pd
from run_portfolio_upgrade import ROOT,load_inputs
from evaluate_full_gru import signals_for,annual_policies
from portfolio_evaluation import simulate,metrics

def main():
    out=ROOT/'results/full_gru';parts=[]
    for directory in ['portfolio_upgrade','portfolio_additional_seeds']:
        for year in [2023,2024,2025,2026]:
            f=pd.read_parquet(ROOT/'runs'/directory/str(year)/'predictions.parquet')
            parts.append(f[f.model.isin(['gru_rank','gru_mse'])])
    p=pd.concat(parts,ignore_index=True)
    assert not p.duplicated(['model','seed','date','code']).any()
    assert set(p.seed)=={0,1,2}
    assert p.groupby(['model','date','code']).seed.nunique().eq(3).all()
    d,prices,_=load_inputs(ROOT/'seq_features.parquet',ROOT/'klines.pkl')
    s=signals_for(p,d);full=pd.read_csv(out/'daily_portfolios.csv',parse_dates=['date'])
    rows=[];navs=[];cache={}
    for model in ['gru_rank','gru_mse']:
        daily,_,_=simulate(prices,s[s.model.eq(model)],25,5,policy_by_year=annual_policies([2023,2024,2025,2026]),price_cache=cache)
        reference=full[full.model.eq(model)&full.cost_bps.eq(25)&full.group.eq(5)]
        assert daily.date.tolist()==reference.date.tolist()
        for scheme,g in [('lightweight',daily),('full',reference)]:
            navs.append(g.assign(training_scheme=scheme,model=model))
            for period,part in [('all',g)]+[(str(y),x) for y,x in g.groupby(g.date.dt.year)]:
                row=metrics(part);row.update({'model':model,'training_scheme':scheme,'period':period});rows.append(row)
    pd.DataFrame(rows).to_csv(out/'training_budget_comparison.csv',index=False)
    pd.concat(navs,ignore_index=True).to_csv(out/'training_budget_daily.csv',index=False)
    (out/'training_budget_note.json').write_text(json.dumps({'comparison':'Descriptive protocol comparison on identical annual-reset 5-session calendar, universe and 25bps costs',
      'limitations':'Original training restoration also changes scaler convention, label standardization, sampling, optimizer-update grouping, scheduler, validation cadence, stopping budget and device/library; not a one-hyperparameter causal experiment. Does not select final strategy or alter primary tests.'},indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).query("period == 'all'")[['model','training_scheme','total_return','sharpe']].to_string(index=False))

if __name__=='__main__':main()
