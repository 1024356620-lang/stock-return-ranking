"""Validation-only policy selection and exposure-controlled evaluation of full GRU runs."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from portfolio_evaluation import simulate,metrics,hac_bootstrap,holm
from run_portfolio_upgrade import ROOT,load_inputs,rank_ic

def neutralize_one(g):
    x=np.column_stack([np.ones(len(g)),g.vol_20d.rank(pct=True).fillna(.5),g.turnover.rank(pct=True).fillna(.5)])
    y=g.score.to_numpy(float)
    residual=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    if not np.allclose(x.T@residual,0,atol=1e-8):raise ValueError('Neutralization projection failed')
    return residual

def signals_for(pred,features):
    pred=pred.copy()
    pred['percentile']=pred.groupby(['model','seed','date']).score.rank(pct=True)
    s=pred.groupby(['model','date','code'],as_index=False).agg(score=('percentile','mean'),y=('y','first'))
    s=s.merge(features[['date','code','vol_20d','turnover']],on=['date','code'],validate='many_to_one')
    rank=s[s.model.eq('gru_rank')].copy()
    residual=rank.copy()
    for _,g in rank.groupby('date'):residual.loc[g.index,'score']=neutralize_one(g)
    residual['model']='gru_rank_neutral'
    vol=rank.copy();vol['score']=-vol.groupby('date').vol_20d.rank(pct=True).fillna(.5);vol['model']='low_volatility'
    turn=rank.copy();turn['score']=-turn.groupby('date').turnover.rank(pct=True).fillna(.5);turn['model']='negative_turnover'
    return pd.concat([s,residual,vol,turn],ignore_index=True)[['date','code','score','y','model']]

def choose_validation(valid,prices,year):
    if not valid.date.dt.year.eq(year-1).all():raise ValueError('Evaluation-year data entered validation selector')
    rows=[];cache={}
    for model in ['gru_rank','gru_rank_neutral']:
        frame=valid[valid.model.eq(model)]
        for freq in [5,10,20]:
            for buffer in [0.,.1]:
                daily,_,_=simulate(prices,frame,25,5,rebalance=freq,buffer=buffer,price_cache=cache)
                if daily.date.max()>=pd.Timestamp(year,1,1):raise ValueError('Validation returns crossed evaluation boundary')
                row=metrics(daily);row.update({'evaluation_year':year,'validation_year':year-1,'model':model,'rebalance':freq,'buffer':buffer})
                rows.append(row)
    table=pd.DataFrame(rows)
    order=table.assign(raw_preference=table.model.ne('gru_rank').astype(int)).sort_values(
        ['sharpe','annual_traded_notional','raw_preference','rebalance','buffer'],ascending=[False,True,True,True,True],kind='stable')
    best=order.iloc[0]
    return {'model':str(best.model),'rebalance':int(best.rebalance),'buffer':float(best.buffer),'validation_sharpe':float(best.sharpe),
      'validation_total_return':float(best.total_return),'validation_year':year-1,'evaluation_year':year},table

def load_prediction_files(root,year,split):
    frames=[]
    for mode in ['rank','mse']:
        for seed in [0,1,2]:
            folder=root/str(year)/f'{mode}_seed{seed}'
            if split=='valid':
                f=pd.read_parquet(folder/'predictions.parquet');f=f[f.split.eq('valid')].copy()
                f['model']='gru_'+mode;f['seed']=seed
            else:f=pd.read_parquet(folder/'portfolio_predictions.parquet')
            frames.append(f[['date','code','score','y','model','seed']])
    return pd.concat(frames,ignore_index=True)

def annual_policies(years,freq=5,buffer=0.):return {int(y):{'rebalance':freq,'buffer':buffer} for y in years}

def evaluate(root,out):
    out.mkdir(parents=True,exist_ok=True)
    d,prices,audit=load_inputs(ROOT/'seq_features.parquet',ROOT/'klines.pkl')
    years=[2023,2024,2025,2026];selections={};grid=[];validation=[];source=[]
    for year in years:
        if not (root/str(year)/'COMPLETE.json').exists():raise RuntimeError(f'Year {year} training not complete')
        source.append(json.loads((root/str(year)/'manifest.json').read_text()))
        valid=signals_for(load_prediction_files(root,year,'valid'),d)
        best,table=choose_validation(valid,prices,year);selections[year]=best;grid.append(table)
        validation.append(valid.assign(evaluation_year=year))
        print('VALIDATION SELECTED',year,best,flush=True)
    # Save the complete selection record before reading evaluation predictions.
    (out/'validation_selections.json').write_text(json.dumps(selections,indent=2),encoding='utf-8')
    pd.concat(grid,ignore_index=True).to_csv(out/'validation_grid.csv',index=False)
    pd.concat(validation,ignore_index=True).to_parquet(out/'validation_signals.parquet',index=False)
    pred=pd.concat([load_prediction_files(root,y,'test') for y in years],ignore_index=True)
    s=signals_for(pred,d);s.to_parquet(out/'evaluation_signals.parquet',index=False)
    ic=[];exposures=[]
    for model,g in s.groupby('model'):
        r=rank_ic(g);r['model']=model;ic.append(r)
        joined=g.merge(d[['date','code','vol_20d','turnover']],on=['date','code'],validate='one_to_one')
        for date,day in joined.groupby('date'):
            c=day[['score','vol_20d','turnover']].corr(method='spearman')
            exposures.append({'date':date,'model':model,'volatility_spearman':c.loc['score','vol_20d'],'turnover_spearman':c.loc['score','turnover']})
    ic=pd.concat(ic,ignore_index=True);ic.to_csv(out/'daily_rank_ic.csv',index=False)
    pd.DataFrame(exposures).to_csv(out/'exposure_correlations.csv',index=False)
    selected=pd.concat([s[s.date.dt.year.eq(y)&s.model.eq(selections[y]['model'])] for y in years],ignore_index=True)
    fixed=annual_policies(years);dynamic={y:{'rebalance':v['rebalance'],'buffer':v['buffer']} for y,v in selections.items()}
    dynamic_equal={y:{**v,'buffer':0.} for y,v in dynamic.items()}
    cases={model:(g,5,fixed) for model,g in s.groupby('model')}
    cases['equal_weight']=(s[s.model.eq('gru_rank')],0,fixed)
    cases['validation_selected']=(selected,5,dynamic)
    cases['low_vol_matched']=(s[s.model.eq('low_volatility')],5,dynamic)
    cases['equal_weight_matched']=(s[s.model.eq('gru_rank')],0,dynamic_equal)
    navs=[];cache={}
    for name,(frame,q,policy) in cases.items():
        for cost in [0,10,25,50]:
            daily,trades,holds=simulate(prices,frame,cost,q,policy_by_year=policy,keep_ledger=(cost==25),price_cache=cache)
            daily['model']=name;daily['cost_bps']=cost;daily['group']=q;navs.append(daily)
            if cost==25:
                trades.to_csv(out/f'{name}_trades.csv',index=False);holds.to_csv(out/f'{name}_holdings.csv',index=False)
        print('FULL PORTFOLIO',name,flush=True)
    # Fixed-schedule quintiles reveal whether sorting is monotone, independently of policy selection.
    for model in ['gru_rank','gru_rank_neutral']:
        frame=s[s.model.eq(model)]
        for q in range(1,5):
            daily,_,_=simulate(prices,frame,25,q,policy_by_year=fixed,price_cache=cache)
            daily['model']=model;daily['cost_bps']=25;daily['group']=q;navs.append(daily)
    nav=pd.concat(navs,ignore_index=True);nav.to_csv(out/'daily_portfolios.csv',index=False)
    rows=[]
    for (model,cost,q),g in nav.groupby(['model','cost_bps','group']):
        for period,part in [('all',g)]+[(str(y),x) for y,x in g.groupby(g.date.dt.year)]:
            r=metrics(part);r.update({'model':model,'cost_bps':cost,'group':q,'period':period});rows.append(r)
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    tests=[]
    ic_pairs=[('gru_rank','low_volatility'),('gru_rank','negative_turnover'),('gru_rank_neutral','gru_rank')]
    net_pairs=[('gru_rank','low_volatility'),('gru_rank','negative_turnover'),('gru_rank','equal_weight'),
               ('gru_rank_neutral','gru_rank'),('validation_selected','low_vol_matched'),('validation_selected','equal_weight_matched')]
    for year in years:
        ip=ic[ic.date.dt.year.eq(year)].pivot(index='date',columns='model',values='rank_ic')
        npiv=nav[nav.date.dt.year.eq(year)&nav.cost_bps.eq(25)&nav.group.isin([0,5])].pivot(index='date',columns='model',values='return')
        for metric,pivot,pairs in [('daily_rank_ic',ip,ic_pairs),('daily_net_return_25bps',npiv,net_pairs)]:
            for a,b in pairs:
                r=hac_bootstrap((pivot[a]-pivot[b]).dropna());r.update({'year':year,'metric':metric,'comparison':a+' - '+b});tests.append(r)
    tests=pd.DataFrame(tests);tests['holm_p']=tests.groupby(['year','metric']).hac_p.transform(lambda p:holm(p.to_numpy()))
    tests.to_csv(out/'paired_tests.csv',index=False)
    seedrows=[]
    for (model,seed),g in pred.groupby(['model','seed']):
        daily,_,_=simulate(prices,g,25,5,policy_by_year=fixed,price_cache=cache)
        for period,part in [('all',daily)]+[(str(y),x) for y,x in daily.groupby(daily.date.dt.year)]:
            r=metrics(part);r.update({'model':model,'seed':seed,'period':period});seedrows.append(r)
    pd.DataFrame(seedrows).to_csv(out/'seed_summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps({'training_manifests':source,'protocol':json.loads((ROOT/'docs/FULL_TRAINING_PROTOCOL.json').read_text()),
      'evaluation_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'portfolio_engine_sha256':hashlib.sha256((Path(__file__).parent/'portfolio_evaluation.py').read_bytes()).hexdigest(),
      'prices_sha256':hashlib.sha256((ROOT/'klines.pkl').read_bytes()).hexdigest(),
      'evaluation_versions':{'numpy':np.__version__,'pandas':pd.__version__},'source_runs':str(root)},indent=2),encoding='utf-8')
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,default=ROOT/'runs/full_gpu');p.add_argument('--out',type=Path,default=ROOT/'results/full_gru')
    a=p.parse_args();evaluate(a.runs,a.out)
