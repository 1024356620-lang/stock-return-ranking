"""Audit full-budget training, selection provenance and saved portfolio accounting."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from portfolio_evaluation import metrics
from evaluate_full_gru import neutralize_one

ROOT=Path(__file__).resolve().parents[1]

def verify(runs,out):
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['prices_sha256']==hashlib.sha256((ROOT/'klines.pkl').read_bytes()).hexdigest()
    assert manifest['portfolio_engine_sha256']==hashlib.sha256((ROOT/'scripts/portfolio_evaluation.py').read_bytes()).hexdigest()
    trained=[]
    data_hash=hashlib.sha256((ROOT/'seq_features.parquet').read_bytes()).hexdigest()
    for year in [2023,2024,2025,2026]:
        config=json.loads((runs/str(year)/'manifest.json').read_text())
        assert config['epochs']==50 and config['patience']==10
        assert config['daily_max_stocks']==100 and config['dates_per_update']==1
        assert config['train_stride']==config['validation_stride']==1
        assert config['seeds']==[0,1,2] and config['data_sha256']==data_hash
        assert config['code_sha256']==hashlib.sha256((ROOT/'scripts/run_full_gru.py').read_bytes()).hexdigest()
        for name,digest in config.get('training_dependency_sha256',{}).items():
            assert hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()==digest
        assert json.loads((runs/str(year)/'COMPLETE.json').read_text())['runs']==6
        for mode in ['rank','mse']:
            for seed in [0,1,2]:
                folder=runs/str(year)/f'{mode}_seed{seed}'
                result=json.loads((folder/'result.json').read_text())
                assert result['mode']==mode and result['seed']==seed
                history=pd.read_csv(folder/'history.csv')
                assert history.epoch.tolist()==list(range(1,len(history)+1)) and len(history)<=50
                best=-np.inf;best_epoch=0;bad=0
                for row in history.itertuples():
                    assert bad<10
                    if row.valid_rank_ic>best+1e-4:best=row.valid_rank_ic;best_epoch=row.epoch;bad=0
                    else:bad+=1
                assert len(history)==50 or bad==10
                assert result['best_epoch']==best_epoch
                np.testing.assert_allclose(result['valid_rank_ic'],best,atol=1e-8)
                p=pd.read_parquet(folder/'predictions.parquet')
                assert not p.duplicated(['split','date','code']).any()
                assert np.isfinite(p.score).all()
                v=p[p.split.eq('valid')];t=p[p.split.eq('test')]
                assert v.date.dt.year.eq(year-1).all() and t.date.dt.year.eq(year).all()
                # Original saved prediction tables omit label_end; verify against source by keys.
                source=pd.read_parquet(ROOT/'seq_features.parquet',columns=['date','code','label_end'])
                v=v.merge(source,on=['date','code'],validate='one_to_one',suffixes=('','_source'))
                assert (v.label_end<pd.Timestamp(year,1,1)).all()
                portfolio=pd.read_parquet(folder/'portfolio_predictions.parquet')
                assert portfolio.date.dt.year.eq(year).all()
                assert np.isfinite(portfolio.score).all() and not portfolio.duplicated(['date','code']).any()
                assert (portfolio.loc[portfolio.y.notna(),'label_end']<=pd.Timestamp(year,12,31)).all()
                trained.append({'year':year,'mode':mode,'seed':seed,'epochs_run':len(history),'best_epoch':best_epoch})
    grid=pd.read_csv(out/'validation_grid.csv')
    selections=json.loads((out/'validation_selections.json').read_text())
    for year,choice in selections.items():
        g=grid[grid.evaluation_year.eq(int(year))]
        assert len(g)==12 and g.validation_year.eq(int(year)-1).all()
        b=g.assign(raw_preference=g.model.ne('gru_rank').astype(int)).sort_values(
            ['sharpe','annual_traded_notional','raw_preference','rebalance','buffer'],ascending=[False,True,True,True,True],kind='stable').iloc[0]
        assert choice['model']==b.model and choice['rebalance']==b.rebalance and choice['buffer']==b.buffer
        np.testing.assert_allclose(choice['validation_sharpe'],b.sharpe)
    valid=pd.read_parquet(out/'validation_signals.parquet')
    assert (valid.date.dt.year==valid.evaluation_year-1).all()
    nav=pd.read_csv(out/'daily_portfolios.csv',parse_dates=['date'])
    summary=pd.read_csv(out/'summary.csv',dtype={'period':str})
    assert not nav.duplicated(['model','group','cost_bps','date']).any()
    assert np.isfinite(nav[['nav','return','cash_weight']]).all().all()
    assert nav.nav.gt(0).all() and nav.cash_weight.between(-1e-9,1+1e-9).all()
    count=0
    for (model,q,bps),g in nav.groupby(['model','group','cost_bps']):
        g=g.sort_values('date');np.testing.assert_allclose(np.cumprod(1+g['return']),g.nav,rtol=1e-10)
        np.testing.assert_allclose(g.cost_fraction,g.traded_notional_fraction*bps/10000,atol=1e-12)
        for period,sub in [('all',g)]+[(str(y),x) for y,x in g.groupby(g.date.dt.year)]:
            row=summary[summary.model.eq(model)&summary.group.eq(q)&summary.cost_bps.eq(bps)&summary.period.eq(period)].iloc[0]
            for k,v in metrics(sub).items():np.testing.assert_allclose(row[k],v,rtol=1e-9,atol=1e-10,equal_nan=True)
            count+=1
    for path in out.glob('*_trades.csv'):
        t=pd.read_csv(path,parse_dates=['signal_date','execution_date'])
        assert (t.execution_date>t.signal_date).all() and t.notional.gt(0).all()
        np.testing.assert_allclose(t.cost,t.notional*.0025,atol=1e-12)
    for path in out.glob('*_holdings.csv'):
        h=pd.read_csv(path);assert h.weight.ge(-1e-10).all() and h.groupby('date').weight.sum().le(1+1e-9).all()
    signals=pd.read_parquet(out/'evaluation_signals.parquet')
    features=pd.read_parquet(ROOT/'seq_features.parquet',columns=['date','code','vol_20d','turnover'])
    raw=signals[signals.model.eq('gru_rank')].merge(features,on=['date','code'],validate='one_to_one')
    residual=signals[signals.model.eq('gru_rank_neutral')].set_index(['date','code']).score
    for date,g in raw.groupby('date'):
        expected=neutralize_one(g)
        actual=residual.reindex(pd.MultiIndex.from_frame(g[['date','code']])).to_numpy()
        np.testing.assert_allclose(expected,actual,atol=1e-12)
    budget_count=0
    if (out/'training_budget_comparison.csv').exists():
        budget=pd.read_csv(out/'training_budget_comparison.csv',dtype={'period':str})
        bd=pd.read_csv(out/'training_budget_daily.csv',parse_dates=['date'])
        for (model,scheme),g in bd.groupby(['model','training_scheme']):
            np.testing.assert_allclose(np.cumprod(1+g['return']),g.nav,rtol=1e-10)
            for period,part in [('all',g)]+[(str(y),x) for y,x in g.groupby(g.date.dt.year)]:
                row=budget[budget.model.eq(model)&budget.training_scheme.eq(scheme)&budget.period.eq(period)].iloc[0]
                for k,v in metrics(part).items():np.testing.assert_allclose(row[k],v,rtol=1e-9,atol=1e-10,equal_nan=True)
                budget_count+=1
    result={'status':'passed','training_runs':trained,'summary_rows_recomputed':count,'training_budget_rows_recomputed':budget_count,
            'simulation_series':nav.groupby(['model','group','cost_bps']).ngroups,
            'validation_selection_checked':True,'residual_projection_recomputed':True,
            'prediction_keys_and_boundaries_checked':True,'cash_costs_nav_and_trades_checked':True,
            'inference_scope':'Exploratory observed years; not untouched out-of-sample evidence'}
    (out/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='training_runs'}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,default=ROOT/'runs/full_gpu');p.add_argument('--out',type=Path,default=ROOT/'results/full_gru')
    a=p.parse_args();verify(a.runs,a.out)
