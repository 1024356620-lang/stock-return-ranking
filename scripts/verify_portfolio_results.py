"""Reconcile saved portfolio outputs and inspect raw prediction coverage."""
from pathlib import Path
import json,argparse
import numpy as np
import pandas as pd
from portfolio_evaluation import metrics

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/portfolio_upgrade'

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--require-predictions',action='store_true');args=parser.parse_args()
    manifest=json.loads((OUT/'manifest.json').read_text())
    d=pd.read_csv(OUT/'daily_portfolios.csv',parse_dates=['date'])
    summary=pd.read_csv(OUT/'portfolio_summary.csv',dtype={'period':str})
    assert not d.duplicated(['model','group','cost_bps','date']).any()
    assert np.isfinite(d[['nav','return','cash_weight']]).all().all()
    assert d.nav.gt(0).all() and d.cash_weight.between(-1e-9,1+1e-9).all()
    assert set(d.cost_bps)=={0,10,25,50}
    count=0
    for (model,q,bps),g in d.groupby(['model','group','cost_bps']):
        g=g.sort_values('date');np.testing.assert_allclose(np.cumprod(1+g['return']),g.nav,rtol=1e-10)
        for period,sub in [('all',g)]+[(str(y),x) for y,x in g.groupby(g.date.dt.year)]:
            actual=metrics(sub)
            row=summary[summary.model.eq(model)&summary.group.eq(q)&summary.cost_bps.eq(bps)&summary.period.eq(period)].iloc[0]
            for key,value in actual.items():np.testing.assert_allclose(row[key],value,rtol=1e-9,atol=1e-10,equal_nan=True)
            count+=1
    for path in OUT.glob('*_trades_25bps.csv'):
        t=pd.read_csv(path,parse_dates=['signal_date','execution_date'])
        assert (t.execution_date>t.signal_date).all() and t.notional.gt(0).all()
        np.testing.assert_allclose(t.cost,t.notional*.0025,rtol=1e-10)
    for path in OUT.glob('*_holdings_25bps.csv'):
        h=pd.read_csv(path);assert (h.weight>=-1e-10).all()
        assert (h.groupby('date').weight.sum()<=1+1e-9).all()
    skipped=[]
    for root in manifest['input_manifests']:
        root=Path(root)
        for year in manifest['years']:
            path=root/str(year)/'predictions.parquet'
            if not path.exists():
                if args.require_predictions:raise FileNotFoundError(path)
                skipped.append(str(path));continue
            p=pd.read_parquet(path)
            assert np.isfinite(p.score).all()
            assert not p.duplicated(['model','seed','date','code']).any()
            assert p.date.dt.year.eq(year).all()
            assert (p.loc[p.y.notna(),'label_end']<=pd.Timestamp(year,12,31)).all()
    report={'status':'passed' if not skipped else 'saved_results_passed_predictions_not_available','portfolio_summary_rows_recomputed':count,'simulation_series':d.groupby(['model','group','cost_bps']).ngroups,
            'cash_and_nav_checks':True,'trades_strictly_after_signals':True,'cost_reconciliation':True,
            'prediction_keys_dates_and_finiteness':not skipped,'unavailable_prediction_files':skipped,'unit_tests':'Run python project.py run test_portfolio_upgrade separately'}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))

if __name__=='__main__':main()
