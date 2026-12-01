"""Daily-bar, next-open, long-only portfolio accounting with explicit cash and costs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

def simulate(prices, signals, cost_bps=25, group=5, groups=5, rebalance=5, keep_ledger=False, price_cache=None, buffer=0., policy_by_year=None):
    if cost_bps<0 or rebalance<1:raise ValueError('Invalid cost or rebalance')
    if signals.empty:raise ValueError('Empty signal')
    if signals.duplicated(['date','code']).any():raise ValueError('Duplicate signals')
    all_dates=pd.DatetimeIndex(sorted(prices.date.unique()))
    first=pd.Timestamp(signals.date.min());last=pd.Timestamp(signals.date.max())
    # Evaluate through the last market day in the last evaluation calendar year.
    dates=all_dates[(all_dates>=first)&(all_dates<=pd.Timestamp(last.year,12,31))]
    codes=sorted(prices.code.unique());lookup={c:i for i,c in enumerate(codes)}
    cache_key=(dates[0],dates[-1],tuple(codes))
    if price_cache is not None and cache_key in price_cache:piv=price_cache[cache_key]
    else:
        piv={c:prices.pivot(index='date',columns='code',values=c).reindex(index=dates,columns=codes).to_numpy(float)
             for c in ['open','close','high','low','volume','amount']}
        if price_cache is not None:price_cache[cache_key]=piv
    schedule={}
    signal_groups={date:g for date,g in signals.groupby('date')}
    # Rebalance grid depends on trading dates, not available future labels/returns.
    if policy_by_year is None:signal_dates=dates[::rebalance]
    else:
        signal_dates=pd.DatetimeIndex([date for year in sorted(set(dates.year)) for date in dates[dates.year==year][::policy_by_year[int(year)]['rebalance']]])
    for date in signal_dates:
        loc=dates.get_loc(date)
        if loc+1>=len(dates):continue
        if date not in signal_groups:continue
        frame=signal_groups[date].dropna(subset=['score']).sort_values(['score','code'],kind='stable')
        if len(frame)<groups:continue
        names=frame.code.to_numpy() if group==0 else np.array_split(frame.code.to_numpy(),groups)[group-1]
        chosen_buffer=buffer if policy_by_year is None else policy_by_year[int(date.year)].get('buffer',0.)
        if chosen_buffer<0 or chosen_buffer>.5:raise ValueError('Invalid buffer')
        if chosen_buffer and group!=5:raise ValueError('Buffer supported only for top quintile')
        ordered=[lookup[c] for c in frame.code.to_numpy()[::-1]]
        schedule[loc+1]=(date,[lookup[c] for c in names],ordered,chosen_buffer)
    shares=np.zeros(len(codes));cash=1.;previous=1.;last_close=np.full(len(codes),np.nan)
    daily=[];trades=[];holdings=[]
    fee=cost_bps/10000
    for i,date in enumerate(dates):
        op=piv['open'][i];cl=piv['close'][i]
        usable_open=np.where(np.isfinite(op)&(op>0),op,last_close)
        held=shares>1e-14
        if np.any(held&~np.isfinite(usable_open)):raise ValueError('No valuation for held stock')
        mark_open=np.nan_to_num(usable_open)
        nav_open=float(cash+shares@mark_open)
        cash_before=cash;traded=0.;cost=0.;blocked=0
        if i in schedule:
            signal_date,names,ordered,chosen_buffer=schedule[i]
            if chosen_buffer:
                # Retain previously held names within top (20% + buffer); fill from highest ranks.
                k=len(names);retention=ordered[:min(len(ordered),k+int(np.ceil(chosen_buffer*len(ordered))))]
                retained=[j for j in retention if shares[j]>1e-14][:k]
                names=retained+[j for j in ordered if j not in retained][:k-len(retained)]
            # Full-day one-price bar is a conservative nonfill proxy, NOT exact exchange limits.
            can=(np.isfinite(op)&(op>0)&(piv['volume'][i]>0)&(piv['amount'][i]>0)&
                 np.isfinite(piv['high'][i])&np.isfinite(piv['low'][i])&
                 ~np.isclose(piv['high'][i],piv['low'][i],rtol=1e-8,atol=1e-10))
            target=np.zeros(len(codes));target[names]=nav_open/len(names)
            current=shares*mark_open
            blocked=int(((np.abs(target-current)>1e-12)&~can).sum())
            sell=np.where(can,np.maximum(current-target,0),0)
            sold=float(sell.sum());shares-=np.divide(sell,op,out=np.zeros_like(sell),where=can)
            cash+=sold*(1-fee);traded+=sold;cost+=sold*fee
            buy=np.where(can,np.maximum(target-shares*mark_open,0),0)
            needed=float(buy.sum())
            if needed>0:buy*=min(1.,max(0,cash)/(needed*(1+fee)))
            bought=float(buy.sum());shares+=np.divide(buy,op,out=np.zeros_like(buy),where=can)
            cash-=bought*(1+fee);traded+=bought;cost+=bought*fee
            assert cash>=-1e-9 and shares.min()>=-1e-10
            if keep_ledger:
                for j in np.flatnonzero((sell+buy)>1e-14):
                    trades.append({'signal_date':signal_date,'execution_date':date,'code':codes[j],
                      'side':'buy' if buy[j]>0 else 'sell','adjusted_open':op[j],
                      'notional':buy[j]+sell[j],'cost':(buy[j]+sell[j])*fee})
            # Trade and cash accounting, independent of end-of-day price changes.
            assert np.isclose(cash+shares@mark_open,nav_open-cost,atol=1e-9)
        close=np.where(np.isfinite(cl)&(cl>0),cl,last_close)
        held=shares>1e-14
        if np.any(held&~np.isfinite(close)):raise ValueError('Missing close for held stock')
        stale=int((held&~np.isfinite(cl)).sum());last_close=close
        values=shares*np.nan_to_num(close);nav=float(cash+values.sum())
        if nav<=0:raise ValueError('Nonpositive NAV')
        daily.append({'date':date,'nav':nav,'return':nav/previous-1,'cash_weight':cash/nav,
                      'traded_notional_fraction':traded/nav_open,'cost_fraction':cost/nav_open,
                      'held_stocks':int(held.sum()),'blocked_orders':blocked,'stale_valuations':stale})
        if keep_ledger and i in schedule:
            for j in np.flatnonzero(held):holdings.append({'date':date,'code':codes[j],'weight':values[j]/nav})
        previous=nav
    return pd.DataFrame(daily),pd.DataFrame(trades),pd.DataFrame(holdings)

def metrics(g):
    r=g['return'].to_numpy();nav=np.cumprod(1+r);n=len(r)
    peak=np.maximum.accumulate(np.r_[1.,nav])[1:]
    sd=r.std(ddof=1)
    return {'days':n,'total_return':nav[-1]-1,'annualized_return':nav[-1]**(252/n)-1,
      'annualized_volatility':sd*np.sqrt(252),'sharpe':r.mean()/sd*np.sqrt(252) if sd>0 else np.nan,
      'max_drawdown':float(np.min(nav/peak-1)),
      'annual_traded_notional':g.traded_notional_fraction.sum()*252/n,
      'mean_cash_weight':g.cash_weight.mean(),'blocked_orders':int(g.blocked_orders.sum()),
      'stale_valuations':int(g.stale_valuations.sum())}

def hac_bootstrap(diff,seed=2718):
    x=np.asarray(diff,float);x=x[np.isfinite(x)];n=len(x);mean=x.mean();z=x-mean
    lag=min(5,n-1);lr=float(z@z/n)
    for k in range(1,lag+1):lr+=2*(1-k/(lag+1))*float(z[k:]@z[:-k]/n)
    se=np.sqrt(max(0,lr)/n);p=2*norm.sf(abs(mean/se)) if se>0 else (1. if mean==0 else 0.)
    rng=np.random.default_rng(seed);block=min(10,n);vals=[]
    for _ in range(2000):
        starts=rng.integers(0,n-block+1,size=int(np.ceil(n/block)))
        ix=(starts[:,None]+np.arange(block)).ravel()[:n];vals.append(x[ix].mean())
    lo,hi=np.quantile(vals,[.025,.975])
    return {'mean_daily_difference':mean,'hac_p':p,'bootstrap_low':lo,'bootstrap_high':hi,'n':n}

def holm(p):
    p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p));out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out

def evaluate(predictions,prices,out):
    from run_portfolio_upgrade import rank_ic
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Multiple seeds are a predetermined cross-sectional percentile-score ensemble.
    predictions=predictions.copy()
    predictions['pct_score']=predictions.groupby(['model','seed','date']).score.rank(pct=True)
    ensemble=predictions.groupby(['model','date','code'],as_index=False).agg(score=('pct_score','mean'),y=('y','first'))
    models=sorted(ensemble.model.unique());frames=[];icframes=[];seed_summary=[];cache={}
    for (model,seed,year),g in predictions.groupby(['model','seed',predictions.date.dt.year]):
        ic=rank_ic(g);seed_summary.append({'model':model,'seed':seed,'year':year,'mean_rank_ic':ic.rank_ic.mean(),'days':len(ic)})
    pd.DataFrame(seed_summary).to_csv(out/'seed_ic_summary.csv',index=False)
    for model in models:
        s=ensemble[ensemble.model.eq(model)].copy();ic=rank_ic(s);ic['model']=model;icframes.append(ic)
        for group in range(1,6):
            for bps in [0,10,25,50]:
                keep=group==5 and bps==25
                daily,trades,holds=simulate(prices,s,bps,group,keep_ledger=keep,price_cache=cache)
                daily['model']=model;daily['group']=group;daily['cost_bps']=bps;frames.append(daily)
                if keep:
                    trades.to_csv(out/f'{model}_trades_25bps.csv',index=False)
                    holds.to_csv(out/f'{model}_holdings_25bps.csv',index=False)
        print('Portfolio evaluated:',model,flush=True)
    base=ensemble[ensemble.model.eq(models[0])].copy()
    for bps in [0,10,25,50]:
        daily,_,_=simulate(prices,base,bps,0,price_cache=cache)
        daily['model']='equal_weight';daily['group']=0;daily['cost_bps']=bps;frames.append(daily)
    nav=pd.concat(frames,ignore_index=True);nav.to_csv(out/'daily_portfolios.csv',index=False)
    ic=pd.concat(icframes,ignore_index=True);ic.to_csv(out/'daily_rank_ic.csv',index=False)
    rows=[]
    for (model,group,bps),g in nav.groupby(['model','group','cost_bps']):
        for period,sub in [('all',g)]+[(str(year),f) for year,f in g.groupby(g.date.dt.year)]:
            m=metrics(sub);m.update({'model':model,'group':group,'cost_bps':bps,'period':period})
            b=nav[nav.model.eq('equal_weight')&nav.cost_bps.eq(bps)].set_index('date').loc[sub.date]
            active=sub['return'].to_numpy()-b['return'].to_numpy();sd=active.std(ddof=1)
            m['information_ratio']=active.mean()/sd*np.sqrt(252) if sd>0 else np.nan
            m['relative_wealth_return']=np.prod(1+sub['return'])/np.prod(1+b['return'])-1
            rows.append(m)
    pd.DataFrame(rows).to_csv(out/'portfolio_summary.csv',index=False)
    comparisons=[]
    # Predeclared three comparisons, within-year Holm adjustment. Descriptive exploratory evidence.
    for year in sorted(ic.date.dt.year.unique()):
        pivot=ic[ic.date.dt.year.eq(year)].pivot(index='date',columns='model',values='rank_ic')
        for baseline in ['gru_mse','ridge6','negative_turnover']:
            diff=(pivot.gru_rank-pivot[baseline]).dropna();row=hac_bootstrap(diff)
            row.update({'year':year,'comparison':'gru_rank - '+baseline,'metric':'daily_rank_ic'});comparisons.append(row)
    for year in sorted(nav.date.dt.year.unique()):
        selected=nav[nav.date.dt.year.eq(year)&nav.group.eq(5)&nav.cost_bps.eq(25)]
        pivot=selected.pivot(index='date',columns='model',values='return')
        for baseline in ['gru_mse','ridge6','negative_turnover']:
            row=hac_bootstrap((pivot.gru_rank-pivot[baseline]).dropna())
            row.update({'year':year,'comparison':'gru_rank - '+baseline,'metric':'daily_net_return_25bps'});comparisons.append(row)
    comp=pd.DataFrame(comparisons)
    comp['holm_p']=comp.groupby(['year','metric']).hac_p.transform(lambda p:holm(p.to_numpy()))
    comp.to_csv(out/'paired_tests.csv',index=False)
    seed_ports=[]
    for (model,seed),frame in predictions[predictions.model.str.startswith('gru_')].groupby(['model','seed']):
        daily,_,_=simulate(prices,frame,25,5,price_cache=cache)
        for period,sub in [('all',daily)]+[(str(y),g) for y,g in daily.groupby(daily.date.dt.year)]:
            row=metrics(sub);row.update({'model':model,'seed':seed,'period':period});seed_ports.append(row)
    pd.DataFrame(seed_ports).to_csv(out/'seed_portfolio_summary.csv',index=False)
    source=Path(__file__).resolve().parents[1]/'seq_features.parquet'
    if source.exists():
        features=pd.read_parquet(source,columns=['date','code','turnover','vol_20d','ret_1d'])
        diagnostic=ensemble.merge(features,on=['date','code'],validate='many_to_one')
        exposures=[]
        for (model,date),g in diagnostic.groupby(['model','date']):
            row={'model':model,'date':date}
            for col in ['turnover','vol_20d','ret_1d']:
                clean=g[['score',col]].dropna()
                row[col+'_spearman']=clean.corr(method='spearman').iloc[0,1] if len(clean)>=20 else np.nan
            exposures.append(row)
        pd.DataFrame(exposures).to_csv(out/'score_factor_correlations.csv',index=False)
    spread=[]
    for model in models:
        q=nav[nav.model.eq(model)&nav.cost_bps.eq(0)].pivot(index='date',columns='group',values='return')
        for date,v in (q[5]-q[1]).items():spread.append({'date':date,'model':model,'q5_minus_q1_diagnostic':v})
    pd.DataFrame(spread).to_csv(out/'quantile_spread_diagnostic.csv',index=False)
    plot_results(nav,out)

def plot_results(nav,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(13,8))
    top=nav[nav.cost_bps.eq(25)&(nav.group.eq(5)|nav.model.eq('equal_weight'))]
    for model,g in top.groupby('model'):
        axs[0,0].plot(g.date,g.nav,label=model)
        n=g.nav.to_numpy();dd=n/np.maximum.accumulate(np.r_[1.,n])[1:]-1
        axs[0,1].plot(g.date,dd,label=model)
    axs[0,0].set_title('Next-open long-only NAV | 25 bps per side');axs[0,0].legend(fontsize=7)
    axs[0,1].set_title('Daily drawdown')
    for q,g in nav[nav.model.eq('gru_rank')&nav.cost_bps.eq(25)].groupby('group'):
        axs[1,0].plot(g.date,g.nav,label=f'Q{q}')
    axs[1,0].set_title('GRU rank quintiles | Q5 = highest score');axs[1,0].legend(fontsize=7)
    for bps,g in nav[nav.model.eq('gru_rank')&nav.group.eq(5)].groupby('cost_bps'):
        axs[1,1].plot(g.date,g.nav,label=f'{bps} bps')
    axs[1,1].set_title('GRU rank Q5 cost sensitivity');axs[1,1].legend(fontsize=7)
    for ax in axs.flat:ax.grid(alpha=.25);ax.tick_params(axis='x',rotation=20)
    fig.suptitle('Exploratory static-universe backtest | no exact limit / capacity model',fontsize=11)
    fig.tight_layout();fig.savefig(out/'portfolio_dashboard.png',dpi=160);plt.close(fig)
