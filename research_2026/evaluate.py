import os,sys,torch,json
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import numpy as np,pandas as pd
from scipy.stats import rankdata
root=Path(sys.argv[1]);data=Path(sys.argv[2])
here=Path(__file__).resolve().parent
out=here/'daily11';out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'scripts'))
import run_crossyear as nn
from portfolio_evaluation import simulate,metrics,hac_bootstrap,holm
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
nn.DEVICE=torch.device('cuda')
def jq(k):return k[3:]+('.XSHG' if k.startswith('sh') else '.XSHE')
def bs(k):return ('sh.' if k.endswith('XSHG') else 'sz.')+k[:6]

with ZipFile(data/'PIT500_v2.zip') as zf:
    m=pd.read_csv(zf.open('members.csv'),parse_dates=['date'])
    chunks=[dict(np.load(BytesIO(zf.read(f)),allow_pickle=False)) for f in sorted(zf.namelist()) if f.endswith('.npz')]
with ZipFile(data/'STYLE500.zip') as zf:style=pd.read_csv(zf.open('style.csv'),parse_dates=['day']).set_index(['day','code'])
assert m.groupby('date').code.nunique().eq(500).all()
days=pd.to_datetime(chunks[0]['days'].astype(str))
assert all(np.array_equal(c['days'],chunks[0]['days']) for c in chunks)
codes=np.concatenate([c['codes'] for c in chunks])
def wide(k):return pd.DataFrame(np.hstack([c[k] for c in chunks]),index=days,columns=codes)
op,cl,hi,lo,vol,stop=[wide(k) for k in ('open','close','high','low','volume','paused')]
del chunks
# Treat a code change as the same economic holding, adjusted using the prior close.
old,new='300114.XSHE','302132.XSHE'
prior=days<'2025-02-17'
scale=72.18/cl.loc[prior,old].dropna().iloc[-1]
for v in [op,cl,hi,lo,vol,stop]:
    v.loc[prior,new]=v.loc[prior,old]*(1 if v is vol or v is stop else scale)
m.code=m.code.replace({old:new})
style=style.reset_index().replace({'code':{old:new}}).set_index(['day','code'])
vol=vol.mask(stop==1,0)
dailyfile=here/'GRU_Daily10.zip'
with ZipFile(dailyfile) as zf:
    packs=[dict(np.load(BytesIO(zf.read(f)),allow_pickle=False)) for f in sorted(zf.namelist()) if f.endswith('.npz')]
assert np.array_equal(np.concatenate([x['codes'] for x in packs]),codes)
assert all(np.array_equal(x['days'],days.strftime('%Y%m%d').astype(int)) for x in packs)
def extra(key):
    t=pd.DataFrame(np.hstack([x[key] for x in packs]),index=days,columns=codes)
    t.loc[prior,new]=t.loc[prior,old]
    return t
tr=extra('turn')
allowed_buy=extra('buy')
allowed_sell=extra('sell')
known=extra('known')
del packs
ret=cl.pct_change(fill_method=None)
features=[ret,cl/cl.rolling(5).mean()-1,cl/cl.rolling(20).mean()-1,np.log((vol/vol.rolling(20,min_periods=12).mean()).clip(lower=.001)),tr,(hi-lo)/cl,ret.rolling(20,min_periods=15).std()]
matrix=np.stack([v.ffill().fillna(0).to_numpy(dtype='float32') for v in features],axis=-1)
grid=days[(days>='2023-01-01')&(days<='2026-09-30')]
signals=pd.DatetimeIndex([d for y in sorted(set(grid.year)) for d in grid[grid.year==y][::5]])
pool={d:sorted(g.code,key=bs) for d,g in m.groupby('date')}


end=int(sys.argv[3]) if len(sys.argv)>3 else 2026
out=here/(f'check11_{end}'+('_stress' if os.getenv('ZERO_STALE')=='1' else ''));out.mkdir(exist_ok=True)
grid=grid[grid.year<=end]
signals=signals[signals.year<=end]
years=sorted(set(grid.year))
keys=['date','code']
real=None
logs=[]
for group,folder in [('style2','daily11'),('other5','daily11')]:
    for seed in range(3):
        parts=[]
        for year in years:
            path=here/folder/str(year)/group/str(seed)
            h=pd.read_csv(path/'history.csv')
            best=-np.inf;epoch=0
            for r in h.itertuples():
                assert r.epoch-epoch<=10
                if r.valid_rank_ic>best+1e-4:best=r.valid_rank_ic;epoch=r.epoch
            assert len(h)==50 or len(h)-epoch==10
            logs.append(dict(folder=folder,group=group,seed=seed,year=year,epochs=len(h),best=epoch,validation=best))
            parts.append(pd.read_parquet(path/'pred.parquet'))
        a=pd.concat(parts).sort_values(keys).reset_index(drop=True)
        if real is None:real=a[keys].copy()
        pd.testing.assert_frame_equal(a[keys],real[keys])
        assert np.isfinite(a.score).all()
        real[group+str(seed)]=a.score
pd.DataFrame(logs).to_csv(out/'training.csv',index=False)
def ranks(f):
    f=f.copy()
    for name in ['style2','other5']:
        cols=[name+str(k) for k in range(3)]
        r=f.groupby('date')[cols].rank(pct=True)
        f[name]=pd.concat([r[c] for c in cols]).groupby(level=0).mean()
    return f
def scores(f):
    f=ranks(f)
    out=[]
    for dt,g in f.groupby('date'):
        g=g.sort_values('code',key=lambda x:x.map(bs)).copy()
        a=rankdata(g.style2);b=rankdata(g.other5)
        X=np.c_[np.ones(len(a)),a]
        e=b-X@np.linalg.lstsq(X,b,rcond=None)[0]
        g['blend']=.75*((a-a.mean())/a.std())+.25*((e-e.mean())/e.std())
        out.append(g[['date','code','blend','style2','other5']])
    return pd.concat(out)

sc={'dynamic_true':scores(real).set_index(keys).sort_index()}
# Same day eligible ranks, average over last 60 market sessions with eligible constituent records.
members=pd.DataFrame(False,index=days,columns=codes)
for day,stocks in pool.items():members.loc[days.to_period('Q')==day.to_period('Q'),stocks]=True
eligible=members&cl.gt(0).rolling(60).sum().eq(60)&vol.gt(0)&stop.eq(0)
smooth=-(features[6].where(eligible).rank(axis=1,pct=True)+tr.where(eligible).rank(axis=1,pct=True))/2
sm=smooth.rolling(60,min_periods=1).mean()
sample=sc['dynamic_true']
sample['smooth']=sm.to_numpy()[days.get_indexer(sample.index.get_level_values(0)),op.columns.get_indexer(sample.index.get_level_values(1))]
assert sample.smooth.notna().all()
# Use a common order, including tie breaks, for all simulations.
tickers=sorted(codes,key=bs);pos={v:k for k,v in enumerate(tickers)}
def array(v):return v.loc[grid,tickers].to_numpy()
O=array(op);C=array(cl);valid=array(stop)==0
B=array(allowed_buy);S=array(allowed_sell)
assert np.all(~(B|S)|valid)
def book(score,group=5,buffer=0,fee=25,limits=True):
    scheduled={}
    for date,x in score.groupby(level=0):
        i=grid.get_loc(date)
        if i+1==len(grid):continue
        frame=x.reset_index(name='score')
        frame['id']=frame.code.map(pos)
        order=frame.sort_values(['score','id']).id.to_numpy()[::-1]
        scheduled[i+1]=(order,len(order)//5 if group else len(order),date)
    shares=np.zeros(len(tickers));cash=1.;prev=1.;last=np.zeros_like(shares)
    rows=[];weights=[];events=[]
    for i,day in enumerate(grid):
        opx=O[i]
        ok=valid[i]&np.isfinite(opx)&(opx>0)
        mark=np.where(ok,opx,last)
        if day==pd.Timestamp('2023-06-30'):shares[pos['000540.XSHE']]=0.
        if os.getenv('ZERO_STALE')=='1' and day==pd.Timestamp('2024-08-30'):
            shares[pos['002505.XSHE']]=0.
        current=shares*mark
        nav=cash+current.sum()
        traded=0.;blocked=0;bb=0;ss=0
        if i in scheduled:
            order,k,date=scheduled[i]
            chosen=order[:k]
            if buffer:
                band=order[:k+int(np.ceil(buffer*len(order)))]
                keep=band[shares[band]>1e-14][:k]
                chosen=np.r_[keep,order[~np.isin(order,keep)][:k-len(keep)]]
            assert len(set(chosen))==k
            delta=-current.copy();delta[chosen]+=nav/k
            canbuy=ok&B[i] if limits else ok
            cansell=ok&S[i] if limits else ok
            bb=int(((delta>1e-12)&ok&~canbuy).sum());ss=int(((delta< -1e-12)&ok&~cansell).sum())
            blocked=int(((abs(delta)>1e-12)&~ok).sum()+bb+ss)
            sell=np.where(cansell,(-delta).clip(min=0),0)
            buy=np.where(canbuy,delta.clip(min=0),0)
            cash+=sell.sum()*(1-fee/1e4)
            if buy.sum()>0:buy*=min(1,max(0,cash)/(buy.sum()*(1+fee/1e4)))
            cash-=buy.sum()*(1+fee/1e4)
            shares+=np.divide(buy-sell,mark,out=np.zeros_like(shares),where=ok)
            traded=buy.sum()+sell.sum()
            assert cash>=-1e-9 and shares.min()>-1e-10 and abs(cash+shares@mark-nav+traded*fee/1e4)<1e-8
            events.append((i,nav,traded*fee/1e4,mark.copy()))
            weights.append(pd.Series(shares*mark/(nav-traded*fee/1e4),index=tickers,name=date))
        last=np.where(np.isfinite(C[i])&(C[i]>0),C[i],last)
        value=cash+shares@last
        assert value>0 and abs(value-prev*(value/prev))<1e-9
        rows.append([day,value,value/prev-1,cash/value,traded/nav,blocked,bb,ss,int(((shares>1e-14)&~np.isfinite(C[i])).sum())])
        prev=value
    b=pd.DataFrame(rows,columns=['date','nav','return','cash_weight','traded_notional_fraction','blocked_orders','upper','lower','stale_valuations']).set_index('date')
    return b,pd.DataFrame(weights),events

daily={};summary=[];weights={};checks=[]
cases={name:(x.blend,5,.10) for name,x in sc.items()}
cases.update(style2=(sample.style2,5,0),same_buffer=(sample.style2,5,.10),smooth=(sample.smooth,5,0),equal=(sample.style2,0,0))
for key,(vec,group,buf) in cases.items():
    for limits,fee in [(False,25),(True,25),(True,0)]:
        b,h,_=book(vec,group,buf,fee,limits)
        if limits and fee==25:weights[key]=h
        daily[f'{key}_{int(limits)}_{fee}']=b['return']
        for yr,sub in [('all',b),*b.groupby(b.index.year)]:
            summary.append(dict(model=key,limits=limits,fee=fee,period=yr,blocked_buy=sub.upper.sum(),blocked_sell=sub.lower.sum(),**metrics(sub)))
results=pd.DataFrame(summary)
results.to_csv(out/'summary.csv',index=False)
pd.DataFrame(daily).to_csv(out/'daily.csv')
print(results.query("period=='all' and fee==25")[['model','limits','total_return','annualized_return','sharpe','max_drawdown','annual_traded_notional','blocked_buy','blocked_sell']].round(5).to_string(index=False))
for key in cases:
    if key!='dynamic_true':checks.append(dict(comparison=key,**hac_bootstrap(daily['dynamic_true_1_25']-daily[key+'_1_25'])))
checks=pd.DataFrame(checks);checks['holm']=holm(checks.hac_p);checks.to_csv(out/'tests.csv',index=False)
print(checks.round(6).to_string(index=False))
exposures=[]
for day,h in weights['dynamic_true'].iterrows():
    eq=weights['equal'].loc[day]
    day0=grid[grid.to_period('Q')==day.to_period('Q')][0]
    factors=style.loc[day0].reindex(tickers)
    idx=sc['dynamic_true'].loc[day].index
    def diff(x):
        t=x.reindex(idx).rank(pct=True).reindex(tickers).fillna(.5)
        return (h-eq)@t
    exposures.append(dict(date=day,cap=diff(factors.market_cap),turnover=diff(tr.loc[day]),vol=diff(features[6].loc[day]),industry_distance=.5*(h-eq).groupby(factors.sector.fillna('missing')).sum().abs().sum()))
e=pd.DataFrame(exposures);e.to_csv(out/'exposure.csv',index=False)
print(e.mean(numeric_only=True))

a,w,ev=book(sample.blend,5,.10)
b,v,evb=book(sample.style2,0,0)
ref=pd.read_csv(out/'daily.csv',index_col=0,parse_dates=True)
for x,k in [(a,'dynamic_true'),(b,'equal')]:
    np.testing.assert_allclose(x['return'],ref[k+'_1_25'],atol=1e-10)
def regression(x,y):
    X=np.c_[np.ones(len(y)),x]
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    u=y-X@beta
    return dict(alpha_daily=beta[0],beta=beta[1],r2=1-u.var()/y.var(),tracking_error=(y-x).std(ddof=1)*np.sqrt(252))
beta=[]
for period,sub in [('all',a),*a.groupby(a.index.year)]:
    beta.append(dict(period=period,**regression(b.loc[sub.index,'return'].values,sub['return'].values)))
pd.DataFrame(beta).to_csv(out/'market.csv',index=False)
print('beta',beta[0])
endprice=pd.DataFrame(C).where(lambda x:x>0).ffill().iloc[-1].to_numpy()
contrib=[];sectorlist=[]
for j,day in enumerate(w.index):
    i,an,fee,price=ev[j];ii,bn,fee2,p2=evb[j]
    assert i==ii and np.array_equal(price,p2) and grid[i]>day
    if j+1<len(ev):
        stopday,anext,_,nextprice=ev[j+1]
        bnext=evb[j+1][1]
    else:stopday=len(grid)-1;nextprice=endprice;anext=a.nav.iloc[-1];bnext=b.nav.iloc[-1]
    wp=w.loc[day];wb=v.loc[day]
    members=sample.loc[day].index
    active=tickers
    mask=(wp>1e-12)|(wb>1e-12)|pd.Index(tickers).isin(members)
    r=np.divide(nextprice,price,out=np.ones_like(price),where=price>0)-1
    if grid[i]<pd.Timestamp('2023-06-30')<=grid[stopday]:r[pos['000540.XSHE']]=-1.
    r=pd.Series(r,index=tickers).loc[mask]
    p=wp.loc[mask];q=wb.loc[mask];diff=p-q
    assert abs((1-fee/an)*(1+p@r)-anext/an)<1e-7
    assert abs((1-fee2/bn)*(1+q@r)-bnext/bn)<1e-7
    anchor=grid[grid.to_period('Q')==day.to_period('Q')][0]
    data0=style.loc[anchor].reindex(r.index)
    industry=data0.sector.astype(str).fillna('missing')
    z=pd.DataFrame(dict(size=data0.market_cap,vol=features[6].loc[day].reindex(r.index),turn=tr.loc[day].reindex(r.index))).rank(pct=True).fillna(.5)
    # Industry first, then simultaneous within-industry style regression.
    zz=z-z.groupby(industry).transform('mean')
    avg=r.groupby(industry).transform('mean')
    coef=np.linalg.lstsq(zz.to_numpy(),(r-avg).to_numpy(),rcond=None)[0]
    factors=zz.mul(coef,axis=1)
    residual=r-avg-factors.sum(axis=1)
    sector=diff.groupby(industry).sum()
    sectorlist.append(sector.rename(day))
    costs=-(fee/an)*(1+p@r)+(fee2/bn)*(1+q@r)
    total=anext/an-bnext/bn
    market=diff.sum()*r.mean()
    parts=dict(cash=market,industry=diff@(avg-r.mean()),size=diff@factors['size'],vol=diff@factors['vol'],turn=diff@factors['turn'],residual=diff@residual,fees=costs)
    assert abs(total-sum(parts.values()))<1e-7
    # Exact relative terminal wealth decomposition via lagged strategy wealth and future benchmark growth.
    mult=an*b.nav.iloc[-1]/bnext
    contrib.append(dict(signal=day,entry=grid[i],end=grid[stopday],net_diff=total,mult=mult,**parts))
c=pd.DataFrame(contrib)
c.to_csv(out/'attribution_intervals.csv',index=False)
res=c[list(parts)].mul(c.mult,axis=0).sum()
assert abs(res.sum()-(a.nav.iloc[-1]-b.nav.iloc[-1]))<1e-7
res.to_csv(out/'attribution.csv',header=['wealth_difference'])
print('contributions',res.round(6).to_dict(),res.sum())
ex=pd.DataFrame(sectorlist).fillna(0).mean().sort_values()
ex.to_csv(out/'industry_weights.csv',header=['mean_active_weight'])
print(ex.iloc[[0,1,-2,-1]])

