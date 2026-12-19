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

import run_full_gru as full,hashlib
files=[dailyfile,Path(__file__),data/'PIT500_v2.zip',data/'STYLE500.zip',root/'scripts/run_crossyear.py',root/'scripts/run_full_gru.py']
spec=dict(sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},torch=torch.__version__,turn='JQ valuation.turnover_ratio; both feature subsets',years=[2023,2024,2025,2026],seeds=[0,1,2],loss='pairwise logistic')
protocol=out/'protocol.json'
if protocol.exists():assert json.loads(protocol.read_text())==spec
else:protocol.write_text(json.dumps(spec,indent=2))
assert torch.cuda.is_available() and np.isfinite(matrix).all()
# Rows selected by today's status, never by the availability of a future return.
parts=[]
ready=cl.gt(0).rolling(60).sum().eq(60)&vol.gt(0)&stop.eq(0)
for dt,members in pool.items():
    j=days.get_loc(dt)
    ids=days.get_indexer(days[days.to_period('Q')==dt.to_period('Q')])
    assert ids[0]==j and len(members)==500
    ratio=style.loc[dt].turnover_ratio.reindex(members)/vol.iloc[j-19:j+1][members].mean()
    valid=(ratio>0)&np.isfinite(ratio)
    rows,cols=np.nonzero(ready.iloc[ids][members].to_numpy()&valid.to_numpy()[None,:])
    i=ids[rows];k=op.columns.get_indexer(members)[cols]
    assert (i>=j).all() and (k>=0).all()
    parts.append(pd.DataFrame(dict(date=days[i],code=codes[k],i=i,k=k,ratio=ratio.to_numpy()[cols],anchor=dt)))
d=pd.concat(parts,ignore_index=True).sort_values(['code','date']).reset_index(drop=True)
assert not d.duplicated(['date','code']).any() and (d.anchor<=d.date).all()
i=d.i.to_numpy();k=d.k.to_numpy();scale=d.ratio.to_numpy(dtype='float32')
d['label_end']=pd.Series(days,index=days).shift(-6).reindex(d.date).values
d['target']=(op.shift(-6)/op.shift(-1)-1).to_numpy()[i,k]
d.loc[~np.isfinite(d.target),'target']=np.nan
d.groupby('anchor').agg(rows=('code','size'),unique=('code','nunique'),first=('date','min'),last=('date','max')).to_csv(out/'coverage.csv')
current=matrix[i,k].copy()
class Batch:
    def __init__(self,ix,keep):self.ix=ix;self.keep=keep
    def __len__(self):return len(self.ix)
    def __getitem__(self,key):
        u=self.ix[key]
        x=matrix[i[u,None]+np.arange(-59,1),k[u,None]].copy()

        x-=mu;x/=sd
        x[:,:,self.keep]=0
        return x
check=d[['date','code','anchor']].copy()
check['missing']=~np.isfinite(tr.to_numpy()[i,k])
check['unknown']=~known.to_numpy()[i,k]
print('missing',check.missing.sum(),'unknown status',check.unknown.sum(),flush=True)
check.groupby('anchor').agg(rows=('code','size'),missing=('missing','sum'),unknown=('unknown','sum')).to_csv(out/'daily_coverage.csv')
assert check.missing.mean()<.005
for y in spec['years']:
    year=out/str(y);year.mkdir(exist_ok=True)
    masks={'train':(d.date.dt.year<=y-2)&(d.label_end.dt.year<=y-2),'valid':(d.date.dt.year==y-1)&(d.label_end.dt.year==y-1),'test':(d.date.dt.year==y)&(d.label_end.dt.year==y)}
    ix={key:np.flatnonzero(mask&d.target.notna()) for key,mask in masks.items()}
    inference=np.flatnonzero((d.date.dt.year==y)&d.date.isin(signals))
    stats=current[ix['train']].astype('float64')
    mu=stats.mean(axis=0).astype('float32');sd=stats.std(axis=0,ddof=1).astype('float32')
    assert (sd>0).all() and d.label_end.iloc[ix['train']].max()<d.date.iloc[ix['valid']].min() and d.label_end.iloc[ix['valid']].max()<d.date.iloc[inference].min()
    info={key:dict(n=len(u),first=str(d.date.iloc[u].min().date()),last=str(d.date.iloc[u].max().date()),exit=str(d.label_end.iloc[u].max().date()),stocks=int(d.code.iloc[u].nunique())) for key,u in ix.items()}
    print(y,info,flush=True)
    (year/'audit.json').write_text(json.dumps(dict(splits=info,inference=len(inference),mu=mu.tolist(),sd=sd.tolist()),indent=2))
    for name,drop in [('style2',[0,1,2,3,5]),('other5',[4,6])]:
        def split(u):
            return Batch(u,drop),d.target.iloc[u].to_numpy(dtype='float32'),d.iloc[u][['date','code','label_end']].reset_index(drop=True)
        train=split(ix['train']);valid=split(ix['valid'])
        assert not train[0][:8][:,:,drop].any()
        for seed in spec['seeds']:
            folder=year/name/str(seed);folder.mkdir(parents=True,exist_ok=True)
            dst=folder/'pred.parquet'
            if dst.exists():continue
            nn.set_seed(seed)
            model=nn.GRUPool(7,64,.2).cuda()
            best,elapsed=full.resumed_fit(model,'rank',seed,train,valid,float(train[1].mean()),float(train[1].std()),folder)
            torch.save(model.state_dict(),folder/'best.pt')
            f=d.iloc[inference][['date','code']].copy()
            f['score']=nn.predict(model,Batch(inference,drop))
            f.to_parquet(folder/'pred.tmp',index=False)
            (folder/'pred.tmp').replace(dst)
    (year/'complete.txt').write_text('6')
print('complete')

