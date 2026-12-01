"""Exploratory, reproducible GRU -> next-open portfolio research. No live trading.

Quick run: python project.py run run_portfolio_upgrade --years 2023 2024 2025 2026
Fuller seed robustness: add --seeds 0 1 2 --out runs/portfolio_3seeds
"""
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from run_crossyear import GRUPool

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['ret_1d','ma5_dev','ma20_dev','log_vol_ratio','turnover','amplitude','vol_20d']

def rank_ic(frame):
    rows=[]
    for date,g in frame.groupby('date',sort=True):
        g=g.dropna(subset=['score','y'])
        if len(g)<20 or g.y.nunique()<2:continue
        rows.append({'date':date,'rank_ic':0. if g.score.nunique()<2 else spearmanr(g.score,g.y).statistic,'n':len(g)})
    return pd.DataFrame(rows)

def load_inputs(features, prices):
    d=pd.read_parquet(features).sort_values(['code','date']).reset_index(drop=True)
    d['date']=pd.to_datetime(d.date);d['label_end']=pd.to_datetime(d.label_end)
    if d.duplicated(['code','date']).any():raise ValueError('Duplicate features')
    # User-owned pickle copied from the existing multifactor project.
    raw=pd.read_pickle(prices)
    p=pd.concat([g.assign(code=code) for code,g in raw.items()],ignore_index=True)
    p['date']=pd.to_datetime(p.date);p=p.sort_values(['code','date'])
    if p.duplicated(['code','date']).any():raise ValueError('Duplicate prices')
    check=p[['code','date']].copy();check['r']=p.groupby('code').close.pct_change(fill_method=None)
    check=d[['code','date','ret_1d']].merge(check,on=['code','date'],validate='one_to_one')
    error=(check.ret_1d-check.r).abs().dropna()
    if len(check)!=len(d) or error.max()>1e-8:raise ValueError('Features/prices do not match')
    labels=p[['code','date']].copy()
    labels['price_label']=p.groupby('code').close.shift(-5)/p.close-1
    lc=d[['code','date','label_fwd5_ret']].merge(labels,on=['code','date'],validate='one_to_one')
    label_error=(lc.label_fwd5_ret-lc.price_label).abs().dropna()
    if label_error.max()>1e-8:raise ValueError('Stored labels do not match source prices')
    calendar=pd.DatetimeIndex(sorted(p.date.unique()))
    spans=calendar.get_indexer(d.label_end)-calendar.get_indexer(d.date)
    if (p[['open','high','low','close']]<=0).any().any():raise ValueError('Nonpositive price')
    audit={'rows':len(d),'stocks':d.code.nunique(),'first_date':str(d.date.min().date()),
           'last_date':str(d.date.max().date()),'max_return_reconstruction_error':float(error.max()),
           'zero_or_missing_volume_rows':int((p.volume.fillna(0)<=0).sum()),
           'abs_return_over_30pct':int((d.ret_1d.abs()>.3).sum()),
           'max_label_reconstruction_error':float(label_error.max()),
           'labels_not_exactly_5_calendar_sessions':int((d.label_end.notna()&(spans!=5)).sum()),
           'universe':'Static 300-stock source pool; historical constituent / delisting coverage unverified',
           'adjustment':'Original loader requests BaoStock adjustflag=1; provenance not independently redownloaded'}
    return d,p,audit

def make_sample_indices(d):
    # Position windows never cross a stock boundary. No future-label filter at inference.
    valid=(d.groupby('code').cumcount()>=59)&d.flag_tradable.eq(1)
    return np.flatnonzero(valid)

def sequence_batch(matrix,indices):
    return torch.from_numpy(matrix[indices[:,None]+np.arange(-59,1)[None,:]])

@torch.no_grad()
def predict(model,matrix,indices):
    model.eval();out=[]
    for start in range(0,len(indices),512):
        out.append(model(sequence_batch(matrix,indices[start:start+512])).numpy())
    return np.concatenate(out)

def fit_gru(d,matrix,train,valid,mode,seed,args,folder):
    torch.manual_seed(seed)
    model=GRUPool(7,hidden=64,dropout=.2)
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
    ym=float(d.loc[train,'label_fwd5_ret'].mean());ys=float(d.loc[train,'label_fwd5_ret'].std())
    y=((d.label_fwd5_ret.to_numpy()-ym)/ys).astype('float32')
    groups=[g.index.to_numpy() for _,g in d.loc[train].groupby('date') if len(g)>=20]
    # Frozen quick-run design: nonoverlapping signal dates for training, all test dates for scoring.
    groups=groups[::args.train_stride]
    val_dates=sorted(d.loc[valid,'date'].unique())[::args.validation_stride]
    va=valid[d.loc[valid,'date'].isin(val_dates).to_numpy()]
    best=-np.inf;bad=0;history=[];best_state=None;started=time.time()
    for epoch in range(1,args.epochs+1):
        model.train();torch.manual_seed(seed+100003*epoch)
        rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,314159]))
        selected=[rng.choice(groups[i],min(64,len(groups[i])),replace=False) for i in rng.permutation(len(groups))]
        losses=[]
        for offset in range(0,len(selected),8):
            chunks=selected[offset:offset+8];indices=np.concatenate(chunks)
            scores=model(sequence_batch(matrix,indices));targets=torch.from_numpy(y[indices])
            per_date=[];pos=0
            for chunk in chunks:
                n=len(chunk);s=scores[pos:pos+n];t=targets[pos:pos+n];pos+=n
                if mode=='mse':loss=torch.nn.functional.mse_loss(s,t)
                else:
                    i,j=torch.triu_indices(n,n,offset=1);delta=t[i]-t[j];keep=delta!=0
                    loss=torch.nn.functional.softplus(-delta[keep].sign()*(s[i[keep]]-s[j[keep]])).mean() if keep.any() else s.sum()*0
                per_date.append(loss)
            loss=torch.stack(per_date).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            losses.append(loss.item())
        vf=d.loc[va,['date','code','label_fwd5_ret']].rename(columns={'label_fwd5_ret':'y'}).copy()
        vf['score']=predict(model,matrix,va);ic=float(rank_ic(vf).rank_ic.mean())
        history.append({'epoch':epoch,'loss':float(np.mean(losses)),'validation_rank_ic':ic,'elapsed_seconds':time.time()-started})
        print(f'{folder.name} {mode} seed={seed} epoch={epoch} valIC={ic:.5f} elapsed={time.time()-started:.1f}s',flush=True)
        if ic>best+1e-4:
            best=ic;bad=0;best_epoch=epoch;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:bad+=1
        if bad>=args.patience:break
    model.load_state_dict(best_state)
    torch.save({'state_dict':best_state,'features':FEATURES,'seed':seed,'mode':mode,'best_epoch':best_epoch},folder/f'{mode}_seed{seed}.pt')
    pd.DataFrame(history).to_csv(folder/f'{mode}_seed{seed}_history.csv',index=False)
    return model,{'mode':mode,'seed':seed,'best_epoch':best_epoch,'validation_ic':best,'train_days':len(groups),'validation_days':len(val_dates)}

def run_year(d,year,args,folder):
    folder.mkdir(parents=True,exist_ok=True)
    eligible=make_sample_indices(d);meta=d.loc[eligible]
    valid_start=pd.Timestamp(year-1,1,1);test_start=pd.Timestamp(year,1,1);test_end=pd.Timestamp(year,12,31)
    labeled=meta.label_fwd5_ret.notna()&meta.label_end.notna()
    train=eligible[(labeled&(meta.date<valid_start)&(meta.label_end<valid_start)).to_numpy()]
    valid=eligible[(labeled&(meta.date>=valid_start)&(meta.date<test_start)&(meta.label_end<test_start)).to_numpy()]
    test=eligible[((meta.date>=test_start)&(meta.date<=test_end)).to_numpy()]
    assert d.loc[train,'label_end'].max()<valid_start and d.loc[valid,'label_end'].max()<test_start
    # Scaler fitted only on training samples. Per-stock forward fill uses past rows only.
    raw=d.groupby('code')[FEATURES].ffill().fillna(0).to_numpy(dtype='float32')
    mu=raw[train].mean(axis=0);sd=raw[train].std(axis=0);sd[sd==0]=1
    matrix=((raw-mu)/sd).astype('float32')
    np.savez(folder/'scaler.npz',mean=mu,std=sd)
    results=[];logs=[]
    template=d.loc[test,['date','code','label_fwd5_ret','label_end']].rename(columns={'label_fwd5_ret':'y'}).copy()
    # IC scores restricted to labels ending inside evaluation year, trading uses every available signal.
    template.loc[template.label_end>test_end,'y']=np.nan
    for mode in ['rank','mse']:
        for seed in args.seeds:
            model,log=fit_gru(d,matrix,train,valid,mode,seed,args,folder)
            f=template.copy();f['score']=predict(model,matrix,test);f['model']='gru_'+mode;f['seed']=seed
            results.append(f);logs.append(log)
    for name,cols in [('ridge7',list(range(7))),('ridge6',[0,1,2,3,4,6])]:
        x=matrix[train][:,cols].astype('float64');y=d.loc[train,'label_fwd5_ret'].to_numpy()
        xm=x.mean(0);ym=y.mean();xc=x-xm
        beta=np.linalg.solve(xc.T@xc/len(x)+10*np.eye(len(cols)),xc.T@(y-ym)/len(x))
        f=template.copy();f['score']=(matrix[test][:,cols]-xm)@beta+ym;f['model']=name;f['seed']=-1;results.append(f)
    f=template.copy();f['score']=-d.loc[test,'turnover'].fillna(0).to_numpy();f['model']='negative_turnover';f['seed']=-1;results.append(f)
    pd.DataFrame(logs).to_csv(folder/'training_summary.csv',index=False)
    pd.concat(results,ignore_index=True).to_parquet(folder/'predictions.parquet',index=False)
    return pd.concat(results,ignore_index=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--years',type=int,nargs='+',default=[2023,2024,2025,2026]);p.add_argument('--seeds',type=int,nargs='+',default=[0])
    p.add_argument('--epochs',type=int,default=8);p.add_argument('--patience',type=int,default=3)
    p.add_argument('--train-stride',type=int,default=5);p.add_argument('--validation-stride',type=int,default=5)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--out',type=Path,default=ROOT/'runs/portfolio_upgrade')
    p.add_argument('--evaluate-only',action='store_true');args=p.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True,exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='evaluate_only'}
    config.update({'torch':torch.__version__,'python':platform.python_version(),'features_sha256':hashlib.sha256((ROOT/'seq_features.parquet').read_bytes()).hexdigest(),'prices_sha256':hashlib.sha256((ROOT/'klines.pkl').read_bytes()).hexdigest(),
      'execution':'signal close t -> next trading day open; 5-session rebalances; long-only quintiles',
      'cost_bps':[0,10,25,50], 'risk_free_rate':0,'annual_sessions':252,'full_original_10seed_replication':False})
    manifest=args.out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=config:raise ValueError('Configuration mismatch: use a new --out folder')
    manifest.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    d,prices,audit=load_inputs(ROOT/'seq_features.parquet',ROOT/'klines.pkl')
    (args.out/'data_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    allpred=[]
    for year in args.years:
        folder=args.out/str(year);saved=folder/'predictions.parquet'
        if saved.exists():pred=pd.read_parquet(saved)
        elif args.evaluate_only:raise FileNotFoundError(saved)
        else:pred=run_year(d,year,args,folder)
        allpred.append(pred)
    from portfolio_evaluation import evaluate
    evaluate(pd.concat(allpred,ignore_index=True),prices,args.out)

if __name__=='__main__':main()
