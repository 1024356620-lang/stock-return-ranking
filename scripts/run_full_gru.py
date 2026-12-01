"""Original daily training protocol, streamed windows, resumable per epoch."""
import argparse,hashlib,json,time,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import run_crossyear as original
from run_portfolio_upgrade import ROOT,FEATURES,make_sample_indices,sequence_batch,load_inputs

class Windows:
    def __init__(self,matrix,indices):self.matrix=matrix;self.indices=np.asarray(indices)
    def __len__(self):return len(self.indices)
    def __getitem__(self,key):
        ix=self.indices[key]
        return self.matrix[ix[:,None]+np.arange(-59,1)[None,:]]

def resumed_fit(model,mode,seed,train,valid,y_mu,y_std,out_dir):
    X,y,meta=train;Xv,yv,mv=valid
    yn=((y-y_mu)/y_std).astype(np.float32)
    sampler=original.DailySampler(meta,100,20,seed)
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=2,threshold=1e-4,threshold_mode='abs')
    state_path=out_dir/'resume.pt';history=[];best=-np.inf;best_state=None;best_epoch=0;bad=0;elapsed=0.;start_epoch=1
    if state_path.exists():
        s=torch.load(state_path,weights_only=False,map_location='cpu')
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);sched.load_state_dict(s['scheduler'])
        history=s['history'];best=s['best'];best_state=s['best_state'];best_epoch=s['best_epoch'];bad=s['bad'];elapsed=s['elapsed'];start_epoch=s['epoch']+1
    started=time.time()
    for epoch in range(start_epoch,51):
        if bad>=10:break
        torch.manual_seed(seed+100003*epoch);lr=opt.param_groups[0]['lr']
        loss=original.train_epoch(model,mode,X,yn,sampler,epoch,opt)
        scores=original.predict(model,Xv)
        daily=original.daily_metrics(scores,yv,mv,'valid');ic=float(daily.rank_ic.mean())
        if not np.isfinite(ic):raise ValueError('Invalid validation IC')
        sched.step(ic)
        history.append({'epoch':epoch,'train_loss':loss,'valid_rank_ic':ic,'lr_used':lr,'lr_next':opt.param_groups[0]['lr'],'elapsed_sec':elapsed+time.time()-started})
        if ic>best+1e-4:
            best=ic;best_epoch=epoch;bad=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:bad+=1
        state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),
               'history':history,'best':best,'best_state':best_state,'best_epoch':best_epoch,'bad':bad,'epoch':epoch,'elapsed':elapsed+time.time()-started}
        torch.save(state,state_path.with_suffix('.tmp'));state_path.with_suffix('.tmp').replace(state_path)
        pd.DataFrame(history).to_csv(out_dir/'history.csv',index=False)
        print(f'{out_dir.parent.name}/{mode}/{seed} epoch={epoch} valIC={ic:+.5f} best={best:+.5f} bad={bad}/10 elapsed={state["elapsed"]:.0f}s',flush=True)
    model.load_state_dict(best_state)
    return best_epoch,elapsed+time.time()-started

def prepare(d,year):
    d=d[d.date<=pd.Timestamp(year,12,31)].reset_index(drop=True)
    eligible=make_sample_indices(d);m=d.loc[eligible]
    tr_end=pd.Timestamp(year-2,12,31);va_start=pd.Timestamp(year-1,1,1);te_start=pd.Timestamp(year,1,1);te_end=pd.Timestamp(year,12,31)
    # Match original fit_scaler: unfilled training-date rows, sample std (ddof=1).
    period=d.date.between('2020-01-01',tr_end)
    mu=d.loc[period,FEATURES].mean().to_numpy(dtype=np.float32)
    sd=d.loc[period,FEATURES].std().replace(0,1.).to_numpy(dtype=np.float32)
    raw=d.groupby('code')[FEATURES].ffill().fillna(0).to_numpy()
    matrix=((raw-mu)/sd).astype(np.float32)
    masks={'train':m.date.between('2020-01-01',tr_end)&(m.label_end<va_start),
           'valid':(m.date>=va_start)&(m.date<te_start)&(m.label_end<te_start),
           'test':(m.date>=te_start)&(m.date<=te_end)&(m.label_end<=te_end)}
    splits={}
    for name,mask in masks.items():
        ix=eligible[(mask&m.label_fwd5_ret.notna()).to_numpy()]
        y=d.loc[ix,'label_fwd5_ret'].to_numpy(dtype=np.float32)
        meta=d.loc[ix,['date','code','label_end']].reset_index(drop=True)
        if not len(ix) or not np.isfinite(matrix[ix]).all():raise ValueError('Invalid split')
        splits[name]=(Windows(matrix,ix),y,meta)
    assert splits['train'][2].label_end.max()<va_start and splits['valid'][2].label_end.max()<te_start
    alltest=eligible[(m.date>=te_start).to_numpy()]
    return d,matrix,splits,mu,sd,alltest

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--year',type=int,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--out',type=Path,default=ROOT/'runs/full_daily');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    original.DEVICE=torch.device(a.device)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    folder=a.out/str(a.year);folder.mkdir(parents=True,exist_ok=True)
    config={'year':a.year,'seeds':a.seeds,'threads':a.threads,'device':a.device,'epochs':50,'patience':10,'daily_max_stocks':100,'train_stride':1,'validation_stride':1,'dates_per_update':1,
      'scheduler':{'factor':.5,'patience':2,'threshold':1e-4},'features':FEATURES,'scaler':'original raw training-date rows, ddof=1',
      'torch':torch.__version__,'python':platform.python_version(),
      'data_sha256':hashlib.sha256((ROOT/'seq_features.parquet').read_bytes()).hexdigest(),
      'training_dependency_sha256':{name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['run_crossyear.py','_crossyear_data.py','run_portfolio_upgrade.py']},
      'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path=folder/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=config:raise ValueError('Manifest mismatch')
    path.write_text(json.dumps(config,indent=2),encoding='utf-8')
    d=pd.read_parquet(ROOT/'seq_features.parquet').sort_values(['code','date']).reset_index(drop=True)
    d['date']=pd.to_datetime(d.date);d['label_end']=pd.to_datetime(d.label_end)
    d,matrix,splits,mu,sd,alltest=prepare(d,a.year)
    original.OUT_BASE=folder;original.fit=resumed_fit
    original.TRAIN_START='2020-01-01';original.TRAIN_END=f'{a.year-2}-12-31'
    original.VALID_START=f'{a.year-1}-01-01';original.VALID_END=f'{a.year-1}-12-31'
    original.TEST_START=f'{a.year}-01-01';original.TEST_END=f'{a.year}-12-31'
    rows=[]
    for mode in ['mse','rank']:
        for seed in a.seeds:
            result=original.run_one(mode,seed,splits,mu,sd);rows.append(result)
            run=folder/f'{mode}_seed{seed}';dest=run/'portfolio_predictions.parquet'
            if not dest.exists():
                ck=torch.load(run/'checkpoint.pt',weights_only=False,map_location='cpu')
                model=original.GRUPool(7,64,.2).to(original.DEVICE);model.load_state_dict(ck['state_dict'])
                f=d.loc[alltest,['date','code','label_fwd5_ret','label_end']].rename(columns={'label_fwd5_ret':'y'}).copy()
                f.loc[f.label_end>pd.Timestamp(a.year,12,31),'y']=np.nan
                f['score']=original.predict(model,Windows(matrix,alltest));f['model']='gru_'+mode;f['seed']=seed
                f.to_parquet(dest,index=False)
            pd.DataFrame(rows).to_csv(folder/'summary.csv',index=False)
    (folder/'COMPLETE.json').write_text(json.dumps({'runs':len(rows),'year':a.year,'status':'complete'}),encoding='utf-8')
    print('YEAR COMPLETE',a.year,flush=True)

if __name__=='__main__':main()
