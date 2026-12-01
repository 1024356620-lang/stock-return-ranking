import copy,unittest
import numpy as np
import pandas as pd
import torch
import run_crossyear as original
from run_full_gru import Windows
from evaluate_full_gru import neutralize_one,choose_validation
from portfolio_evaluation import simulate
from test_portfolio_upgrade import fixture

class FullProtocolTests(unittest.TestCase):
    def test_streaming_matches_original_dense_training_update(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(7);matrix=rng.normal(size=(140,7)).astype('float32');ix=np.arange(60,100)
        lazy=Windows(matrix,ix);dense=np.stack([matrix[i-59:i+1] for i in ix]);np.testing.assert_array_equal(lazy[:],dense)
        meta=pd.DataFrame({'date':np.repeat(pd.date_range('2020-01-01',periods=2),20)})
        sampler=original.DailySampler(meta,100,20,0);y=rng.normal(size=40).astype('float32')
        torch.manual_seed(9);a=original.GRUPool(7);b=copy.deepcopy(a)
        oa=torch.optim.Adam(a.parameters(),lr=.001,weight_decay=.0001);ob=torch.optim.Adam(b.parameters(),lr=.001,weight_decay=.0001)
        torch.manual_seed(123);la=original.train_epoch(a,'rank',lazy,y,sampler,1,oa)
        torch.manual_seed(123);lb=original.train_epoch(b,'rank',dense,y,sampler,1,ob)
        self.assertAlmostEqual(la,lb,places=7)
        for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa,pb,atol=1e-7,rtol=1e-7)
    def test_projection_removes_exposure_and_ignores_labels(self):
        rng=np.random.default_rng(42)
        g=pd.DataFrame({'score':rng.normal(size=100),'vol_20d':rng.uniform(size=100),'turnover':rng.uniform(size=100),'y':rng.normal(size=100)})
        a=neutralize_one(g);g.y=1000;np.testing.assert_array_equal(a,neutralize_one(g))
        x=np.column_stack([np.ones(100),g.vol_20d.rank(pct=True),g.turnover.rank(pct=True)])
        np.testing.assert_allclose(x.T@a,0,atol=1e-8)
    def test_buffer_retains_marginal_holding(self):
        dates,p,s=fixture(12);s['score']=s.score.astype(float);s.loc[(s.date>=dates[5])&(s.code=='e'),'score']=2.5
        _,raw,_=simulate(p,s,25,keep_ledger=True)
        _,buffered,_=simulate(p,s,25,keep_ledger=True,buffer=.1)
        self.assertTrue((raw.side=='sell').any())
        self.assertFalse((buffered.side=='sell').any())
    def test_zero_buffer_matches_original(self):
        _,p,s=fixture();a,_,_=simulate(p,s,25);b,_,_=simulate(p,s,25,buffer=0.)
        pd.testing.assert_frame_equal(a,b)
    def test_validation_rejects_evaluation_year(self):
        _,p,s=fixture()
        with self.assertRaises(ValueError):choose_validation(s,p,2024)
    def test_future_prices_cannot_change_validation_choice(self):
        _,p,s=fixture(45)
        year=int(s.date.dt.year.iloc[0])+1
        raw=s.assign(model='gru_rank');residual=s.assign(model='gru_rank_neutral',score=-s.score)
        signals=pd.concat([raw,residual],ignore_index=True)
        future=p.copy();future.date=future.date+pd.Timedelta(days=366)
        first=pd.concat([p,future],ignore_index=True)
        a,ta=choose_validation(signals,first,year)
        future[['open','high','low','close']]*=100
        second=pd.concat([p,future],ignore_index=True)
        b,tb=choose_validation(signals,second,year)
        self.assertEqual(a,b);pd.testing.assert_frame_equal(ta,tb)

if __name__=='__main__':unittest.main(verbosity=2)
