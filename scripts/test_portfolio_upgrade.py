"""Deterministic tests for trading timing, cash conservation, costs and nonfills."""
import unittest
import numpy as np
import pandas as pd
from portfolio_evaluation import simulate,metrics,holm

def fixture(n=8):
    dates=pd.bdate_range('2024-01-02',periods=n)
    rows=[{'date':t,'code':c,'open':10.,'close':10.,'high':10.1,'low':9.9,'volume':100.,'amount':1000.}
          for t in dates for c in ['a','b','c','d','e']]
    p=pd.DataFrame(rows)
    s=p[['date','code']].copy();s['score']=s.code.map(dict(zip('abcde',range(5))))
    return dates,p,s

class PortfolioTests(unittest.TestCase):
    def test_signal_cannot_capture_same_day_or_next_overnight_jump(self):
        dates,p,s=fixture()
        p.loc[(p.code=='e')&(p.date>=dates[1]),['open','close','high','low']]=[20,20,20.1,19.9]
        d,t,h=simulate(p,s,0,keep_ledger=True)
        self.assertTrue(np.allclose(d.nav,1.))
        self.assertTrue((t.execution_date>t.signal_date).all())
        self.assertEqual(t.execution_date.min(),dates[1])
    def test_next_open_to_close_is_earned(self):
        dates,p,s=fixture()
        p.loc[(p.code=='e')&(p.date==dates[1]),['close','high']]=[11,11.1]
        p.loc[(p.code=='e')&(p.date>dates[1]),['open','close','high','low']]=[11,11,11.1,10.9]
        d,_,_=simulate(p,s,0)
        self.assertAlmostEqual(d.nav.iloc[-1],1.1)
    def test_initial_buy_fee_and_no_negative_cash(self):
        _,p,s=fixture();d,t,h=simulate(p,s,100,keep_ledger=True)
        self.assertAlmostEqual(d.nav.iloc[-1],1/1.01)
        self.assertGreaterEqual(d.cash_weight.min(),-1e-10)
        self.assertAlmostEqual(t.cost.sum(),.01/1.01)
        self.assertTrue((h.groupby('date').weight.sum()<=1+1e-10).all())
    def test_blocked_buy_is_cash(self):
        dates,p,s=fixture();p.loc[p.code=='e','volume']=0
        d,t,_=simulate(p,s,25,keep_ledger=True)
        self.assertTrue(np.allclose(d.nav,1.));self.assertTrue(t.empty)
        self.assertGreater(d.blocked_orders.sum(),0)
    def test_one_price_proxy_is_nonfill(self):
        _,p,s=fixture();p.loc[p.code=='e',['high','low']]=10
        d,_,_=simulate(p,s,0);self.assertTrue(np.allclose(d.cash_weight,1.))
    def test_frozen_holding_cannot_be_sold(self):
        dates,p,s=fixture(12)
        s.loc[s.date>=dates[5],'score']=-s.loc[s.date>=dates[5],'score']
        p.loc[(p.date>=dates[6])&(p.code=='e'),'volume']=0
        d,t,h=simulate(p,s,0,keep_ledger=True)
        self.assertEqual(set(t.code),{'e'});self.assertTrue((t.side=='buy').all())
        self.assertGreater(d.blocked_orders.sum(),0)
    def test_future_signals_do_not_change_past(self):
        dates,p,s=fixture(12);a,_,_=simulate(p,s,25)
        s.loc[s.date>=dates[6],'score']=-s.loc[s.date>=dates[6],'score'];b,_,_=simulate(p,s,25)
        np.testing.assert_allclose(a.nav.iloc[:7],b.nav.iloc[:7])
    def test_initial_drawdown_is_included(self):
        _,p,s=fixture();d,_,_=simulate(p,s,100)
        self.assertAlmostEqual(metrics(d)['max_drawdown'],1/1.01-1)
    def test_holm(self):
        np.testing.assert_allclose(holm([.01,.03,.02]),[.03,.04,.04])
    def test_duplicate_signal_rejected(self):
        _,p,s=fixture()
        with self.assertRaises(ValueError):simulate(p,pd.concat([s,s.iloc[:1]]))

if __name__=='__main__':unittest.main(verbosity=2)
