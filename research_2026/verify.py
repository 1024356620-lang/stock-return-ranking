"""Recompute return statistics from released aggregate daily returns. Python 3.10+."""
import csv, math, statistics as st
from pathlib import Path
base = Path(__file__).resolve().parent / 'results'
def rows(name):
    with (base / (name+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def check(a,b):
    if abs(a-float(b))>1e-8 or not math.isfinite(a+float(b)):
        raise ValueError((a,b))
def stats(x):
    nav=peak=1.
    dd=0.
    for r in x:
        nav*=1+r
        peak=max(peak,nav)
        dd=min(dd,nav/peak-1)
    vol=st.stdev(x)*math.sqrt(252)
    return dict(total_return=nav-1,annualized_return=nav**(252/len(x))-1,
                annualized_volatility=vol,sharpe=st.mean(x)*252/vol,max_drawdown=dd)
def hac(x):
    n=len(x)
    m=st.mean(x)
    z=[a-m for a in x]
    v=sum(a*a for a in z)
    for k in range(1,6):
        v+=2*(1-k/6)*sum(a*b for a,b in zip(z,z[k:]))
    return math.erfc(abs(m)*n/math.sqrt(2*v))
d=rows('daily')
dates=[r['date'] for r in d]
if dates!=sorted(set(dates)) or len(d)!=908 or dates[0]!='2023-01-03' or dates[-1]!='2026-09-30':
    raise ValueError('date coverage')
for r in rows('summary'):
    col=r['model']+'_'+str(int(r['limits']=='True'))+'_'+r['fee']
    x=[float(a[col]) for a in d if r['period'] in ('all',a['date'][:4])]
    check(len(x),r['days'])
    for k,v in stats(x).items():check(v,r[k])
    if col.endswith('_1_25') and r['period']=='all': print(col,stats(x))
for r in rows('tests'):
    diff=[float(a['dynamic_true_1_25'])-float(a[r['comparison']+'_1_25']) for a in d]
    check(hac(diff),r['hac_p'])
    print('vs',r['comparison'],'HAC p',hac(diff))
def total(k):
    return math.prod(1+float(a[k]) for a in d)-1
gap=total('dynamic_true_1_25')-total('equal_1_25')
check(gap,sum(float(a['wealth_difference']) for a in rows('attribution')))
print('Wealth gap',gap,'Stress gap',total('dynamic_true_1_25')-total('stress_equal'))

