"""Read and independently verify the currently published research results.

Standard library only; no data download, model training or pickle loading.
"""
from pathlib import Path
import csv,json,math,statistics,hashlib,sys
ROOT=Path(__file__).resolve().parent
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
def rows(path):
    with (ROOT/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    command=sys.argv[1] if len(sys.argv)>1 else 'report'
    if command not in ['report','verify','list']:raise SystemExit('Usage: python project.py [report|verify|list]; full research commands are in README.md')
    config=json.loads((ROOT/'results/current/config.json').read_text(encoding='utf-8'));summary=rows('results/current/summary.csv')
    if command=='list':
        print(config['description']);print('\n'.join(r['series'] for r in summary));return
    if command=='report':
        print(config['description'])
        for r in summary:print(f"{r['series']}: total={float(r['total_return']):.2%}, annual={float(r['annual_return']):.2%}, Sharpe={float(r['sharpe']):.3f}, drawdown={float(r['max_drawdown']):.2%}")
        return
    records=rows('results/current/daily.csv');groups={}
    for r in records:groups.setdefault(r['series'],[]).append(r)
    expected={r['series']:r for r in summary}
    assert set(groups)==set(expected)
    for name,data in groups.items():
        dates=[r['date'] for r in data];assert dates==sorted(set(dates))
        returns=[float(r['return']) for r in data];nav=peak=1.;dd=0.
        for r,record in zip(returns,data):
            assert math.isfinite(r) and r>-1;nav*=1+r;peak=max(peak,nav);dd=min(dd,nav/peak-1)
            assert math.isclose(nav,float(record['nav']),rel_tol=1e-10,abs_tol=1e-10)
        e=expected[name];assert len(data)==int(e['days'])
        exponent=4/float(e['quarters']) if e['quarters'] else 252/len(data)
        computed={'total_return':nav-1,'annual_return':nav**exponent-1,'max_drawdown':dd,'sharpe':statistics.mean(returns)/statistics.stdev(returns)*math.sqrt(252)}
        for key,value in computed.items():assert math.isclose(value,float(e[key]),rel_tol=1e-8,abs_tol=1e-8),(name,key,value,e[key])
    for name,key,value in config['checks']:
        actual=float(expected[name][key]);formatted=f'{actual:.2%}' if value.endswith('%') else f'{actual:.2f}'
        assert formatted==value,(name,key,formatted,value)
    if (ROOT/'results/daily_upgrade/summary.csv').exists():
        data=rows('results/daily_upgrade/summary.csv');select=lambda p:next(r for r in data if r['period']=='development' and r['scheme']=='combo_50_50' and r['policy']==p and r['cost_bps']=='25')
        reduction=1-float(select('delta')['annual_traded_notional'])/float(select('full_rebuild')['annual_traded_notional'])
        assert f'{reduction:.1%}'=='45.0%'
    if (ROOT/'results/full_gru/paired_tests.csv').exists():
        tests=[r for r in rows('results/full_gru/paired_tests.csv') if r['metric']=='daily_net_return_25bps'];assert len(tests)==24
        assert not any(float(r['mean_daily_difference'])>0 and float(r['holm_p'])<.05 for r in tests)
    manifest=json.loads((ROOT/'publication_manifest.json').read_text(encoding='utf-8'))
    for name,digest in manifest['files'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    print(f"PASS: {len(groups)} daily series; resume figures; {len(manifest['files'])} file hashes. This verifies published outputs, not raw-data/model reproducibility.")
if __name__=='__main__':main()
