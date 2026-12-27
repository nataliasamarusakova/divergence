from types import SimpleNamespace
import pytest
import pandas as pd
import event_engine.signals as s
from test_runtime_guards import _make_mitigation_runtime_fixture

def bars(n):
    return pd.DataFrame([dict(open=100.,high=101.,low=99.,close=100.,volume=100.,close_time=(i+1)*900000-1) for i in range(n)])

@pytest.mark.parametrize('side',['bullish','bearish'])
@pytest.mark.parametrize('case',['late','opposite','early','valid'])
def test_first_structural_break(side,case,monkeypatch):
    bull=side=='bullish'
    d=_make_mitigation_runtime_fixture(side)
    monkeypatch.setattr(s,'_pivots',lambda *args: ([100,110],[105]) if bull else ([105],[100,110]))
    cols=['open','high','low','close']
    if case=='early':
        d.loc[112,cols]=d.loc[113,cols]
        d.loc[113,cols]=d.loc[114,cols]
    if case=='late':
        d.loc[114,cols]=d.loc[113,cols]
        d.loc[113,cols]=[105,106,104,105.1] if bull else [95,96,94,94.9]
    if case=='opposite':
        d.loc[113,cols]=[114,115,107,108] if bull else [86,93,85,92]
    assert bool(s.detect_mitigation_block(d,'X')) == (case=='valid')

@pytest.mark.parametrize('side',['LONG','SHORT'])
@pytest.mark.parametrize('idx',[2,20])
def test_volume_window(side,idx):
    d=bars(22)
    d.loc[idx,['close','volume']]=[100.5 if side=='LONG' else 99.5,200.]
    result=s.diagnose_15m_retest_trigger(d,side,100,int(d.close_time[idx-1]),max_delay_min=15,volume_mult=1.1)
    assert result['ok']==(idx==20)

@pytest.mark.parametrize('key',['oi','liq_short24','liq_long24','valid'])
@pytest.mark.parametrize('side',['LONG','SHORT'])
def test_cascade_data(side,key):
    d=bars(80)
    long=side=='LONG'
    d.loc[79,['open','high','low','close','volume']]=[102,111,102,110,500] if long else [98,98,89,90,500]
    r=SimpleNamespace(oi=100,liq_short24=1,liq_long24=1)
    if key!='valid':
        setattr(r,key,float('nan'))
    result=s.detect_liquidation_cascade_fvg(r,d,'X')
    assert bool(result)==(key not in {'oi','liq_short24' if long else 'liq_long24'})

@pytest.mark.parametrize('missing',[40,50,45])
def test_cvd_endpoints(missing):
    d=bars(60)
    d.loc[40,'low']=97.
    d.loc[50,'low']=95.
    d.loc[52,'volume']=200.
    d['bar_delta_usdt']=1.
    d['taker_flow_valid']=True
    d.loc[missing,'taker_flow_valid']=False
    events=s.detect_divergences(s.add_cvd(d),'X')
    assert any(e['event_type']=='REGULAR_BULLISH_BINGX_CVD' for e in events)==(missing==45)

@pytest.mark.parametrize('side',['LONG','SHORT'])
@pytest.mark.parametrize('change',['volume','touch','none'])
def test_second_zone_snapshot(side,change):
    from test_v1456 import T, sample
    from event_engine import zone_entries as ze
    rows,snapshot=sample(side)
    def load(symbol):
        return snapshot
    event,_=ze.detect('X',rows,T,load)
    if change=='volume':
        rows[-1]['volume']=50
    if change=='touch':
        rows[-2].update(open=100.,close=100.,high=100.1,low=99.9)
    assert (ze.recheck(event,pd.DataFrame(rows).to_dict('records'),T,load) is None)==(change=='none')

@pytest.mark.parametrize('side',['LONG','SHORT'])
@pytest.mark.parametrize('bad',[False,True])
def test_macd_actual_cross(side,bad):
    d=bars(220)
    d['close_time']=(d.close_time+1)*16-1
    d.loc[219,'close']=100.8 if side=='LONG' else 99.2
    if bad:
        d.loc[100,'low']=float('nan')
    events=s.detect_macd_4h(d,'X')
    if bad:
        assert not events
    else:
        assert events[0]['direction']==side
        assert events[0]['timestamps']['detected_at_ts']==d.close_time.iloc[-1]
        assert not s.detect_macd_4h(d,'X','1h')
        assert not s.detect_macd_4h(d.assign(close=100.),'X')

@pytest.mark.parametrize('bull',[True,False])
@pytest.mark.parametrize('opposite',[True,False])
def test_ob_direction(bull,opposite,monkeypatch):
    from test_runtime_guards import _make_ob_wick_invalidation_fixture
    d=_make_ob_wick_invalidation_fixture(bull)
    d.loc[54,['high','low']]=[100.4,99.6]
    monkeypatch.setattr(s,'_pivots',lambda *args,**kw: ([],[50]) if bull else ([50],[]))
    if opposite:
        if bull:
            d.loc[53,['open','high','low']]=[115.,116.,106.]
        else:
            d.loc[53,['open','high','low']]=[85.,94.,84.]
    assert bool(s.detect_order_block(d,'X'))== (not opposite)

@pytest.mark.parametrize('name',[n for n in dir(s) if n.startswith('detect_')])
@pytest.mark.parametrize('tf',['1h','4h'])
def test_flat_market(name,tf):
    d=bars(260)
    d['close_time']=(d.close_time+1)*(4 if tf=='1h' else 16)-1
    args=[d,'X',tf]
    if name.startswith('detect_liquidation'):
        args.insert(0,SimpleNamespace(oi=100,liq_short24=1,liq_long24=1))
    assert not getattr(s,name)(*args)

@pytest.mark.parametrize('kind,changed',[
    ('MITIGATION_BLOCK_BULLISH',True),('BREAKER_BLOCK_BEARISH',True),
    ('REGULAR_BULLISH_BINGX_CVD',True),('HIDDEN_BEARISH_MACD',False),
    ('CRT_BULLISH',False),('DEMAND_RECLAIM_LONG_4H',False)])
def test_legacy_scope(kind,changed):
    import run_once
    assert run_once._needs_signal_revision(kind) is changed
