import time
import pytest
from event_engine import tracker as t

def row(**kw):
    return dict(dict(symbol='X-USDT',orderId='child',tradeId='f1',side='SELL',positionSide='LONG',price=95,qty=2,time=int(time.time()*1000)),**kw)

@pytest.mark.parametrize('bad',['duplicate','wrong_side','short_qty'])
def test_bad_proof(bad):
    rows={'duplicate':[row(qty=1),row(qty=1)],'wrong_side':[row(side='BUY')],'short_qty':[row(qty=1.99)]}
    assert t._vwap_actual_fill_rows(rows[bad],'child','LONG',expected_qty=2) is None

@pytest.mark.parametrize('linked,qty,avg,ok',[(True,2,0,True),(True,1,95,False),(True,2,95,True),(False,2,0,False)])
def test_stop_link(monkeypatch,linked,qty,avg,ok):
    raw=dict(orderId='child',triggerOrderId='parent' if linked else 'other')
    monkeypatch.setattr(t,'get_order',lambda *a:dict(status='ok',order_status='FILLED',avg_price=avg,executed_qty=qty,raw_order=raw))
    monkeypatch.setattr(t,'get_fill_history',lambda *a,**kw:dict(status='ok',has_more=False,fills=[row()] if kw['order_id']=='child' else []))
    trade=dict(direction='LONG',remaining_qty=2,sl_order=dict(order_id='parent'))
    assert t._get_filled_sl_from_trade('X',trade)==((95,'parent') if ok else (None,None))

def test_tp_child(monkeypatch):
    monkeypatch.setattr(t,'get_fill_history',lambda *a,**kw:dict(status='ok',has_more=False,fills=[]))
    assert t._get_order_vwap_from_actual_fills('X','LONG','parent',0,2,dict(orderId='child',triggerOrderId='parent',fills=[row()]))[0]==95

@pytest.mark.parametrize('d,ok',[(0,False),(1,False),(1.01,True),(3,True),(3.01,False),(None,False),(float('nan'),False)])
def test_vst_only(monkeypatch,d,ok):
    import run_once as ro
    monkeypatch.setenv('VST_SHORT_1H_SUPPLY_GUARD','true')
    monkeypatch.setattr(ro,'EXECUTION_MODE','vst')
    room=dict(nearest_supporting_zone=dict(zone_type='SUPPLY'),supporting_zone_distance_r=d)
    setup=dict(event_timeframe='1h')
    assert ro._vst_short_supply_guard('SHORT',setup,room) is ok
    assert not ro._vst_short_supply_guard('LONG',setup,room)
    assert not ro._vst_short_supply_guard('SHORT',dict(event_timeframe='4h'),room)
    monkeypatch.setattr(ro,'EXECUTION_MODE','live')
    assert not ro._vst_short_supply_guard('SHORT',setup,room)
    monkeypatch.setattr(ro,'EXECUTION_MODE','vst')
    monkeypatch.delenv('VST_SHORT_1H_SUPPLY_GUARD')
    assert not ro._vst_short_supply_guard('SHORT',setup,room)
