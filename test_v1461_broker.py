"""v14.61 forensic broker proof: raw response identity, directional protection and ledger duplicates."""
import pytest
from event_engine import bingx as bx


def _order(monkeypatch, raw, *, oid='PARENT', cid=None):
    monkeypatch.setattr(bx, 'to_bx_symbol', lambda _: 'BTC-USDT')
    monkeypatch.setattr(bx, '_request', lambda *a, **k: {'code': 0, 'data': {'order': raw}})
    return bx._query_order('BTC', order_id=oid, client_order_id=cid)


def test_raw_child_identity_does_not_conflate_parent(monkeypatch):
    result=_order(monkeypatch, {'symbol':'BTC-USDT','orderId':'CHILD','triggerOrderId':'PARENT',
                               'status':'FILLED','executedQty':'2','origQty':'2','avgPrice':'95','side':'SELL','positionSide':'LONG'})
    assert result['status']=='ok'
    assert result['order_id']=='CHILD'
    assert result['requested_order_id']=='PARENT'
    assert result['trigger_order_id']=='PARENT'
    assert result['raw_order']['orderId']=='CHILD'


@pytest.mark.parametrize('raw',[
    {'status':'FILLED','executedQty':'2','avgPrice':'95'},
    {'symbol':'BTC-USDT','triggerOrderId':'PARENT','status':'FILLED','executedQty':'2','avgPrice':'95'},
    {'symbol':'ETH-USDT','orderId':'PARENT','status':'FILLED','executedQty':'2','avgPrice':'95'},
    {'symbol':'BTC-USDT','orderId':'CHILD','status':'FILLED','executedQty':'2','avgPrice':'95'},
    {'symbol':'BTC-USDT','orderId':'PARENT','orderID':'OTHER','status':'FILLED'},
    {'symbol':'BTC-USDT','orderId':1234567890123456789.0,'triggerOrderId':'PARENT','status':'FILLED'},
])
def test_order_lookup_refuses_unproved_identity(monkeypatch,raw):
    assert _order(monkeypatch,raw)['status']=='error'


def test_client_lookup_requires_explicit_matching_client(monkeypatch):
    base={'symbol':'BTC-USDT','orderId':'O1','status':'FILLED','executedQty':'1','avgPrice':'95'}
    assert _order(monkeypatch,base,oid=None,cid='C1')['status']=='error'
    assert _order(monkeypatch,{**base,'clientOrderId':'C2'},oid=None,cid='C1')['status']=='error'
    assert _order(monkeypatch,{**base,'clientOrderId':'c1'},oid=None,cid='C1')['status']=='ok'


GOOD={'symbol':'BTC-USDT','orderId':'SL-1','type':'STOP_MARKET','side':'SELL','positionSide':'LONG','stopPrice':'95','origQty':'2','workingType':'MARK_PRICE'}

@pytest.mark.parametrize('change',[
    {'side':'BUY'}, {'side':''}, {'positionSide':'BOTH'}, {'origQty':'-2'},
    {'origQty':'2','quantity':'3'}, {'stopPrice':'0'}, {'workingType':'CONTRACT_PRICE'},
    {'workingType':''}, {'orderId':'','clientOrderId':'C'},
])
def test_directional_and_account_protection_never_accept_invalid_matching_row(monkeypatch,change):
    row={**GOOD,**change}
    monkeypatch.setattr(bx,'to_bx_symbol',lambda _: 'BTC-USDT')
    monkeypatch.setattr(bx,'_request',lambda *a,**k: {'code':0,'data':{'orders':[row]}})
    assert bx.get_open_protection_directional('BTC','LONG')['status']=='error'
    assert bx.get_open_orders_snapshot()['status']=='error'
    from run_once import _protection_from_open_orders_snapshot
    assert _protection_from_open_orders_snapshot({'status':'ok','orders':[row]},'BTC-USDT','LONG') is None


def test_valid_long_short_and_tp_default_are_separated(monkeypatch):
    short={**GOOD,'orderId':'SL-S','side':'BUY','positionSide':'SHORT','stopPrice':'105'}
    tp={k:v for k,v in {**GOOD,'orderId':'TP','type':'TAKE_PROFIT_MARKET','stopPrice':'105'}.items() if k!='workingType'}
    monkeypatch.setattr(bx,'to_bx_symbol',lambda _: 'BTC-USDT')
    monkeypatch.setattr(bx,'_request',lambda *a,**k: {'code':0,'data':{'orders':[GOOD,short,tp]}})
    state=bx.get_open_protection_directional('BTC','LONG')
    assert state['status']=='ok'
    assert [r['orderId'] for r in state['sl_orders']]==['SL-1']
    assert [r['orderId'] for r in state['tp_orders']]==['TP']
    assert bx.get_open_orders_snapshot()['status']=='ok'


def test_protection_transport_recovery_refuses_same_client_mismatch_and_duplicate_shape(monkeypatch):
    params={'symbol':'BTC-USDT','positionSide':'LONG','side':'SELL','type':'STOP_MARKET','workingType':'MARK_PRICE','stopPrice':'95','quantity':'2'}
    wrong={**GOOD,'clientOrderId':'C','origQty':'3'}
    monkeypatch.setattr(bx,'get_open_protection_directional',lambda *a,**k: {'status':'ok','sl_orders':[wrong],'tp_orders':[]})
    assert bx._find_open_order_for_post('BTC','LONG',params,'C')==('unknown',None)
    monkeypatch.setattr(bx,'get_open_protection_directional',lambda *a,**k: {'status':'ok','sl_orders':[GOOD,{**GOOD,'orderId':'SL-2'}],'tp_orders':[]})
    assert bx._find_open_order_for_post('BTC','LONG',params)==('unknown',None)


def test_fill_normalizer_preserves_unproved_raw_negative_qty_missing_symbol(monkeypatch):
    row={'tradeId':'T1','orderId':'C1','side':'SELL','positionSide':'LONG','qty':'-2','price':'95','time':1700000000000}
    monkeypatch.setattr(bx,'to_bx_symbol',lambda _: 'BTC-USDT')
    monkeypatch.setattr(bx,'_request',lambda *a,**k: {'code':0,'data':{'fills':[row]}})
    result=bx.get_fill_history('BTC',1699999999000,1700000001000)
    assert result['status']=='ok'
    fill=result['fills'][0]
    assert fill['qty']==-2 and fill['symbol']=='' and fill['evidence_valid'] is False
    assert fill['raw_fill']==row


INCOME={'tranId':'I1','tradeId':'T1','orderId':'O1','symbol':'BTC-USDT','incomeType':'TRADING_FEE','income':'-0.01','asset':'VST','time':1700000000000}

@pytest.mark.parametrize('change',[{'income':'-0.02'}, {'asset':'USDT'}, {'time':1700000000001},
                                  {'incomeType':'REALIZED_PNL'}, {'tradeId':'T2'}, {'orderId':'O2'},
                                  {'income':'-0.0100000000000000000001'}])
def test_income_same_transaction_id_conflicting_evidence_fails_closed(monkeypatch,change):
    monkeypatch.setattr(bx,'to_bx_symbol',lambda _: 'BTC-USDT')
    monkeypatch.setattr(bx,'_request',lambda *a,**k: {'code':0,'data':[INCOME,{**INCOME,**change}]})
    result=bx.get_income_history('BTC',1699999999000,1700000001000)
    assert result['status']=='error' and result['complete'] is False
    assert result['error']=='income_history_conflicting_duplicate_identity'


def test_income_exact_duplicate_is_deduplicated_but_missing_id_is_not_proof(monkeypatch):
    monkeypatch.setattr(bx,'to_bx_symbol',lambda _: 'BTC-USDT')
    monkeypatch.setattr(bx,'_request',lambda *a,**k: {'code':0,'data':[INCOME,dict(INCOME)]})
    result=bx.get_income_history('BTC',1699999999000,1700000001000)
    assert result['status']=='ok' and len(result['records'])==1
    monkeypatch.setattr(bx,'_request',lambda *a,**k: {'code':0,'data':[{k:v for k,v in INCOME.items() if k!='tranId'}]})
    result=bx.get_income_history('BTC',1699999999000,1700000001000)
    assert result['status']=='error' and result['complete'] is False
    assert result['error']=='income_history_record_missing_identity'
