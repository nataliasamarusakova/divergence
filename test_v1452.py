from unittest.mock import Mock
import pytest
import run_once as ro
from event_engine import bingx as bx


@pytest.mark.parametrize("response", [
    {"code": False, "data": []},
    {"code": 0, "data": [{"symbol":"BTC-USDT", "positionSide":"SHORT","positionAmt":False}]},
    {"code": 0, "data": [{"symbol":"ETH-USDT", "positionSide":"SHORT","positionAmt":"1"}]},
])
def test_bad_directional_snapshot(monkeypatch,response):
    monkeypatch.setattr(bx,"to_bx_symbol",lambda _: "BTC-USDT")
    monkeypatch.setattr(bx,"_request",Mock(return_value=response))
    assert bx.get_position_directional("BTC","SHORT")["status"]=="error"


@pytest.mark.parametrize("response", [
    {"code":False,"data":[]},
    {"code":0,"data":[{"symbol":"TEST-USDT","positionAmt":False}]}
])
def test_bad_portfolio_snapshot(monkeypatch,response):
    monkeypatch.setattr(bx,"_request",Mock(return_value=response))
    with pytest.raises(RuntimeError):
        bx.get_positions()


@pytest.mark.parametrize("limit",[float("inf"),float("nan"),-1])
def test_bad_limit(limit):
    assert ro._trigger_freshness_status({"trigger_bar_close_ts":100},100,limit)[0]=="TRIGGER_LIMIT_INVALID"


@pytest.mark.parametrize("attempts",[0,1])
def test_expired_after_leverage_or_zero_fill(monkeypatch,attempts):
    monkeypatch.setattr(bx,"REQUIRE_MULTI_TP",False)
    for name,value in dict(to_bx_symbol="TEST-USDT",get_contract={"quantityPrecision":3,
            "tradeMinQuantity":"0.001","maxLongLeverage":10},contract_exists=True,
            has_open_position=False,_current_close_price=100.,_set_leverage=True,
            _resolve_submitted_market_entry_order={"resolution":"retryable_zero_fill"}).items():
        monkeypatch.setattr(bx,name,Mock(return_value=value))
    post=Mock(return_value={"code":0,"data":{"order":{"orderId":"ABC"}}})
    monkeypatch.setattr(bx,"_request",post)
    token=bx.entry_guard.set(lambda: "TRIGGER_STALE" if post.call_count>=attempts else None)
    try:
        result=bx.open_market("TEST","LONG",100.,"TR-CHECK")
        assert result["local_trigger_status"]=="TRIGGER_STALE"
        assert post.call_count==attempts
    finally:
        bx.entry_guard.reset(token)


def test_http_boundary_and_exit(monkeypatch):
    monkeypatch.setattr(bx,"API_KEY","dummy")
    monkeypatch.setattr(bx,"SECRET_KEY","dummy")
    sent=Mock(side_effect=AssertionError("reached transport"))
    monkeypatch.setattr(bx.FAST_SESSION,"request",sent)
    token=bx.entry_guard.set(lambda: "TRIGGER_STALE")
    try:
        assert bx._request("POST",bx.ORDER_PATH,{"type":"MARKET"})["msg"]=="TRIGGER_STALE"
        sent.assert_not_called()
        try:
            bx._request("POST",bx.ORDER_PATH,{"type":"MARKET","reduceOnly":True})
        except AssertionError as exc:
            assert "reached transport" in str(exc)
        sent.assert_called_once()
    finally:
        bx.entry_guard.reset(token)


@pytest.mark.parametrize("code,sym,oid,parent,expected",[
    (False,"BTC-USDT","1",None,"error"), (0.25,"BTC-USDT","1",None,"error"),
    (0,"ETH-USDT","1",None,"error"), (0,"BTC-USDT","2",None,"error"),
    (0,"BTC-USDT","2","1","ok"), ("0","BTC-USDT",1,None,"ok")])
def test_query_identity(monkeypatch,code,sym,oid,parent,expected):
    monkeypatch.setattr(bx,"to_bx_symbol",lambda _: "BTC-USDT")
    order=dict(orderId=oid,triggerOrderId=parent,symbol=sym,status="FILLED",executedQty="1")
    monkeypatch.setattr(bx,"_request",Mock(return_value=dict(code=code,data=order)))
    assert bx.get_order("BTC","1")["status"]==expected


@pytest.mark.parametrize("client,expected",[("xyz","error"),("abc","ok")])
def test_client_lookup(monkeypatch,client,expected):
    monkeypatch.setattr(bx,"to_bx_symbol",lambda _: "BTC-USDT")
    monkeypatch.setattr(bx,"_request",Mock(return_value=dict(code=0,data=dict(clientOrderID=client,orderId="O-CLIENT",symbol="BTC-USDT",status="NEW"))))
    assert bx.get_order_by_client_order_id("BTC","ABC")["status"]==expected
