from scripts.export_vst_evidence import export_evidence,VST,normalize_symbol
from types import SimpleNamespace
import pytest

def make():
    calls=[]
    def request(method,path,*a,**kw):
        calls.append((method,path));return {}
    b=SimpleNamespace(BASE_URL=VST,_request=request)
    b.get_positions=lambda **kw: [dict(symbol="MEME-USDT",positionAmt="0"),dict(symbol="OTHER-USDT",positionAmt="9")]
    b.get_fill_history=lambda sym,lo,hi,**kw: dict(status="ok",fills=[dict(symbol=sym,trade_id="1")],has_more=False)
    b.get_income_history=lambda sym,lo,hi,**kw: dict(status="ok",complete=True,records=[dict(symbol=sym,record_id="2")])
    b.get_order=lambda sym,oid,**kw: (b._request("GET","/openApi/swap/v2/trade/order") or dict(status="ok",order_id=oid,apiKey="hidden"))
    return b,calls
def test_evidence_scope_orders_and_no_unrelated_positions():
    b,calls=make()
    q=export_evidence(b,["MEME-USDT"],1000,2000,[("MEME-USDT","42")])
    assert q["positions"]["rows"]==[dict(symbol="MEME-USDT",positionAmt="0")]
    assert q["symbols"]["MEME-USDT"]["fill_pagination_complete"] is True
    assert "apiKey" not in q["orders"][0]["response"]
    assert calls==[("GET","/openApi/swap/v2/trade/order")]
def test_evidence_incomplete_not_zero_and_no_cross_symbol():
    b,_=make()
    b.get_fill_history=lambda *a,**kw: dict(status="ok",has_more=True,fills=[dict(symbol="MEME-USDT",trade_id="1")])
    b.get_income_history=lambda *a,**kw: dict(status="ok",complete=True,records=[dict(symbol="OTHER-USDT",record_id="2")])
    q=export_evidence(b,["MEME-USDT"],1000,2000,[],1)["symbols"]["MEME-USDT"]
    assert q["fill_pagination_complete"] is False
    assert q["income"]["complete"] is False and q["income"]["records"]==[]
def test_export_any_write_is_blocked():
    b,calls=make()
    b.get_order=lambda *a,**kw: b._request("POST","/openApi/swap/v2/trade/order")
    q=export_evidence(b,["MEME-USDT"],1000,2000,[("MEME-USDT","42")])
    assert q["orders"][0]["response"]["status"]=="error" and calls==[]
def test_live_and_scope_guard():
    b,_=make();b.BASE_URL="https://open-api.bingx.com"
    with pytest.raises(ValueError):export_evidence(b,["MEME-USDT"],1000,2000,[])
    b.BASE_URL=VST
    with pytest.raises(ValueError):export_evidence(b,["MEME-USDT"],1000,2000,[("OTHER-USDT","42")])
    with pytest.raises(ValueError): normalize_symbol("bad/x")

def test_dual_exit_pending_cannot_be_interpreted_as_empty_local_state():
    import run_once as ro
    row={"remaining_qty":0,"current_position_qty":0,"closed":False,
         "position_gone_confirmation":{"status":"CONFIRMED"},
         "position_state_last_error":"tp_full_conflicts_with_other_exit_execution"}
    assert ro._local_trade_conflicts_with_empty_position_snapshot(row)

def test_tracker_checks_missing_state_before_any_recovery(monkeypatch,tmp_path):
    from event_engine import tracker
    monkeypatch.setattr(tracker,"ACTIVE_TRADES_PATH",tmp_path/"active_trades.json")
    (tmp_path/"runtime_state_initialized.json").write_text("{}")
    side_effect=[]
    monkeypatch.setattr(tracker,"_recover_data_error_trade_closes",lambda:side_effect.append("recovery"))
    with pytest.raises(tracker.ActiveTradeStateError):tracker.update_active_trades()
    assert not side_effect
