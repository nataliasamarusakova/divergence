"""v14.61 execution/cashflow regression, all simulated reads; no network."""
import json
import pytest
from event_engine import tracker as t

START = 1_700_000_000_000
END = START + 3_600_000

def raw(parent="P", child="C", **changes):
    return dict(dict(triggerOrderId=parent, orderId=child, symbol="BTC-USDT", side="SELL",
                     positionSide="LONG", status="FILLED", executedQty="1"), **changes)

def opened():
    return dict(record_type="TRADE_OPEN",event_id="E",symbol="BTC",direction="LONG",ts=START,
                execution=dict(order_id="E1",actual_qty=1,fill_ts_ms=START),
                protection=dict(tp_orders=[dict(order_id="P")]))

def closed(**changes):
    return dict(dict(record_type="TRADE_CLOSE",event_id="E",symbol="BTC",direction="LONG",
                     closed_ts=END,total_closed_qty=1,exit_order_ids=["P"]), **changes)

def f(order="C", tid="X", **changes):
    entry = order=="E1"
    return dict(dict(order_id=order,trade_id=tid,symbol="BTC-USDT",side="BUY" if entry else "SELL",
                     position_side="LONG",qty=1,price=100 if entry else 99,
                     time=START+1000 if entry else END-1000,realized_pnl=0 if entry else -1,
                     fee=-0.01,fee_asset="VST"), **changes)

def test_exact_parent_child_replaces_parent_not_both():
    assert t._cashflow_order_ids(opened(),closed(sl_order_raw=raw())) == ("E1",{"E1","C"})
    for wrong in [dict(triggerOrderId="OTHER"),dict(symbol="ETH-USDT"),dict(side="BUY"),
                  dict(positionSide="SHORT"),dict(executedQty="-1"),dict(status="NEW")]:
        assert t._cashflow_order_ids(opened(),closed(sl_order_raw=raw(**wrong))) == ("E1",{"E1","P"})

@pytest.mark.parametrize("changes", [dict(qty=-1),dict(side=""),dict(side="BUY"),dict(symbol="ETH-USDT"),
                                    dict(symbol=""),dict(trade_id=""),dict(position_side=""),
                                    dict(evidence_valid=False),dict(qty=.5)])
def test_bad_actual_fills_never_price_or_balance(monkeypatch, changes):
    monkeypatch.setattr(t,"get_fill_history",lambda *a,order_id=None,**k:
                        dict(status="ok",has_more=False,fills=[f("E1","I")] if order_id=="E1" else [f(**changes)]))
    fills,error=t._load_exchange_fill_evidence("BTC","LONG",START,END,"E1",{"E1","C"})
    assert fills is None and error
    assert t._vwap_actual_fill_rows([f(**changes)],"C","LONG",START,END,1,symbol="BTC") is None

def test_conflicting_duplicate_trade_id(monkeypatch):
    monkeypatch.setattr(t,"get_fill_history",lambda *a,order_id=None,**k:
                        dict(status="ok",has_more=False,fills=[f("E1","I")] if order_id=="E1" else [f(),f(time=END-500)]))
    fills,error=t._load_exchange_fill_evidence("BTC","LONG",START,END,"E1",{"E1","C"})
    assert fills is None and "duplicate_fill_id_conflict" in error

def test_duplicate_income_exact_dedup_and_child_query(tmp_path, monkeypatch):
    j=tmp_path/"trades.jsonl"; j.write_text("\n".join(map(json.dumps,[opened(),closed()]))+"\n")
    monkeypatch.setattr(t,"TRADES_PATH",j)
    calls=[]
    def fill_history(*a,order_id=None,**k):
        calls.append(order_id)
        return dict(status="ok",has_more=False,fills=[f("E1","I")] if order_id=="E1" else [f()] if order_id=="C" else [])
    monkeypatch.setattr(t,"get_fill_history",fill_history)
    monkeypatch.setattr(t,"get_order",lambda *a,**k:dict(status="ok",order_id="C",raw_order=raw()))
    income=[
        dict(record_id="R",trade_id="X",income_type="REALIZED_PNL",amount=-1,time=END-1000,symbol="BTC-USDT",asset="VST"),
        dict(record_id="F1",trade_id="I",income_type="TRADING_FEE",amount=-.01,time=START+1000,symbol="BTC-USDT",asset="VST"),
        dict(record_id="F2",trade_id="X",income_type="TRADING_FEE",amount=-.01,time=END-1000,symbol="BTC-USDT",asset="VST")]
    monkeypatch.setattr(t,"_get_income_history_for_symbol",lambda *a,**k:dict(status="ok",complete=True,records=income+[income[1]]))
    assert t._recover_trade_cashflows(now_ms=END+10000)==1
    r=json.loads(j.read_text().splitlines()[-1])
    assert r["net_pnl_usdt"]==pytest.approx(-1.02)
    assert r["cashflow_recovery"]["orders"]==["C","E1"]
    assert calls.count("C")==1

def test_incomplete_closed_qty_no_cashflow(tmp_path,monkeypatch):
    j=tmp_path/"trades.jsonl"; o=opened();o["execution"]["actual_qty"]=2
    j.write_text("\n".join(map(json.dumps,[o,closed(sl_order_raw=raw())]))+"\n")
    monkeypatch.setattr(t,"TRADES_PATH",j)
    monkeypatch.setattr(t,"get_fill_history",lambda *a,order_id=None,**k:
                        dict(status="ok",has_more=False,fills=[f("E1","I")] if order_id=="E1" else [f()]))
    monkeypatch.setattr(t,"_get_income_history_for_symbol",lambda *a,**k:pytest.fail("incomplete fill"))
    assert t._recover_trade_cashflows(now_ms=END+10000)==0
    assert json.loads(j.read_text().splitlines()[-1])["net_pnl_usdt"] is None

def test_late_fee_then_funding_recovery_is_idempotent(tmp_path, monkeypatch):
    j=tmp_path/"trades.jsonl"
    j.write_text("\n".join(map(json.dumps,[opened(),closed(sl_order_raw=raw())]))+"\n")
    monkeypatch.setattr(t,"TRADES_PATH",j)
    monkeypatch.setattr(t,"get_fill_history",lambda *a,order_id=None,**k:
                        dict(status="ok",has_more=False,fills=[f("E1","I")] if order_id=="E1" else [f()]))
    income=[
        dict(record_id="R",trade_id="X",income_type="REALIZED_PNL",amount=-1,time=END-1000,symbol="BTC-USDT",asset="VST"),
        dict(record_id="F1",trade_id="I",income_type="TRADING_FEE",amount=-.01,time=START+1000,symbol="BTC-USDT",asset="VST")]
    calls=[]
    def get_income(*a,**k):
        calls.append(True)
        return dict(status="ok",complete=True,records=list(income))
    monkeypatch.setattr(t,"_get_income_history_for_symbol",get_income)
    first=END+10000
    assert t._recover_trade_cashflows(now_ms=first)==0
    pending=json.loads(j.read_text().splitlines()[-1])
    assert pending["net_pnl_usdt"] is None
    assert pending["cashflow_recovery"]["status"]=="PENDING"
    assert "fee_fill_id_coverage_incomplete" in pending["cashflow_recovery"]["last_error"]
    due=pending["cashflow_recovery"]["next_retry_ts"]
    assert t._recover_trade_cashflows(now_ms=due-1)==0 and len(calls)==1
    income += [
        dict(record_id="F2",trade_id="X",income_type="TRADING_FEE",amount=-.01,time=END-1000,symbol="BTC-USDT",asset="VST"),
        dict(record_id="U1",trade_id="I",income_type="FUNDING_FEE",amount=.03,time=START+100_000,symbol="BTC-USDT",asset="VST")]
    income.append(income[-1]) # duplicate exact funding transaction (not a second payment)
    assert t._recover_trade_cashflows(now_ms=due)==1
    recovered=json.loads(j.read_text().splitlines()[-1])
    assert recovered["net_pnl_usdt"]==pytest.approx(-.99)
    assert recovered["funding_usdt"]==pytest.approx(.03)
    assert recovered["fees_usdt"]==pytest.approx(-.02)
    assert recovered["cashflow_settlement_as_of_ms"]==due
    assert recovered["cashflow_recovery"]["attempts"]==2
    before=j.read_bytes()
    assert t._recover_trade_cashflows(now_ms=due+24*60*60*1000)==0
    assert j.read_bytes()==before and len(calls)==2
