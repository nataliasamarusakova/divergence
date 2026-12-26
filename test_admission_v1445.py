"""Offline v14.45 policy and execution regression tests."""
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import run_once as ro
from event_engine.admission import evaluate_entry, finite_number


def setup(ls=1.5, oi=1.0, delay=15, volume=1.5, kind="CRT_BEARISH"):
    return {"event_type":kind, "signal_price":100., "risk_pct":7.,
            "entry_context":{"ls_accounts":ls,"oi_chg4h_pct":oi},
            "trigger":{"trigger_delay_min":delay, "volume_ratio":volume,"trigger_price":100.}}


@pytest.mark.parametrize("ls,oi,delay,vol,reason", [
    (1.32,1.56,15,1.9175,"C1_AND_C6"),(2.045,-1,30,2,"C1_ONLY"),
    (1.31,1.57,15,1.9175,"C6_ONLY"), (2.046,0,15.01,1,"NEITHER"),
    (1.3,1,15,1.91751,"NEITHER"),(1.33,1.5601,0,1,"NEITHER"),
    (None,None,15,1.1,"C6_ONLY"),(1.4,1,None,None,"C1_ONLY"),
    (1.5,float("-inf"),15,0,"INPUT_UNKNOWN"), (None,None,None,None,"INPUT_UNKNOWN"),
    (1.5,-101,-5,1.5,"NEITHER"), (1.54,-1.01,15,1.734,"C1_AND_C6"),
    (1.38,1.67,45,2.420,"NEITHER"),(1.04,.77,30,1.849,"NEITHER")
])
def test_or(ls,oi,delay,vol,reason):
    out=evaluate_entry("SHORT",setup(ls,oi,delay,vol))
    assert out["reason"]==reason
    assert out["allowed"] == reason.startswith("C")


@pytest.mark.parametrize("kind", ["BREAKER_BLOCK_BEARISH","CRT_BEARISH","SFP_BEARISH",
    "LIQUIDITY_SWEEP_RECLAIM","HARMONIC_SHARK_SHORT","HIDDEN_BEARISH_MACD","REGULAR_BEARISH_BINGX_CVD"])
def test_long_bypasses_policy(kind):
    assert evaluate_entry("SHORT",setup(kind=kind))["allowed"]
    assert evaluate_entry("LONG",setup(None,None,None,None,kind))["reason"] == "NOT_APPLICABLE"


@pytest.mark.parametrize("kind", [None,"", "CRT_BULLISH","HARMONIC_CYPHER_LONG",
    "REGULAR_BULLISH_MACD","DONCHIAN_RETEST_BREAKOUT","MITIGATION_BLOCK_BEARISH",
    "MA_COMPRESSION_BREAKOUT","RECONCILED_POSITION","ORDER_BLOCK_BEARISH"])
def test_other_engines_bypass_policy(kind):
    assert evaluate_entry("SHORT",setup(None,None,None,None,kind))["allowed"]


@pytest.mark.parametrize("val",[None, True, float("nan"), "Inf", "-Infinity",{}, "bad", 10**400])
def test_bad_input(val):
    assert finite_number(val) is None
    ctx=ro._entry_context(SimpleNamespace(oi_chg24_pct=val,oi_chg4h_pct=val),{}, {})
    assert ctx["oi_chg24_status"]=="UNKNOWN" and ctx["oi_chg4h_pct"] is None


@pytest.mark.parametrize("step,expected", [(-.1,"BEAR"),(.1,"BULL"),(0,"TRANSITION")])
def test_guard_without_full_filter(step,expected,monkeypatch):
    monkeypatch.setattr(ro,"_fetch_market_klines_scan",lambda *a:pytest.fail("unexpected fetch"))
    bars=[dict(close_time=1700000000000+14400000*i,close=100+step*i,
               open=100+step*i,high=101+step*i,low=99+step*i,volume=100) for i in range(400)]
    snap=ro._guard_4h_snapshot("TEST","SHORT","CRT_BEARISH",bars[-1]["close_time"],
                               {("TEST","4h"):bars},{})
    assert snap["trend_4h"]==expected
    assert bool(ro._trend_4h_mismatch_block_reason("SHORT",snap)) == (expected=="BULL")


def test_guard_missing_bars(monkeypatch):
    monkeypatch.setattr(ro,"_fetch_market_klines_scan",lambda *a:[])
    snap=ro._guard_4h_snapshot("TEST","SHORT","CRT_BEARISH",1700000000000,{}, {})
    assert ro._trend_4h_mismatch_block_reason("SHORT",snap)=="TREND_4H_UNKNOWN"


def test_recheck_before_exchange(monkeypatch):
    monkeypatch.setattr(ro,"EXECUTION_ENABLED",True)
    monkeypatch.setattr(ro,"_ENTRY_EXECUTION_SAFETY_LATCH_REASON",None)
    monkeypatch.setattr(ro,"open_market",lambda *a:pytest.fail("order placed"))
    for d,s in [("INVALID",setup()),("SHORT",setup(1,2,30,3))]:
        assert ro.execute_new_position("TEST",d,100,s,"EVT_1")["status"]=="ENTRY_POLICY_REJECTED"


@pytest.mark.parametrize("bad_position",[None, "malformed", {"status":"found","avgPrice":"nan","positionAmt":"1"}])
def test_unconfirmed_rollback_and_unwritable_quarantine(monkeypatch,bad_position):
    monkeypatch.setattr(ro,"EXECUTION_ENABLED",True)
    monkeypatch.setattr(ro,"_ENTRY_EXECUTION_SAFETY_LATCH_REASON",None)
    monkeypatch.setattr(ro,"_pending_protection_cleanup_for",lambda *a:None)
    for k in ["CROSS_EXCHANGE_PRICE_GUARD_ENABLED","SR_4H_DIRECTIONAL_GATE_ENABLED","AJAY_SR_ROOM_ENABLED"]:
        monkeypatch.setattr(ro,k,False)
    monkeypatch.setattr(ro,"_current_close_price",lambda *a:100.)
    monkeypatch.setattr(ro,"get_futures_current_price",lambda *a,**kw:100.)
    order=Mock(return_value={"status":"opened","order_id":"test"})
    monkeypatch.setattr(ro,"open_market",order)
    monkeypatch.setattr(ro,"wait_for_position_fill_directional",Mock(return_value=bad_position))
    monkeypatch.setattr(ro,"emergency_close_position",Mock(return_value={"status":"unknown"}))
    monkeypatch.setattr(ro,"_finalize_rollback_protection_cleanup",Mock(return_value={}))
    monkeypatch.setattr(ro,"queue_entry_order_resolution_pending",Mock(side_effect=OSError("read-only")))
    first=ro.execute_new_position("TEST","SHORT",100,setup(),"EVT_TEST")
    assert first["status"]=="opened_rollback_unconfirmed"
    assert ro._ENTRY_EXECUTION_SAFETY_LATCH_REASON
    assert ro.execute_new_position("OTHER","SHORT",100,setup(),"EVT_2")["status"]=="ENTRY_SAFETY_LATCH_ACTIVE"
    order.assert_called_once()


def test_confirmed_net_only():
    from event_engine.policy_results import summarize, CONFIRMED
    rec = dict(record_type="TRADE_CLOSE",setup={"admission":evaluate_entry("SHORT",setup())},
               trade_id="a",closed_ts=1,net_pnl_usdt=3.0,pnl_costs_status=CONFIRMED)
    result = summarize([rec, dict(rec,trade_id="b",net_pnl_usdt=None),
                        dict(rec,trade_id="c",pnl_costs_status="PENDING"),
                        dict(rec,trade_id="d",net_pnl_usdt=-.5),
                        dict(rec,trade_id="e",setup={})])["C1_AND_C6"]
    assert result==dict(closed=4,verified=2,unverified=2,wins=1,net=2.5)
    with pytest.raises(ValueError):
        summarize([rec,rec])

@pytest.mark.parametrize('bad',[float('inf'),float('-inf'),float('nan'),0,-1])
def test_invalid_latest_4h_bar(bad):
    import pandas as pd
    from event_engine.trend_filter import evaluate_trend_filter
    times=[1700000000000+14400000*i for i in range(401)]
    frame=pd.DataFrame({'close_time':times,'close':[100+i*.1 for i in range(400)]+[bad]})
    result=evaluate_trend_filter(symbol='TEST',direction='LONG',event_type='CRT_BULLISH',df_1h=None,df_4h=frame,btc_1h_df=None,decision_ts_ms=times[-1])
    assert result['trend_4h']=='UNKNOWN'
    assert result['trend_reject_reason']=='TREND_4H_UNKNOWN'


def test_policy_duplicate_close_changed_timestamp():
    from event_engine.policy_results import summarize, CONFIRMED
    rec = dict(record_type="TRADE_CLOSE", setup={"admission":evaluate_entry("SHORT",setup())},
               trade_id="a", event_id="evt", closed_ts=1, net_pnl_usdt=3.0, pnl_costs_status=CONFIRMED)
    for duplicate in (dict(rec, closed_ts=2), dict(rec, trade_id="b"), dict(rec, event_id="other")):
        with pytest.raises(ValueError, match="Duplicate"):
            summarize([rec, duplicate])
    with pytest.raises(ValueError, match="Missing"):
        summarize([dict(rec, trade_id=None, event_id=None)])
