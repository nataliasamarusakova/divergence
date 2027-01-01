"""Offline regression for the explicitly opt-in 1H VST supply guard."""
from unittest.mock import Mock
import pytest
import run_once as ro
from event_engine import bingx as bx


def snapshot(lower=107., *, active=True):
    return dict(timeframe="4h", latest_closed_timestamp=(
        int(ro.time.time() * 1000) // ro.SR_INTERVAL_MS - 1) * ro.SR_INTERVAL_MS,
        active_zones=[dict(kind="H", bottom=lower, top=lower+2,
                           center=lower+1)] if active else [])


@pytest.fixture
def entry(monkeypatch):
    monkeypatch.setenv("VST_SHORT_1H_SUPPLY_GUARD", "true")
    attrs = dict(EXECUTION_MODE="vst", EXECUTION_ENABLED=False,
                 _ENTRY_EXECUTION_SAFETY_LATCH_REASON="",
                 AJAY_SR_ROOM_ENABLED=False, AJAY_SR_ROOM_MODE="off",
                 AJAY_SR_REQUIRE_DATA=False, SR_4H_DIRECTIONAL_GATE_ENABLED=False,
                 CROSS_EXCHANGE_PRICE_GUARD_ENABLED=False,
                 REQUIRE_MULTI_TP=True, REQUIRE_TRIGGER=False,
                 _pending_protection_cleanup_for=Mock(return_value=None),
                 _current_close_price=Mock(return_value=100.),
                 get_cached_sr_snapshot=Mock(side_effect=lambda _: snapshot()),
                 preflight_market_entry=Mock(return_value=dict(status="ok")),
                 record_action=Mock(), to_bx_symbol=lambda s:s+"-USDT")
    for k,v in attrs.items(): monkeypatch.setattr(ro,k,v)
    monkeypatch.setattr(ro, "_trigger_freshness_status", Mock(return_value=(None,0.)))
    monkeypatch.setattr(bx,"API_KEY","dummy")
    monkeypatch.setattr(bx,"SECRET_KEY","dummy")
    transport = Mock(side_effect=AssertionError("Reached transport; no actual request"))
    monkeypatch.setattr(bx.FAST_SESSION,"request",transport)
    # Exact HTTP guard in production adapter; the surrounding order lifecycle
    # is intentionally mocked to terminate at transport without sending orders.
    def mocked_open(*args, **kwargs):
        response = bx._request("POST",bx.ORDER_PATH,{"type":"MARKET","symbol":"TEST-USDT"})
        return dict(status="error",error=response["msg"],local_trigger_status=response["msg"])
    monkeypatch.setattr(ro,"open_market",Mock(side_effect=mocked_open))
    return transport


def execute(tf="1h", side="SHORT"):
    return ro.execute_new_position("TEST",side,100.,dict(
        event_timeframe=tf,event_type="DONCHIAN_RETEST_BREAKOUT",signal_price=100.,
        entry_reference=100.,risk_pct=7.,invalidation_price=107. if side=="SHORT" else 93.,
        trigger={"trigger_price":100.}),"EVT_FROZEN_SUPPLY")


@pytest.mark.parametrize("mode",["vst","test","demo","simulated"])
def test_alias_guard_even_when_old_room_off(monkeypatch,entry,mode):
    monkeypatch.setattr(ro,"EXECUTION_MODE",mode)
    ro.get_cached_sr_snapshot.side_effect=lambda _:snapshot(114.)
    result=execute()
    assert result["error"]=="VST_SHORT_1H_SUPPLY_1_TO_3R"
    ro.open_market.assert_not_called()
    entry.assert_not_called()


def test_submit_boundary_price_recheck(entry):
    ro._current_close_price.side_effect=[100.,99.9]
    result=execute()
    assert result["status"]=="SR_ROOM_REJECTED"
    assert result["error"]=="VST_SHORT_1H_SUPPLY_1_TO_3R"
    assert 1 < result["sr_room"]["supporting_zone_distance_r"] < 3
    assert ro.preflight_market_entry.call_count==1
    assert ro.open_market.call_count==1
    entry.assert_not_called()
    assert bx.entry_guard.get() is None


@pytest.mark.parametrize("bad",[None,0.,float("nan"),float("inf"),True])
def test_bad_final_quote(entry,bad):
    ro._current_close_price.side_effect=[100.,bad]
    assert execute()["status"]=="SR_DATA_UNAVAILABLE"
    entry.assert_not_called()


@pytest.mark.parametrize("bad",[None,{},dict(timeframe="4h",latest_closed_timestamp=1,active_zones=[]),
    RuntimeError("offline SR failure")])
def test_initial_snapshot_unavailable(entry,bad):
    ro.get_cached_sr_snapshot.side_effect=[bad]
    assert execute()["status"] in {"SR_DATA_UNAVAILABLE","SR_EVALUATION_FAILED"}
    ro.open_market.assert_not_called()
    entry.assert_not_called()


def test_final_snapshot_invalid(entry):
    ro.get_cached_sr_snapshot.side_effect=[snapshot(),None]
    assert execute()["status"]=="SR_DATA_UNAVAILABLE"
    entry.assert_not_called()


def test_last_boundary_uses_new_zone_even_price_unchanged(entry):
    ro.get_cached_sr_snapshot.side_effect=[snapshot(),snapshot(114.)]
    assert execute()["error"]=="VST_SHORT_1H_SUPPLY_1_TO_3R"
    entry.assert_not_called()


@pytest.mark.parametrize("tf,side,flag,mode",[
    ("1h","LONG","true","vst"),("4h","SHORT","true","vst"),
    ("1h","SHORT","false","vst"),("1h","SHORT","true","live")])
def test_nonoptin_isolated(monkeypatch,entry,tf,side,flag,mode):
    monkeypatch.setenv("VST_SHORT_1H_SUPPLY_GUARD",flag)
    monkeypatch.setattr(ro,"EXECUTION_MODE",mode)
    result=execute(tf,side)
    assert result["status"]=="AssertionError"
    ro.get_cached_sr_snapshot.assert_not_called()
    entry.assert_called_once()
    assert bx.entry_guard.get() is None


@pytest.mark.parametrize("lower",[107.,121.01])
def test_allowed_boundaries(entry,lower):
    ro.get_cached_sr_snapshot.side_effect=lambda _:snapshot(lower)
    assert execute()["status"]=="AssertionError"
    entry.assert_called_once()


def test_valid_no_active_zone_allowed(entry):
    ro.get_cached_sr_snapshot.side_effect=lambda _:snapshot(active=False)
    assert execute()["status"]=="AssertionError"
    entry.assert_called_once()


def test_trigger_checked_after_fresh_reads(entry):
    # Pre-order, before callback, then after a snapshot and quote.
    ro._trigger_freshness_status.side_effect=[(None,0.),(None,0.),("TRIGGER_STALE",16.)]
    assert execute()["status"]=="TRIGGER_STALE"
    entry.assert_not_called()


@pytest.mark.parametrize("extra",[
    dict(current_position_qty=1.5),
    dict(position_state_last_error="tp_quantity_or_position_evidence_conflict"),
    dict(current_position_qty=1.5,position_gone_confirmation={"status":"CONFIRMED"}),
    dict(position_state_last_error="tp_quantity_or_position_evidence_conflict",
         position_gone_confirmation={"status":"CONFIRMED"})])
def test_empty_position_snapshot_conflicts_with_unresolved_tp(monkeypatch,extra):
    local=dict(remaining_qty=0.,closed=False,symbol="TEST",direction="SHORT",**extra)
    assert ro._local_trade_conflicts_with_empty_position_snapshot(local)
    reads=Mock(return_value=[])
    monkeypatch.setattr(ro,"get_positions",reads)
    monkeypatch.setattr(ro,"_load_active_trades",Mock(return_value={"EVT":local}))
    monkeypatch.setattr(ro.time,"sleep",Mock())
    inspect=Mock(side_effect=AssertionError("must not inspect or repair"))
    monkeypatch.setattr(ro,"get_open_orders_snapshot",inspect)
    result=ro.reconcile_all_open_positions()
    assert result["status"]=="unknown"
    assert ro._reconciliation_blocks_new_entries(result)
    assert reads.call_count==3
    inspect.assert_not_called()


def test_genuinely_flat_or_cleanup_not_conflict():
    assert not ro._local_trade_conflicts_with_empty_position_snapshot(dict(remaining_qty=1.,
        current_position_qty=0.,position_gone_confirmation={"status":"CONFIRMED"}))
    assert not ro._local_trade_conflicts_with_empty_position_snapshot(dict(remaining_qty=0.))
    assert not ro._local_trade_conflicts_with_empty_position_snapshot(dict(current_position_qty=1.,
        close_cleanup_pending=True))


def test_optin_sr_failure_retry_history_loaded(monkeypatch,entry):
    assert ro._should_load_sr_data_failure_counts()
    monkeypatch.delenv("VST_SHORT_1H_SUPPLY_GUARD")
    assert not ro._should_load_sr_data_failure_counts()
