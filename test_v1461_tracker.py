"""Reproduce the v14.59/60 contradictory quantity and BE-race cases."""
import json
import time

import pytest

from event_engine import tracker as t


def _setup(monkeypatch, tmp_path, orders, actual, *, be=True, initial=10):
    monkeypatch.setattr(t, "ACTIVE_TRADES_PATH", tmp_path / "active.json")
    monkeypatch.setattr(t, "TRADES_PATH", tmp_path / "trades.jsonl")
    monkeypatch.setattr(t, "NOTIFICATIONS_PATH", tmp_path / "notify.json")
    for name in ("_recover_data_error_trade_closes", "_recover_trade_cashflows",
                 "_retry_pending_notifications", "resolve_entry_order_pending",
                 "_notify_position_state_unknown", "_queue_notification"):
        monkeypatch.setattr(t, name, lambda *a, **k: None)
    monkeypatch.setattr(t, "_load_notifications", lambda: {})
    monkeypatch.setattr(t, "get_contract", lambda *a, **k: {"quantityPrecision": 3})
    monkeypatch.setattr(t, "get_live_price", lambda *a, **k: 106)
    monkeypatch.setattr(t, "fetch_klines", lambda *a, **k: [])
    monkeypatch.setattr(t, "_get_filled_sl_from_trade", lambda *a, **k: (None, None))
    monkeypatch.setattr(t, "EARLY_LOSS_CUT_ENABLED", False)
    monkeypatch.setattr(t, "BE_AFTER_LEG", "tp1")
    cleanup = []
    monkeypatch.setattr(t, "_cleanup_closed_trade_protection",
                        lambda *a, **k: cleanup.append(True) or (False, "position live"))
    def pos(*a, **k):
        return {"status": "found", "positionAmt": str(actual), "avgPrice": "100"} if actual else {"status":"not_found"}
    monkeypatch.setattr(t, "get_position_directional", pos)
    lookup = {f"TP{i}": {"status":"ok", "order_status":"FILLED", "executed_qty": e,
                        "orig_qty": orig, "avg_price":105+i,
                        "raw_order":{"executedQty":str(e)}}
              for i, (orig, e) in enumerate(orders, 1)}
    monkeypatch.setattr(t, "get_order", lambda s, i, **k: lookup.get(i, {"status":"ok","order_status":"NEW","executed_qty":0}))
    be_calls = []
    monkeypatch.setattr(t, "_move_sl_to_break_even", lambda *a, **k: be_calls.append(k) or {"status":"created","order_id":"NEW_BE","stop_price":100})
    record = {"trade_id":"TR_TEST", "event_id":"EVT_TEST", "symbol":"TEST",
              "direction":"LONG", "entry_price":100, "initial_qty":initial,
              "remaining_qty":initial, "entry_ts":int(time.time()*1000)-60000,
              "hit_legs":[], "be_activated":be,
              "sl_order":{"order_id":"OLD_SL","stop_price":93},
              "tp_orders":[{"leg":f"tp{i}","order_id":f"TP{i}","qty":orig}
                            for i,(orig,e) in enumerate(orders,1)],
              "closed":False,"tp_fill_ledger_schema_version":1}
    t.ACTIVE_TRADES_PATH.write_text(json.dumps({"EVT_TEST":record}))
    return be_calls, cleanup


def _active():
    return json.loads(t.ACTIVE_TRADES_PATH.read_text())["EVT_TEST"]


def test_tp_full_never_finalizes_positive_exchange_position(monkeypatch, tmp_path):
    _, cleanup = _setup(monkeypatch, tmp_path, [(5,5),(5,5)], 2)
    t.update_active_trades()
    state = _active()
    assert state["current_position_qty"] == 2
    assert state["remaining_qty"] == 0
    assert not state["closed"] and not state.get("close_cleanup_pending")
    assert state["position_state_alert_pending"]
    assert not t.TRADES_PATH.exists() and not cleanup
    # Second scan sees actual flat; the exact TP evidence may then close.
    monkeypatch.setattr(t, "get_position_directional", lambda *a, **k: {"status":"not_found"})
    t.update_active_trades()
    rows = [json.loads(line) for line in t.TRADES_PATH.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["exit_reason"] == "TAKE_PROFIT_FULL"


def test_partial_filled_does_not_activate_be(monkeypatch, tmp_path):
    be, _ = _setup(monkeypatch, tmp_path, [(5,2)], 8, be=False)
    t.update_active_trades()
    state = _active()
    assert state["remaining_qty"] == 8
    assert state["realized_pnl_qty"] == 2
    assert not state["hit_legs"] and not be
    assert not state["be_activated"]


def test_overbooking_cannot_create_close_or_inflate_realized_qty(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, [(6,6),(6,6)], 2)
    t.update_active_trades()
    state = _active()
    assert state["realized_pnl_qty"] == 6 and state["remaining_qty"] == 4
    assert state["position_state_alert_pending"] and not state["closed"]
    assert not t.TRADES_PATH.exists()


def test_full_tp_conflicting_with_positive_sl_execution_stays_pending(monkeypatch, tmp_path):
    _, cleanup = _setup(monkeypatch, tmp_path, [(5,5),(5,5)], 0)
    monkeypatch.setattr(t, "_get_filled_sl_from_trade", lambda *a, **k: (93, "OLD_SL"))
    t.update_active_trades()
    state = _active()
    assert state["realized_pnl_qty"] == 10 and state["remaining_qty"] == 0
    assert state["position_state_last_error"] == "tp_full_conflicts_with_other_exit_execution"
    assert not state["closed"] and not state.get("close_cleanup_pending")
    assert not t.TRADES_PATH.exists() and not cleanup


def test_large_position_real_quantity_is_not_rounding_dust(monkeypatch, tmp_path):
    be, _ = _setup(monkeypatch, tmp_path, [(1_000_000_000,999_999_995)], 5,
                   be=False, initial=1_000_000_000)
    t.update_active_trades()
    state = _active()
    assert state["remaining_qty"] == 5
    assert state["realized_pnl_qty"] == 999_999_995
    assert not state["hit_legs"] and not be


@pytest.mark.parametrize("new_qty,status", [(0,"not_found"),(2,"found"),(0,"error")])
def test_be_refreshes_position_after_cancel(monkeypatch, new_qty, status):
    live = {"qty":5, "status":"found", "orders":[{"orderId":"OLD","stopPrice":"93","origQty":"5"}]}
    monkeypatch.setattr(t, "get_contract", lambda *a, **k: {"quantityPrecision":3,"pricePrecision":2})
    monkeypatch.setattr(t, "to_bx_symbol", lambda s:"TEST-USDT")
    monkeypatch.setattr(t, "get_position_directional",
                        lambda *a, **k: {"status":live["status"],"positionAmt":str(live["qty"])})
    monkeypatch.setattr(t, "get_open_protection_directional",
                        lambda *a, **k: {"status":"ok","sl_orders":live["orders"]})
    def cancel(*a, **k):
        live.update(qty=new_qty,status=status,orders=[])
        return True,"verified"
    monkeypatch.setattr(t, "_cancel_old_sl_verified", cancel)
    monkeypatch.setattr(t, "_notify_be_failure", lambda *a, **k: None)
    posts=[]
    def protect(sym,side,p,*a,**k):
        posts.append(float(p["quantity"]))
        live["orders"]=[{"orderId":"NEW","stopPrice":p["stopPrice"],"origQty":p["quantity"]}]
        return {"code":0,"data":{"order":{"orderId":"NEW"}}}
    monkeypatch.setattr(t, "_post_protection_order_verified", protect)
    result=t._move_sl_to_break_even("TEST","LONG",100,5,"OLD","EVT",93)
    if status=="found":
        assert posts==[2] and result["status"]=="created"
    else:
        assert not posts and result["status"]==("position_gone" if status=="not_found" else "error")
