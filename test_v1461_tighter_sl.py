"""v14.61 reconciliation must not widen or discard exchange-visible tighter stops."""
import pytest


class _ReachedRepair(Exception):
    pass


def _scenario(monkeypatch, direction, live_stop, *, fresh_stop=None):
    import run_once as ro

    symbol = "RACE-USDT"
    avg = qty = 100.0
    side = "SELL" if direction == "LONG" else "BUY"
    position = {"symbol": symbol, "positionSide": direction, "positionAmt": "100", "avgPrice": "100", "entryPrice": "100"}
    def sl(price):
        return {"symbol": symbol, "positionSide": direction, "type": "STOP_MARKET", "side": side,
                "orderId": "SL1", "stopPrice": str(price), "origQty": "100", "workingType": "MARK_PRICE"}
    tp2 = {"symbol": symbol, "positionSide": direction, "type": "TAKE_PROFIT_MARKET", "side": side,
           "orderId": "TP2", "stopPrice": "106" if direction == "LONG" else "94", "origQty": "75"}
    default_stop = 93.0 if direction == "LONG" else 107.0
    trade = {
        "event_id": "EVT_RACE", "symbol": "RACE", "direction": direction, "closed": False,
        "entry_price": avg, "initial_qty": qty, "remaining_qty": qty, "planned_risk_pct": 7.0,
        "tp_orders": [{"leg": "tp1", "order_id": "TP1-OLD", "qty": 25.0},
                      {"leg": "tp2", "order_id": "TP2", "qty": 75.0}],
        "sl_order": {"order_id": "SL1", "stop_price": default_stop},
        "hit_legs": [], "tp_filled_qty": {}, "be_activated": False,
        "effective_tp_levels": [{"leg": "tp1", "pnl_pct": 3.5, "close_fraction": .25},
                                {"leg": "tp2", "pnl_pct": 6.0, "close_fraction": .75}],
    }
    repaired = []
    actions = []
    def capture_repair(**kwargs):
        repaired.append(kwargs)
        # Stop exactly at the mutation boundary, no simulated or real post.
        raise _ReachedRepair()
    monkeypatch.setattr(ro, "get_positions", lambda **kw: [dict(position)])
    monkeypatch.setattr(ro, "get_position_directional", lambda *a, **k: {"status": "found", **position})
    monkeypatch.setattr(ro, "get_open_orders_snapshot", lambda **k: {"status": "ok", "orders": [sl(live_stop), tp2]})
    monkeypatch.setattr(ro, "get_open_protection_directional", lambda *a, **k: {"status": "ok", "sl_orders": [sl(live_stop)], "tp_orders": [tp2]})
    monkeypatch.setattr(ro, "_load_active_trades", lambda: {"EVT_RACE": trade})
    monkeypatch.setattr(ro, "_find_active_trade_for_position", lambda *a, **k: trade)
    monkeypatch.setattr(ro, "_tp_orders_to_tracker", lambda *a, **k: [{"leg": "tp2"}])
    monkeypatch.setattr(ro, "get_order", lambda *a, **k: {"status": "ok", "order_status": "CANCELED", "executed_qty": 0.0, "orig_qty": 25.0})
    monkeypatch.setattr(ro, "ensure_directional_protection", capture_repair)
    monkeypatch.setattr(ro, "emergency_close_position", lambda *a, **k: pytest.fail("must not market-close a tighter protected position"))
    monkeypatch.setattr(ro, "record_action", lambda row: actions.append(row))
    monkeypatch.setattr(ro, "update_active_trade_protection", lambda **k: True)
    if fresh_stop is not None:
        monkeypatch.setattr(ro, "_stable_live_protection_audit", lambda *a, **k: {
            "status": "ok", "live_qty": qty, "avg_price": avg,
            "protection": {"status": "ok", "sl_orders": [sl(fresh_stop)], "tp_orders": [tp2]},
            "sl_valid": False,
        })
    try:
        result = ro.reconcile_all_open_positions()
    except _ReachedRepair:
        result = None
    return repaired, actions, result


@pytest.mark.parametrize("direction,stop", [("LONG",96.0),("SHORT",104.0)])
def test_repair_keeps_existing_tighter_stop(monkeypatch, direction, stop):
    repaired, _, result = _scenario(monkeypatch, direction, stop)
    assert result is None and len(repaired) == 1
    assert repaired[0]["stop_loss_price"] == stop


@pytest.mark.parametrize("direction,stop", [("LONG",105.0),("SHORT",95.0)])
def test_existing_profit_stop_outside_band_is_deferred(monkeypatch, direction, stop):
    repaired, actions, result = _scenario(monkeypatch, direction, stop)
    assert not repaired and result["complete"] is False
    assert any(x.get("reason") == "EXISTING_PROFIT_STOP_OUTSIDE_SUPPORTED_BE_BAND" for x in actions)


@pytest.mark.parametrize("direction,start,fresh", [("LONG",96.0,98.0),("SHORT",104.0,102.0)])
def test_fresh_tighter_stop_before_repair_defers(monkeypatch, direction, start, fresh):
    repaired, actions, result = _scenario(monkeypatch, direction, start, fresh_stop=fresh)
    assert not repaired and result["complete"] is False
    assert any(x.get("reason") == "EXISTING_TIGHTER_STOP_CHANGED_BEFORE_REPAIR" for x in actions)
