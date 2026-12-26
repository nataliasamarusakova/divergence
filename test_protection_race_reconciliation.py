"""Regression tests for protection races observed in the v13 exchange journal."""
import pytest


def test_missing_tp_that_is_filled_is_deferred_not_recreated(monkeypatch):
    import run_once as ro

    matched_trade = {
        "tp_orders": [
            {"leg": "tp1", "order_id": "TP1-ORIGINAL"},
            {"leg": "tp2", "order_id": "TP2"},
        ],
        "tp_filled_qty": {},
    }
    monkeypatch.setattr(ro, "get_order", lambda symbol, order_id, **kwargs: {
        "status": "ok", "order_id": order_id,
        "order_status": "FILLED", "executed_qty": 2.5,
    })

    result = ro._missing_tp_order_state("PUMP-USDT", matched_trade, {"tp1"})

    assert result["status"] == "fill_pending_tracker"
    assert result["orders"][0]["order_status"] == "FILLED"


def test_missing_tp_is_replaceable_only_after_terminal_zero_fill(monkeypatch):
    import run_once as ro

    matched_trade = {
        "tp_orders": [{"leg": "tp1", "order_id": "TP1-ORIGINAL"}],
        "tp_filled_qty": {},
    }
    monkeypatch.setattr(ro, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "CANCELED", "executed_qty": 0.0,
    })

    result = ro._missing_tp_order_state("PUMP-USDT", matched_trade, {"tp1"})

    assert result["status"] == "safe_to_replace"


def test_missing_tp_with_unknown_order_state_is_not_replaceable(monkeypatch):
    import run_once as ro

    matched_trade = {
        "tp_orders": [{"leg": "tp1", "order_id": "TP1-ORIGINAL"}],
        "tp_filled_qty": {},
    }
    monkeypatch.setattr(ro, "get_order", lambda *a, **k: {
        "status": "error", "error": "timeout",
    })

    result = ro._missing_tp_order_state("PUMP-USDT", matched_trade, {"tp1"})

    assert result["status"] == "unknown"


def test_fresh_protection_audit_accepts_exchange_resized_sl(monkeypatch):
    import run_once as ro

    position = {
        "status": "found", "positionAmt": "1261",
        "avgPrice": "0.00429", "entryPrice": "0.00429",
    }
    sl = {
        "orderId": "SL-1", "type": "STOP_MARKET", "side": "BUY", "stopPrice": "0.00459",
        "origQty": "1261", "symbol": "PUMP-USDT", "positionSide": "SHORT",
    }
    monkeypatch.setattr(ro, "get_position_directional", lambda *a, **k: dict(position))
    monkeypatch.setattr(ro, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok", "sl_orders": [sl], "tp_orders": [],
    })

    result = ro._stable_live_protection_audit(
        "PUMP-USDT", "SHORT", stop_loss_pct=7.0,
        expected_sl_price=0.0045903,
    )

    assert result["status"] == "ok"
    assert result["sl_valid"] is True
    assert result["live_qty"] == pytest.approx(1261.0)
    assert result["sl_audit"]["audit_reason"] == "OK"


def test_fresh_protection_audit_refuses_to_infer_missing_sl_when_orders_unknown(monkeypatch):
    import run_once as ro

    position = {
        "status": "found", "positionAmt": "9.169",
        "avgPrice": "0.5903", "entryPrice": "0.5903",
    }
    monkeypatch.setattr(ro, "get_position_directional", lambda *a, **k: dict(position))
    monkeypatch.setattr(ro, "get_open_protection_directional", lambda *a, **k: {
        "status": "error", "error": "rate limited", "sl_orders": [], "tp_orders": [],
    })

    result = ro._stable_live_protection_audit(
        "VIRTUAL-USDT", "SHORT", stop_loss_pct=7.0,
    )

    assert result["status"] == "unknown"
    assert result["reason"] == "open_orders_state_unavailable"
    assert "sl_valid" not in result


def test_reconciliation_does_not_recreate_tp1_when_original_order_filled(monkeypatch):
    import run_once as ro

    position = {
        "symbol": "PUMP-USDT", "positionSide": "SHORT",
        "positionAmt": "1261", "avgPrice": "0.00429", "entryPrice": "0.00429",
    }
    sl = {
        "symbol": "PUMP-USDT", "positionSide": "SHORT", "type": "STOP_MARKET",
        "orderId": "SL-1", "stopPrice": "0.00459", "origQty": "1261",
    }
    tp2 = {
        "symbol": "PUMP-USDT", "positionSide": "SHORT", "type": "TAKE_PROFIT_MARKET",
        "orderId": "TP2", "stopPrice": "0.00384", "origQty": "1261",
    }
    active = {
        "EVT_PUMP": {
            "event_id": "EVT_PUMP", "symbol": "PUMP", "direction": "SHORT",
            "closed": False, "entry_price": 0.00429, "initial_qty": 1748.0,
            "remaining_qty": 1748.0, "planned_risk_pct": 7.0,
            "tp_orders": [
                {"leg": "tp1", "order_id": "TP1-ORIGINAL", "qty": 487.0},
                {"leg": "tp2", "order_id": "TP2", "qty": 1261.0},
            ],
            "sl_order": {"order_id": "SL-1", "stop_price": 0.00459},
            "hit_legs": [], "tp_filled_qty": {}, "be_activated": False,
            "effective_tp_levels": [
                {"leg": "tp1", "pnl_pct": 4.55, "close_fraction": 0.25},
                {"leg": "tp2", "pnl_pct": 10.5, "close_fraction": 0.75},
            ],
        }
    }
    actions = []
    monkeypatch.setattr(ro, "get_positions", lambda **kwargs: [position])
    monkeypatch.setattr(ro, "get_open_orders_snapshot", lambda **kwargs: {
        "status": "ok", "orders": [sl, tp2],
    })
    monkeypatch.setattr(ro, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok", "sl_orders": [sl], "tp_orders": [tp2],
    })
    monkeypatch.setattr(ro, "_load_active_trades", lambda: active)
    monkeypatch.setattr(ro, "_find_active_trade_for_position", lambda *a, **k: active["EVT_PUMP"])
    monkeypatch.setattr(ro, "get_order", lambda symbol, order_id, **kwargs: {
        "status": "ok", "order_id": order_id,
        "order_status": "FILLED", "executed_qty": 487.0,
    })
    monkeypatch.setattr(ro, "ensure_directional_protection", lambda **kwargs: pytest.fail("filled TP1 must not be recreated"))
    monkeypatch.setattr(ro, "emergency_close_position", lambda *a, **k: pytest.fail("valid resized SL must not be emergency-closed"))
    monkeypatch.setattr(ro, "record_action", lambda row: actions.append(row))

    ro.reconcile_all_open_positions()

    deferred = [row for row in actions if row.get("record_type") == "PROTECTION_REPAIR_DEFERRED_TP_STATE"]
    assert len(deferred) == 1
    assert deferred[0]["tp_order_state"]["status"] == "fill_pending_tracker"
    assert deferred[0]["missing_tp_legs"] == ["tp1"]


def test_emergency_close_is_skipped_when_tp_fills_during_repair_and_sl_is_resized(monkeypatch):
    import run_once as ro

    state = {
        "qty": 100.0,
        "position": {
            "symbol": "RACE-USDT", "positionSide": "LONG",
            "positionAmt": "100", "avgPrice": "100", "entryPrice": "100",
        },
    }
    tp2 = {
        "symbol": "RACE-USDT", "positionSide": "LONG", "type": "TAKE_PROFIT_MARKET", "side": "SELL",
        "orderId": "TP2", "stopPrice": "102", "origQty": "75",
    }

    def live_sl():
        return {
            "symbol": "RACE-USDT", "positionSide": "LONG", "type": "STOP_MARKET", "side": "SELL",
            "orderId": "SL-1", "stopPrice": "93", "origQty": str(state["qty"]),
        }

    trade = {
        "event_id": "EVT_RACE", "symbol": "RACE", "direction": "LONG",
        "closed": False, "entry_price": 100.0, "initial_qty": 100.0,
        "remaining_qty": 100.0, "planned_risk_pct": 7.0,
        "tp_orders": [
            {"leg": "tp1", "order_id": "TP1-ORIGINAL", "qty": 25.0},
            {"leg": "tp2", "order_id": "TP2", "qty": 75.0},
        ],
        "sl_order": {"order_id": "SL-1", "stop_price": 93.0},
        "hit_legs": [], "tp_filled_qty": {}, "be_activated": False,
        "effective_tp_levels": [
            {"leg": "tp1", "pnl_pct": 4.55, "close_fraction": 0.25},
            {"leg": "tp2", "pnl_pct": 10.5, "close_fraction": 0.75},
        ],
    }
    actions = []
    emergency_calls = []

    monkeypatch.setattr(ro, "get_positions", lambda **kwargs: [dict(state["position"])])
    monkeypatch.setattr(ro, "get_position_directional", lambda *a, **k: {
        "status": "found", "positionAmt": str(state["qty"]),
        "avgPrice": "100", "entryPrice": "100",
    })
    monkeypatch.setattr(ro, "get_open_orders_snapshot", lambda **kwargs: {
        "status": "ok", "orders": [live_sl(), tp2],
    })
    monkeypatch.setattr(ro, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok", "sl_orders": [live_sl()], "tp_orders": [tp2],
    })
    monkeypatch.setattr(ro, "_load_active_trades", lambda: {"EVT_RACE": trade})
    monkeypatch.setattr(ro, "_find_active_trade_for_position", lambda *a, **k: trade)
    monkeypatch.setattr(ro, "_tp_orders_to_tracker", lambda *a, **k: [{"leg": "tp2"}])
    monkeypatch.setattr(ro, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "CANCELED", "executed_qty": 0.0,
    })

    def fake_ensure(**kwargs):
        # Simulate TP1 executing immediately while the replacement orders are
        # being installed; BingX resizes the stop to the new live residual.
        state["qty"] = 75.0
        state["position"]["positionAmt"] = "75"
        return {
            "status": "PROTECTED",
            "sl_result": {"status": "already_exists", "order_id": "SL-1", "stop_price": 93.0, "qty": 100.0},
            "tp_orders": [
                {"status": "created", "leg": "tp1", "order_id": "TP1-REPLACEMENT"},
                {"status": "already_exists", "leg": "tp2", "order_id": "TP2"},
            ],
        }

    monkeypatch.setattr(ro, "ensure_directional_protection", fake_ensure)
    monkeypatch.setattr(ro, "emergency_close_position", lambda *a, **k: emergency_calls.append((a, k)) or {"status": "closed"})
    monkeypatch.setattr(ro, "record_action", lambda row: actions.append(row))
    monkeypatch.setattr(ro, "update_active_trade_protection", lambda **kwargs: True)
    monkeypatch.setattr(ro, "register_active_trade", lambda **kwargs: None)
    monkeypatch.setattr(ro, "record_trade", lambda *args, **kwargs: None)

    ro.reconcile_all_open_positions()

    assert emergency_calls == []
    # The post-repair audit now uses the fresh 75-unit exchange quantity,
    # so it accepts the resized SL directly and never enters the emergency-close path.
    assert not [row for row in actions if row.get("record_type") == "PROTECTION_REPAIR_FAILED_UNPROTECTED"]
    assert not [row for row in actions if row.get("record_type") == "PROTECTION_EMERGENCY_CLOSE_RESULT"]


def _patch_emergency_close_prerequisites(monkeypatch, bingx, positions, protection, post_response=None):
    monkeypatch.setattr(bingx, "POSITION_MODE", "HEDGE")
    monkeypatch.setattr(bingx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE"})
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda symbol: "RACE-USDT")
    monkeypatch.setattr(bingx, "get_contract", lambda symbol: {"quantityPrecision": 2, "pricePrecision": 2})
    position_iter = iter(positions)
    monkeypatch.setattr(bingx, "get_position_directional", lambda *a, **k: next(position_iter))
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: protection)
    if post_response is not None:
        monkeypatch.setattr(bingx, "_request", lambda *a, **k: post_response)
    monkeypatch.setattr(bingx.time, "sleep", lambda *_a, **_k: None)


def test_emergency_close_final_guard_skips_market_when_fresh_sl_is_valid(monkeypatch):
    from event_engine import bingx

    position = {"status": "found", "positionAmt": "1.0", "avgPrice": "100", "entryPrice": "100"}
    protection = {
        "status": "ok",
        "sl_orders": [{
            "orderId": "SL-1", "type": "STOP_MARKET", "side": "SELL", "stopPrice": "93",
            "origQty": "1.0", "positionSide": "LONG",
        }],
        "tp_orders": [],
    }
    _patch_emergency_close_prerequisites(
        monkeypatch, bingx, [position, position], protection,
    )
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: pytest.fail("must not submit MARKET when a valid SL exists"))

    result = bingx.emergency_close_position(
        "RACE", "LONG", 1.0,
        require_live_position=True,
        require_unprotected_position=True,
        expected_sl_price=93.0,
    )

    assert result["status"] == "protected"
    assert result["close_order_submitted"] is False


def test_emergency_close_final_guard_fails_closed_when_open_orders_unknown(monkeypatch):
    from event_engine import bingx

    position = {"status": "found", "positionAmt": "1.0", "avgPrice": "100", "entryPrice": "100"}
    _patch_emergency_close_prerequisites(
        monkeypatch, bingx, [position], {"status": "error", "error": "timeout"},
    )
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: pytest.fail("must not submit MARKET with unknown protection state"))

    result = bingx.emergency_close_position(
        "RACE", "LONG", 1.0,
        require_live_position=True,
        require_unprotected_position=True,
        expected_sl_price=93.0,
    )

    assert result["status"] == "unknown"
    assert result["close_order_submitted"] is False


def test_emergency_close_final_guard_submits_market_only_after_stable_missing_sl(monkeypatch):
    from event_engine import bingx

    found = {"status": "found", "positionAmt": "1.0", "avgPrice": "100", "entryPrice": "100"}
    not_found = {"status": "not_found"}
    protection = {"status": "ok", "sl_orders": [], "tp_orders": []}
    _patch_emergency_close_prerequisites(
        monkeypatch, bingx, [found, found, not_found, not_found], protection,
        {"code": 0, "data": {"order": {"orderId": "CLOSE-1", "avgPrice": "99"}}},
    )
    monkeypatch.setattr(bingx, "get_order_by_client_order_id", lambda *a, **k: {
        "status": "ok", "order_id": "CLOSE-1", "order_status": "FILLED",
        "executed_qty": 1.0, "avg_price": 99.0,
    })

    result = bingx.emergency_close_position(
        "RACE", "LONG", 1.0,
        require_live_position=True,
        require_unprotected_position=True,
        expected_sl_price=93.0,
    )

    assert result["status"] == "closed"
    assert result["verification"] == "two_not_found_reads_after_filled_order"


def test_emergency_close_final_guard_refuses_market_when_entry_average_changes(monkeypatch):
    from event_engine import bingx

    before = {"status": "found", "positionAmt": "1.0", "avgPrice": "100", "entryPrice": "100"}
    after = {"status": "found", "positionAmt": "1.0", "avgPrice": "101", "entryPrice": "101"}
    protection = {"status": "ok", "sl_orders": [], "tp_orders": []}
    _patch_emergency_close_prerequisites(
        monkeypatch, bingx, [before, after, before, after], protection,
    )
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: pytest.fail("must not submit MARKET while position state changes"))

    result = bingx.emergency_close_position(
        "RACE", "LONG", 1.0,
        require_live_position=True,
        require_unprotected_position=True,
        expected_sl_price=93.0,
    )

    assert result["status"] == "unknown"
    assert result["close_order_submitted"] is False
    assert result["observed_avg_before"] == pytest.approx(100.0)
    assert result["observed_avg_after"] == pytest.approx(101.0)


def test_reconcile_all_open_positions_defers_when_empty_snapshot_conflicts_with_local_live_state(monkeypatch):
    import run_once as ro

    calls = []
    def empty_positions(**kwargs):
        calls.append(dict(kwargs))
        return []

    monkeypatch.setattr(ro, "get_positions", empty_positions)
    monkeypatch.setattr(ro, "_load_active_trades", lambda: {
        "EVT-NEAR": {
            "symbol": "NEAR", "direction": "SHORT", "remaining_qty": 3.0,
            "closed": False,
        },
    })
    monkeypatch.setattr(ro.time, "sleep", lambda _delay: None)
    monkeypatch.setattr(ro, "get_open_orders_snapshot", lambda **kwargs: pytest.fail("must not inspect/repair protection from an unknown empty position snapshot"))
    monkeypatch.setattr(ro, "ensure_directional_protection", lambda *a, **k: pytest.fail("must not mutate protection while position state is unknown"))

    ro.reconcile_all_open_positions()

    assert len(calls) == 3
    assert calls[0]["retryable"] is False
    assert calls[1]["close_connection"] is True
    assert calls[2]["close_connection"] is True


def test_failed_tp_cleanup_still_persists_all_returned_order_ids(monkeypatch):
    import run_once as ro

    position = {
        "symbol": "RACE-USDT", "positionSide": "LONG",
        "positionAmt": "100", "avgPrice": "100", "entryPrice": "100",
    }
    sl = {
        "symbol": "RACE-USDT", "positionSide": "LONG", "type": "STOP_MARKET",
        "orderId": "SL-1", "stopPrice": "93", "origQty": "100",
    }
    old_tp1 = {
        "symbol": "RACE-USDT", "positionSide": "LONG", "type": "TAKE_PROFIT_MARKET",
        "orderId": "OLD-TP1", "clientOrderId": "EVTTP1ABC", "stopPrice": "103.85", "origQty": "30",
    }
    tp2 = {
        "symbol": "RACE-USDT", "positionSide": "LONG", "type": "TAKE_PROFIT_MARKET", "side": "SELL",
        "orderId": "TP2", "clientOrderId": "EVTTP2ABC", "stopPrice": "109.45", "origQty": "70",
    }
    new_tp1 = {
        "leg": "tp1", "status": "created", "order_id": "NEW-TP1",
        "qty": 30.0, "pnl_pct": 0.55,
    }
    trade = {
        "event_id": "EVT_RACE", "symbol": "RACE", "direction": "LONG",
        "closed": False, "entry_price": 100.0, "initial_qty": 100.0,
        "remaining_qty": 100.0, "planned_risk_pct": 7.0,
        "tp_orders": [
            {"leg": "tp1", "order_id": "OLD-TP1", "qty": 30.0},
            {"leg": "tp2", "order_id": "TP2", "qty": 70.0},
        ],
        "sl_order": {"order_id": "SL-1", "stop_price": 93.0},
        "hit_legs": [], "tp_filled_qty": {}, "be_activated": False,
        "tp_mode": "two_tp", "active_tp_mode": "two_tp",
        "effective_tp_levels": [
            {"leg": "tp1", "pnl_pct": 3.85, "close_fraction": 0.30, "qty": 30.0},
            {"leg": "tp2", "pnl_pct": 9.45, "close_fraction": 0.70, "qty": 70.0},
        ],
    }
    active = {"EVT_RACE": trade}
    persisted = []
    actions = []
    ensure_calls = []

    monkeypatch.setattr(ro, "get_positions", lambda **kwargs: [position])
    monkeypatch.setattr(ro, "get_position_directional", lambda *a, **k: {
        "status": "found", "positionAmt": "100", "avgPrice": "100", "entryPrice": "100",
    })
    monkeypatch.setattr(ro, "get_open_orders_snapshot", lambda **kwargs: {
        "status": "ok", "orders": [sl, tp2],
    })
    monkeypatch.setattr(ro, "_protection_from_open_orders_snapshot", lambda *a, **k: {
        "status": "ok", "sl_orders": [sl], "tp_orders": [tp2],
    })
    monkeypatch.setattr(ro, "_load_active_trades", lambda: active)
    monkeypatch.setattr(ro, "_find_active_trade_for_position", lambda *a, **k: trade)
    monkeypatch.setattr(ro, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "CANCELED", "executed_qty": 0.0, "orig_qty": 30.0,
    })
    monkeypatch.setattr(ro, "_stable_live_protection_audit", lambda *a, **k: {
        "status": "ok", "live_qty": 100.0, "avg_price": 100.0,
        "sl_valid": True, "protection": {"status": "ok", "sl_orders": [sl], "tp_orders": [tp2]},
    })
    def fake_ensure(**kwargs):
        ensure_calls.append(kwargs)
        return {
            "status": "PROTECTION_FAILED",
            "tp_orders": [new_tp1],
            "sl_result": {"status": "already_exists", "order_id": "SL-1", "stop_price": 93.0},
            "tp_repair_state": "attempted",
        }
    monkeypatch.setattr(ro, "ensure_directional_protection", fake_ensure)
    monkeypatch.setattr(ro, "_audit_exact_single_sl", lambda *a, **k: (True, {"audit_reason": "OK"}))
    protection_reads = [
        {"status": "ok", "sl_orders": [sl], "tp_orders": [tp2]},
        {"status": "ok", "sl_orders": [sl], "tp_orders": [old_tp1, tp2, {
            "symbol": "RACE-USDT", "positionSide": "LONG", "type": "TAKE_PROFIT_MARKET",
            "orderId": "NEW-TP1", "clientOrderId": "EVTTP1NEW",
            "stopPrice": "103.85", "origQty": "30",
        }]},
    ]
    monkeypatch.setattr(ro, "get_open_protection_directional", lambda *a, **k: protection_reads.pop(0))
    monkeypatch.setattr(ro, "update_active_trade_protection", lambda **kwargs: persisted.append(kwargs) or True)
    monkeypatch.setattr(ro, "record_action", lambda row: actions.append(row))
    monkeypatch.setattr(ro, "record_trade", lambda *a, **k: None)

    ro.reconcile_all_open_positions()

    assert ensure_calls, actions
    assert len(persisted) == 1, actions
    tracked_ids = {row["order_id"] for row in persisted[0]["tp_orders"]}
    assert tracked_ids == {"OLD-TP1", "TP2", "NEW-TP1"}
    assert any(row.get("record_type") == "PROTECTION_REPAIR_TP_TRACKING_PERSISTED" for row in actions)


def test_residual_sl_resize_failure_after_old_cancel_uses_guarded_emergency_close(monkeypatch):
    from event_engine import bingx as bx

    old_sl = {
        "orderId": "SL-OLD", "type": "STOP_MARKET", "side": "SELL",
        "positionSide": "LONG", "stopPrice": "95.00", "origQty": "1.000",
    }
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "_cancel_protection_order_verified", lambda *_a, **_k: (True, "cancelled_and_verified"))
    monkeypatch.setattr(bx, "get_position_directional", lambda *_a, **_k: (_ for _ in ()).throw(TimeoutError("position read timeout")))
    calls = {}

    def fake_emergency_close(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return {"status": "unknown", "error": "position state unavailable"}

    monkeypatch.setattr(bx, "emergency_close_position", fake_emergency_close)
    replacement, audit = bx._replace_sl_for_residual_position(
        symbol="TEST", direction="LONG",
        existing_protection={"status": "ok", "sl_orders": [old_sl], "tp_orders": []},
        avg_price=100.0, desired_sl_price=95.0, expected_qty=0.85,
        precision=3, price_precision=2, trade_id=None,
    )

    assert replacement is None
    assert audit["audit_reason"] == "SL_RESIZE_POSITION_LOOKUP_FAILED"
    assert audit["emergency_close"]["status"] == "unknown"
    assert audit["escalation_required"] is True
    assert calls["kwargs"]["require_live_position"] is True
    assert calls["kwargs"]["require_unprotected_position"] is True
    assert calls["kwargs"]["expected_sl_price"] == 95.0
    assert calls["kwargs"]["reason_token"] == "SLRESIZEFAIL:TEST-USDT:SL-OLD"


def test_residual_sl_resize_guard_confirming_protection_keeps_sl_valid(monkeypatch):
    """A failed resize is not a protection failure when the guarded recheck proves the exact residual SL exists."""
    from event_engine import bingx as bx

    sl = {
        "orderId": "SL-1", "type": "STOP_MARKET", "side": "SELL",
        "positionSide": "LONG", "stopPrice": "93.00", "origQty": "1.000",
    }
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "RACE-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda _symbol: {
        "quantityPrecision": 3, "pricePrecision": 2, "tradeMinQuantity": "0.001",
    })
    monkeypatch.setattr(bx, "get_open_protection_directional", lambda *_a, **_k: {
        "status": "ok", "sl_orders": [sl], "tp_orders": [],
    })
    audit_results = iter([
        (True, {"audit_reason": "OK"}),
        (False, {"audit_reason": "SL_QTY_MISMATCH"}),
    ])
    monkeypatch.setattr(bx, "_audit_exact_single_sl", lambda *a, **k: next(audit_results))
    monkeypatch.setattr(bx, "_normalize_tp_levels", lambda _levels: [
        {"leg": "tp1", "pnl_pct": 1.0, "close_fraction": 0.25},
        {"leg": "tp2", "pnl_pct": 3.0, "close_fraction": 0.75},
    ])
    monkeypatch.setattr(bx, "_select_supported_tp_levels", lambda levels, **_k: levels)
    monkeypatch.setattr(bx, "_allocate_tp_quantities", lambda **_k: [0.25, 0.75])
    monkeypatch.setattr(bx, "_current_close_price", lambda _s: 102.0)

    def fake_post(_symbol, _direction, params, _client_id, **_kwargs):
        if params["type"] == "MARKET":
            return {"code": 0, "data": {"order": {"orderId": "MKT-1"}}}
        return {"code": 0, "data": {"order": {"orderId": "TP-2"}}}

    monkeypatch.setattr(bx, "_post_protection_order_verified", fake_post)
    monkeypatch.setattr(bx, "get_order", lambda *_a, **_k: {
        "status": "ok", "order_status": "FILLED", "executed_qty": 0.25,
        "avg_price": 102.0,
    })
    monkeypatch.setattr(bx, "get_position_directional", lambda *_a, **_k: {
        "status": "found", "positionAmt": "0.75", "avgPrice": "100.0",
    })
    monkeypatch.setattr(bx, "_replace_sl_for_residual_position", lambda **_kwargs: (None, {
        "audit_reason": "SL_RESIZE_POST_FAILED",
        "emergency_close": {
            "status": "protected", "remaining_qty": 0.75,
            "close_order_submitted": False,
            "verification": "fresh_position_and_open_orders_confirm_valid_sl",
        },
    }))

    result = bx.ensure_directional_protection(
        symbol="RACE-USDT", direction="LONG", avg_price=100.0, qty=1.0,
        stop_loss_pct=7.0,
        tp_levels=[{"leg": "tp1"}, {"leg": "tp2"}], trade_id="TRADE1",
    )

    assert result["status"] == "PROTECTED"
    assert result["sl_result"]["status"] == "verified_after_resize_reconciliation"
    assert result["emergency_close"]["status"] == "protected"
    assert result["rolled_back"] is False
    assert result["protection_audit"]["emergency_close"]["close_order_submitted"] is False


def test_residual_sl_resize_failure_with_fresh_valid_sl_is_not_escalated(monkeypatch):
    from event_engine import bingx as bx

    old_sl = {
        "orderId": "SL-OLD", "type": "STOP_MARKET", "side": "SELL",
        "positionSide": "LONG", "stopPrice": "95.00", "origQty": "1.000",
    }
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "RACE-USDT")
    monkeypatch.setattr(bx, "_cancel_protection_order_verified", lambda *_a, **_k: (True, "cancelled_and_verified"))
    monkeypatch.setattr(bx, "get_position_directional", lambda *_a, **_k: {
        "status": "found", "positionAmt": "0.75", "avgPrice": "100.0",
    })
    monkeypatch.setattr(bx, "_post_protection_order_verified", lambda *_a, **_k: {
        "code": -1, "msg": "replacement rejected",
    })
    monkeypatch.setattr(bx, "emergency_close_position", lambda *_a, **_k: {
        "status": "protected", "remaining_qty": 0.75,
        "close_order_submitted": False,
        "verification": "fresh_position_and_open_orders_confirm_valid_sl",
    })

    replacement, audit = bx._replace_sl_for_residual_position(
        symbol="RACE-USDT", direction="LONG",
        existing_protection={"status": "ok", "sl_orders": [old_sl], "tp_orders": []},
        avg_price=100.0, desired_sl_price=95.0, expected_qty=0.75,
        precision=3, price_precision=2, trade_id="TRADE1",
    )

    assert replacement is None
    assert audit["emergency_close"]["status"] == "protected"
    assert audit["escalation_required"] is False
