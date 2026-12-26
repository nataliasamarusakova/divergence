"""Regression coverage for confirmed protection/reconciliation defects."""
from types import SimpleNamespace


def test_missing_tp_with_multiple_historical_order_ids_fails_closed(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "get_order", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not pick one historical ID")))
    trade = {"tp_orders": [
        {"leg": "tp1", "order_id": "OLD", "status": "canceled"},
        {"leg": "tp1", "order_id": "NEW", "status": "created"},
    ]}
    result = ro._missing_tp_order_state("TEST-USDT", trade, {"tp1"})
    assert result["status"] == "unknown"
    assert result["reason"] == "multiple_tracked_orders_require_resolution:tp1"


def test_tp_tracking_merge_retains_old_and_new_order_ids():
    import run_once as ro
    merged = ro._merge_tp_tracking_orders(
        [{"leg": "tp1", "order_id": "OLD"}],
        [{"leg": "tp1", "order_id": "NEW"}],
    )
    assert [row["order_id"] for row in merged] == ["OLD", "NEW"]


def test_btc_regime_rejects_invalid_direction():
    import pandas as pd
    from event_engine.signals import check_btc_regime
    frame = pd.DataFrame({
        "close": [100, 100, 100, 100, 100],
        "close_time": [1_700_000_000_000 + i * 3_600_000 for i in range(5)],
    })
    assert check_btc_regime(frame, "SIDEWAYS") == (False, "INVALID_DIRECTION")


def test_funding_filter_rejects_invalid_direction():
    import run_once as ro
    ok, reason = ro.check_funding_filter(SimpleNamespace(fr_oiw=0.0), "SIDEWAYS")
    assert ok is False
    assert reason == "INVALID_DIRECTION"


def test_reconciliation_skips_flat_exchange_position_rows(monkeypatch):
    import run_once as ro
    monkeypatch.setattr(ro, "_load_active_trades", lambda: {})
    monkeypatch.setattr(ro, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": []})
    result = ro.reconcile_all_open_positions(positions_snapshot=[{
        "symbol": "TEST-USDT", "positionSide": "LONG", "positionAmt": "0", "avgPrice": "0",
    }])
    assert result["status"] == "complete"
    assert result["positions_checked"] == 0
    assert result["issues"] == []


def test_all_immediate_market_tps_and_two_flat_reads_return_closed_status(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _s: "TEST-USDT")
    monkeypatch.setattr(bingx, "get_contract", lambda _s: {
        "quantityPrecision": 3, "pricePrecision": 2, "tradeMinQuantity": "0.001",
    })
    sl = {"orderId": "SL1", "type": "STOP_MARKET", "side": "SELL", "stopPrice": "93", "origQty": "1.0"}
    monkeypatch.setattr(bingx, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok", "sl_orders": [sl], "tp_orders": [],
    })
    monkeypatch.setattr(bingx, "_audit_exact_single_sl", lambda *a, **k: (True, {"audit_reason": "OK"}))
    monkeypatch.setattr(bingx, "_normalize_tp_levels", lambda _levels: [
        {"leg": "tp1", "pnl_pct": 1.0, "close_fraction": 0.4},
        {"leg": "tp2", "pnl_pct": 2.0, "close_fraction": 0.6},
    ])
    monkeypatch.setattr(bingx, "_select_supported_tp_levels", lambda levels, **_k: levels)
    monkeypatch.setattr(bingx, "_allocate_tp_quantities", lambda **_k: [0.4, 0.6])
    monkeypatch.setattr(bingx, "_current_close_price", lambda _s: 110.0)
    post_ids = iter(["MKT1", "MKT2"])
    monkeypatch.setattr(bingx, "_post_protection_order_verified", lambda *a, **k: {
        "code": 0, "data": {"order": {"orderId": next(post_ids)}}
    })
    monkeypatch.setattr(bingx, "get_order", lambda _s, order_id, **_k: {
        "status": "ok", "order_status": "FILLED",
        "executed_qty": 0.4 if order_id == "MKT1" else 0.6,
        "avg_price": 110.0,
    })
    flat_reads = []
    def flat_position(*_a, **_k):
        flat_reads.append(True)
        return {"status": "not_found"}
    monkeypatch.setattr(bingx, "get_position_directional", flat_position)

    result = bingx.ensure_directional_protection(
        symbol="TEST-USDT", direction="LONG", avg_price=100.0, qty=1.0,
        stop_loss_pct=7.0,
        tp_levels=[{"leg": "tp1"}, {"leg": "tp2"}], trade_id="TRADE1",
    )

    assert result["status"] == "CLOSED_BY_IMMEDIATE_TP"
    assert len(flat_reads) == 2
    assert [row["order_id"] for row in result["tp_orders"]] == ["MKT1", "MKT2"]



def test_execute_new_position_preserves_flat_unattributed_close_without_retrying_market(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "REQUIRE_MULTI_TP", True)
    monkeypatch.setattr(ro, "_pending_protection_cleanup_for", lambda *_a, **_k: None)
    monkeypatch.setattr(ro, "to_bx_symbol", lambda _s: "TEST-USDT")
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "_current_close_price", lambda _s: 100.0)
    monkeypatch.setattr(ro, "preflight_market_entry", lambda *a, **k: {
        "status": "ok", "qty": 1.0, "sizing_price": 100.0, "leverage": 10,
        "quantity_precision": 3, "min_qty": 0.001, "min_notional": 0.0,
        "contract_metadata": {"quantityPrecision": 3, "tradeMinQuantity": "0.001", "size": "1", "tradeMinUSDT": "0"},
    })
    monkeypatch.setattr(ro, "open_market", lambda *a, **k: {
        "status": "opened", "order_id": "ENTRY-1", "order_reference_price": 100.0,
        "contract_metadata": {"quantityPrecision": 3, "tradeMinQuantity": "0.001", "size": "1", "tradeMinUSDT": "0"},
        "tp_preflight": k.get("preflight_result"),
    })
    monkeypatch.setattr(ro, "wait_for_position_fill_directional", lambda **_k: {
        "status": "found", "positionAmt": 1.0, "avgPrice": 100.0, "entryPrice": 100.0,
    })
    monkeypatch.setattr(ro, "install_protection", lambda **_k: {
        "status": "POSITION_CLOSED_UNATTRIBUTED", "tp_mode": "two_tp",
        "tp_orders": [{"leg": "tp1", "status": "error", "immediate_market": True, "order_id": "M1", "executed_qty": 0.0}],
        "protection_audit": {"audit_reason": "POSITION_FLAT_WITHOUT_FULL_MARKET_TP_EXECUTION_EVIDENCE"},
    })
    monkeypatch.setattr(ro, "emergency_close_position", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not submit a second close against a confirmed-flat position")))
    actions = []
    monkeypatch.setattr(ro, "record_action", lambda row: actions.append(row))

    result = ro.execute_new_position(
        "TEST", "LONG", 100.0,
        {"risk_pct": 7.0, "planned_weighted_rr": 1.2, "signal_price": 100.0, "event_type": "DIVERGENCE"},
        "EVT_UNATTRIBUTED_FLAT", pre_entry_position_absent=True,
    )

    assert result["status"] == "opened_protection_check_required"
    assert result["protection"]["status"] == "POSITION_CLOSED_UNATTRIBUTED"
    assert any(row["record_type"] == "POST_FILL_POSITION_CLOSED_UNATTRIBUTED" for row in actions)

def test_entry_quarantine_without_exchange_order_id_uses_client_id_lookup(monkeypatch, tmp_path):
    import json
    from event_engine import tracker, bingx

    pending = {
        "symbol": "TEST-USDT", "direction": "LONG",
        "entry_order_resolution_pending": True,
        "entry_order_id": None,
        "entry_client_order_id": "CLIENT-ENTRY-1",
        "entry_order_resolution_source_event_id": "EVT-SOURCE",
    }
    journal_path = tmp_path / "trades.jsonl"
    journal_path.write_text(json.dumps({
        "record_type": "EXECUTION_ATTEMPT", "event_id": "EVT-SOURCE",
        "result": {"open_result": {"response": {"data": {"order": {
            "status": "CANCELED", "executedQty": "0", "avgPrice": "0",
        }}}}},
    }) + "\n", encoding="utf-8")
    saved = {}
    monkeypatch.setattr(bingx, "API_KEY", "test-key")
    monkeypatch.setattr(bingx, "SECRET_KEY", "test-secret")
    monkeypatch.setattr(tracker, "TRADES_PATH", journal_path)
    monkeypatch.setattr(tracker, "_load_active_trades", lambda: {"Q1": pending})
    monkeypatch.setattr(tracker, "_save_active_trades", lambda rows: saved.update(rows))
    monkeypatch.setattr(tracker, "get_order_by_client_order_id", lambda symbol, client_id: {
        "status": "absent", "code": 109421,
    })
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {"status": "not_found"})
    monkeypatch.setattr(tracker.time, "sleep", lambda *_a: None)

    result = tracker.resolve_entry_order_pending()

    assert result == {"checked": 1, "resolved": 1, "retained": 0}
    assert saved["Q1"]["entry_order_resolution_state"] == "RESOLVED_TERMINAL_ZERO_FILL"


def test_execute_new_position_does_not_rollback_confirmed_immediate_tp_close(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "REQUIRE_MULTI_TP", True)
    monkeypatch.setattr(ro, "_pending_protection_cleanup_for", lambda *_a, **_k: None)
    monkeypatch.setattr(ro, "to_bx_symbol", lambda _s: "TEST-USDT")
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "_current_close_price", lambda _s: 100.0)
    monkeypatch.setattr(ro, "preflight_market_entry", lambda *a, **k: {
        "status": "ok", "qty": 1.0, "sizing_price": 100.0, "leverage": 10,
        "quantity_precision": 3, "min_qty": 0.001, "min_notional": 0.0,
        "contract_metadata": {"quantityPrecision": 3, "tradeMinQuantity": "0.001", "size": "1", "tradeMinUSDT": "0"},
    })
    monkeypatch.setattr(ro, "open_market", lambda *a, **k: {
        "status": "opened", "order_id": "ENTRY-1", "order_reference_price": 100.0,
        "contract_metadata": {"quantityPrecision": 3, "tradeMinQuantity": "0.001", "size": "1", "tradeMinUSDT": "0"},
        "tp_preflight": k.get("preflight_result"),
    })
    monkeypatch.setattr(ro, "wait_for_position_fill_directional", lambda **_k: {
        "status": "found", "positionAmt": 1.0, "avgPrice": 100.0, "entryPrice": 100.0,
    })
    monkeypatch.setattr(ro, "install_protection", lambda **_k: {
        "status": "CLOSED_BY_IMMEDIATE_TP", "tp_mode": "two_tp",
        "effective_tp_levels": [{"leg": "tp1", "qty": 0.4}, {"leg": "tp2", "qty": 0.6}],
        "effective_weighted_rr": 1.2,
        "tp_orders": [
            {"leg": "tp1", "status": "executed", "order_type": "MARKET", "immediate_market": True, "order_id": "M1", "qty": 0.4},
            {"leg": "tp2", "status": "executed", "order_type": "MARKET", "immediate_market": True, "order_id": "M2", "qty": 0.6},
        ],
        "sl_result": {"status": "created", "order_id": "SL1"},
        "protection_audit": {"audit_reason": "POSITION_CLOSED_BY_ALL_IMMEDIATE_MARKET_TPS"},
    })
    monkeypatch.setattr(ro, "emergency_close_position", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not close an already-flat position")))
    actions = []
    monkeypatch.setattr(ro, "record_action", lambda row: actions.append(row))

    result = ro.execute_new_position(
        "TEST", "LONG", 100.0,
        {"risk_pct": 7.0, "planned_weighted_rr": 1.2, "signal_price": 100.0, "event_type": "DIVERGENCE"},
        "EVT_IMMEDIATE_TP_CLOSED", pre_entry_position_absent=True,
    )

    assert result["status"] == "opened_protection_check_required"
    assert result["protection"]["status"] == "CLOSED_BY_IMMEDIATE_TP"
    assert any(row["record_type"] == "POST_FILL_POSITION_CLOSED_BY_IMMEDIATE_TP" for row in actions)


def test_execute_new_position_reuses_nested_emergency_result_without_second_close(monkeypatch):
    """A resize emergency result must reach run_once and prevent a second MARKET close."""
    import run_once as ro

    monkeypatch.setattr(ro, "REQUIRE_MULTI_TP", False)
    monkeypatch.setattr(ro, "_pending_protection_cleanup_for", lambda *_a: None)
    monkeypatch.setattr(ro, "to_bx_symbol", lambda _s: "TEST-USDT")
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "_current_close_price", lambda _s: 100.0)
    monkeypatch.setattr(ro, "preflight_market_entry", lambda *a, **k: {
        "status": "ok", "qty": 1.0, "sizing_price": 100.0, "leverage": 10,
        "quantity_precision": 3, "min_qty": 0.001, "min_notional": 0.0,
        "contract_metadata": {"quantityPrecision": 3, "tradeMinQuantity": "0.001", "size": "1", "tradeMinUSDT": "0"},
    })
    monkeypatch.setattr(ro, "open_market", lambda *a, **k: {
        "status": "opened", "order_id": "ENTRY-1", "order_reference_price": 100.0,
        "contract_metadata": {"quantityPrecision": 3, "tradeMinQuantity": "0.001", "size": "1", "tradeMinUSDT": "0"},
        "tp_preflight": k.get("preflight_result"),
    })
    monkeypatch.setattr(ro, "wait_for_position_fill_directional", lambda **_k: {
        "status": "found", "positionAmt": 1.0, "avgPrice": 100.0, "entryPrice": 100.0,
    })
    nested_emergency = {
        "status": "unknown", "close_order_submitted": True,
        "error": "close order state unresolved", "escalation_required": True,
    }
    monkeypatch.setattr(ro, "install_protection", lambda **_k: {
        "status": "PROTECTION_FAILED", "tp_mode": "two_tp",
        "protection_audit": {"audit_reason": "SL_RESIZE_POSITION_LOOKUP_FAILED", "emergency_close": nested_emergency},
        "emergency_close": nested_emergency, "rolled_back": False,
    })
    monkeypatch.setattr(ro, "emergency_close_position", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("must not submit a second MARKET close after an unresolved close attempt")
    ))
    monkeypatch.setattr(ro, "_finalize_rollback_protection_cleanup", lambda *_a, **_k: {"status": "pending"})
    monkeypatch.setattr(ro, "record_action", lambda _row: None)
    monkeypatch.setattr(ro, "get_position_directional", lambda *_a, **_k: {
        "status": "found", "positionAmt": 1.0, "avgPrice": 100.0,
    })

    result = ro.execute_new_position(
        "TEST", "LONG", 100.0,
        {"risk_pct": 7.0, "planned_weighted_rr": 1.2, "signal_price": 100.0, "event_type": "DIVERGENCE"},
        "EVT_RESIZE_UNKNOWN", pre_entry_position_absent=True,
    )

    assert result["status"] == "opened_protection_failed"
    assert result["protection"]["emergency_close"] is nested_emergency
    assert result["protection"]["rolled_back"] is False


def test_execute_new_position_strict_two_tp_reuses_unresolved_resize_close(monkeypatch):
    """Strict two-TP rollback must not mint another close after an unresolved close attempt."""
    import run_once as ro

    monkeypatch.setattr(ro, "REQUIRE_MULTI_TP", True)
    monkeypatch.setattr(ro, "_pending_protection_cleanup_for", lambda *_a: None)
    monkeypatch.setattr(ro, "to_bx_symbol", lambda _s: "TEST-USDT")
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "_current_close_price", lambda _s: 100.0)
    monkeypatch.setattr(ro, "build_tp_levels", lambda *_a, **_k: (7.0, [
        {"leg": "tp1", "pnl_pct": 4.0, "close_fraction": 0.25},
        {"leg": "tp2", "pnl_pct": 10.0, "close_fraction": 0.75},
    ]))
    monkeypatch.setattr(ro, "preflight_market_entry", lambda *a, **k: {
        "status": "ok", "qty": 1.0, "sizing_price": 100.0, "leverage": 10,
        "quantity_precision": 3, "min_qty": 0.001, "min_notional": 0.0,
        "contract_metadata": {"quantityPrecision": 3, "tradeMinQuantity": "0.001", "size": "1", "tradeMinUSDT": "0"},
    })
    monkeypatch.setattr(ro, "open_market", lambda *a, **k: {
        "status": "opened", "order_id": "ENTRY-1", "order_reference_price": 100.0,
        "contract_metadata": {"quantityPrecision": 3, "tradeMinQuantity": "0.001", "size": "1", "tradeMinUSDT": "0"},
        "tp_preflight": k.get("preflight_result"),
    })
    monkeypatch.setattr(ro, "wait_for_position_fill_directional", lambda **_k: {
        "status": "found", "positionAmt": 1.0, "avgPrice": 100.0, "entryPrice": 100.0,
    })
    nested_emergency = {
        "status": "unknown", "close_order_submitted": True,
        "error": "close order state unresolved", "escalation_required": True,
    }
    monkeypatch.setattr(ro, "install_protection", lambda **_k: {
        "status": "PROTECTION_FAILED", "tp_mode": "unavailable",
        "protection_audit": {"audit_reason": "SL_RESIZE_POSITION_LOOKUP_FAILED", "emergency_close": nested_emergency},
        "emergency_close": nested_emergency, "rolled_back": False,
        "effective_tp_levels": [], "effective_weighted_rr": 0.0,
    })
    monkeypatch.setattr(ro, "emergency_close_position", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("must reuse unresolved resize close in strict two-TP branch")
    ))
    monkeypatch.setattr(ro, "_finalize_rollback_protection_cleanup", lambda *_a, **_k: {"status": "pending"})
    monkeypatch.setattr(ro, "record_action", lambda _row: None)
    monkeypatch.setattr(ro, "get_position_directional", lambda *_a, **_k: {
        "status": "found", "positionAmt": 1.0, "avgPrice": 100.0,
    })

    result = ro.execute_new_position(
        "TEST", "LONG", 100.0,
        {"risk_pct": 7.0, "planned_weighted_rr": 1.2, "signal_price": 100.0, "event_type": "DIVERGENCE"},
        "EVT_STRICT_RESIZE_UNKNOWN", pre_entry_position_absent=True,
    )

    assert result["status"] == "opened_protection_failed"
    assert result["emergency_close"] is nested_emergency
    assert result["rollback_state_unknown"] is True
