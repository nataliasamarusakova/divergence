from __future__ import annotations

import copy

import pytest


def test_tracker_preserves_conditional_order_fill_from_later_alias(monkeypatch, tmp_path):
    from event_engine import tracker

    state = {
        "EVT_RAW_ALIAS_FILL": {
            "event_id": "EVT_RAW_ALIAS_FILL",
            "symbol": "TEST-USDT",
            "direction": "LONG",
            "entry_price": 100.0,
            "initial_qty": 0.3,
            "remaining_qty": 0.3,
            "entry_ts": 1_700_000_000_000,
            "tp_orders": [{"leg": "tp1", "order_id": "TP-ALIAS", "qty": 0.3}],
            "hit_legs": [],
            "tp_filled_qty": {},
            "realized_pnl_qty": 0.0,
            "realized_pnl_weighted_sum": 0.0,
            "be_activated": False,
            "sl_order": {"order_id": "SL-1", "stop_price": 93.0},
            "closed": False,
        }
    }
    saved = {}
    monkeypatch.setattr(tracker, "_recover_data_error_trade_closes", lambda: None)
    monkeypatch.setattr(tracker, "_recover_trade_cashflows", lambda **kwargs: None)
    monkeypatch.setattr(tracker, "_retry_pending_notifications", lambda: None)
    monkeypatch.setattr(tracker, "_load_active_trades", lambda: copy.deepcopy(state))
    monkeypatch.setattr(tracker, "_save_active_trades", lambda rows: (saved.clear(), saved.update(copy.deepcopy(rows))))
    monkeypatch.setattr(tracker, "get_contract", lambda *_a, **_k: {"quantityPrecision": 3})
    monkeypatch.setattr(tracker, "get_position_directional", lambda *a, **k: {
        "status": "found", "positionAmt": "0", "avgPrice": "100",
    })
    monkeypatch.setattr(tracker, "get_live_price", lambda *_a, **_k: 103.0)
    monkeypatch.setattr(tracker, "fetch_klines", lambda *_a, **_k: [])
    monkeypatch.setattr(tracker, "_update_mfe_mae", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "_update_live_pnl_extrema", lambda *a, **k: None)
    monkeypatch.setattr(tracker, "_get_filled_sl_from_trade", lambda *a, **k: (None, None))
    monkeypatch.setattr(tracker.time, "sleep", lambda *_a, **_k: None)
    monkeypatch.setattr(tracker, "get_order", lambda *a, **k: {
        "status": "ok",
        "order_status": "FILLED",
        "executed_qty": 0.3,
        "orig_qty": 0.3,
        "avg_price": 102.0,
        "raw_order": {
            "executedQty": "0",
            "cumQty": "0",
            "stopExecutedQty": "0.3",
            "origQty": "0.3",
        },
    })

    tracker.update_active_trades()

    trade = saved["EVT_RAW_ALIAS_FILL"]
    assert trade["tp_filled_qty"]["tp1"] == pytest.approx(0.3)
    assert trade["remaining_qty"] == pytest.approx(0.0)
    assert trade["realized_pnl_qty"] == pytest.approx(0.3)
    assert "tp1" in trade["hit_legs"]


def test_order_decimal_quantity_uses_positive_exchange_alias_before_raw_zero():
    import run_once as ro
    from decimal import Decimal

    order = {
        "executed_qty": 0.1,
        "orig_qty": 0.3,
        "raw_order": {
            "executedQty": "0",
            "cumQty": "0",
            "stopExecutedQty": "0.1",
            "origQty": "0",
            "quantity": "0.3",
        },
    }
    assert ro._order_decimal_quantity(order, "executed_qty", "executedQty") == Decimal("0.1")
    assert ro._order_decimal_quantity(order, "orig_qty", "origQty") == Decimal("0.3")


def test_unknown_tp_submission_blocks_replacement_even_with_old_canceled_order(monkeypatch):
    import run_once as ro

    matched_trade = {
        "tp_orders": [
            {"leg": "tp1", "order_id": "OLD-CANCELED", "status": "created"},
            {"leg": "tp1", "status": "error", "protection_state_unknown": True},
        ],
        "tp_filled_qty": {},
    }
    queried = []
    monkeypatch.setattr(ro, "get_order", lambda *a, **k: queried.append((a, k)) or {
        "status": "ok", "order_status": "CANCELED", "executed_qty": 0.0,
    })

    result = ro._missing_tp_order_state("TEST-USDT", matched_trade, {"tp1"})

    assert result["status"] == "unknown"
    assert result["reason"] == "protection_submission_state_unknown:tp1"
    assert queried == []


def test_unknown_tp_submission_for_one_leg_does_not_block_other_leg(monkeypatch):
    import run_once as ro

    matched_trade = {
        "tp_orders": [
            {"leg": "tp1", "order_id": "OLD-CANCELED"},
            {"leg": "tp1", "status": "error", "protection_state_unknown": True},
            {"leg": "tp2", "order_id": "TP2"},
        ],
        "tp_filled_qty": {},
    }
    monkeypatch.setattr(ro, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "CANCELED", "executed_qty": 0.0,
    })
    result = ro._missing_tp_order_state("TEST-USDT", matched_trade, {"tp2"})
    # The unrelated tp1 ambiguity must not poison tp2's independent state.
    assert result["status"] == "safe_to_replace"


def test_manual_exit_order_is_used_as_exact_close_evidence(monkeypatch):
    from event_engine import tracker

    monkeypatch.setattr(tracker, "get_order", lambda symbol, order_id: {
        "status": "ok",
        "order_status": "FILLED",
        "executed_qty": 0.75,
        "avg_price": 98.5,
    })
    price, order_id, executed_qty = tracker._get_filled_manual_exit_from_trade(
        "TEST-USDT",
        {"manual_exit_order_id": "EMERGENCY-MKT-1", "direction": "LONG", "entry_ts": 1_700_000_000_000},
        0.75,
    )
    assert price == pytest.approx(98.5)
    assert order_id == "EMERGENCY-MKT-1"
    assert executed_qty == pytest.approx(0.75)


def test_manual_exit_order_with_partial_quantity_is_not_close_evidence(monkeypatch):
    from event_engine import tracker

    monkeypatch.setattr(tracker, "get_order", lambda symbol, order_id: {
        "status": "ok", "order_status": "FILLED", "executed_qty": 0.5, "avg_price": 98.5,
    })
    result = tracker._get_filled_manual_exit_from_trade(
        "TEST-USDT", {"manual_exit_order_id": "EMERGENCY-MKT-1", "direction": "LONG"}, 0.75,
    )
    assert result == (None, None, None)


def test_symbol_cooldown_matches_canonical_exchange_alias():
    import run_once as ro

    now_ms = 1_800_000_000_000
    latest = {"LIGHTER": now_ms - 60_000}
    assert ro._symbol_on_cooldown("LIT", latest, now_ms, 720) is True
    assert ro._symbol_on_cooldown("LIGHTER-USDT", latest, now_ms, 720) is True


def test_event_workflow_merges_vpn_state_conflicts_and_installs_playwright_os_deps():
    from pathlib import Path

    workflow = Path(".github/workflows/event-engine.yml").read_text(encoding="utf-8")
    assert '"data/timeframe_scan_state.json", "data/vpn_state.json"' in workflow
    assert 'if "data/vpn_state.json" in conflict_paths:' in workflow
    assert "playwright install-deps chromium" in workflow
    assert "playwright install chromium" in workflow
    assert "playwright install --with-deps chromium" not in workflow
