"""Read-only daily reconciliation regression tests; all exchange I/O is stubbed."""
import json
from datetime import datetime, timezone

from event_engine import reconcile_daily as recon
import pytest


def _stub_snapshot(**kwargs):
    return {"status": "ok", "orders": [
        {"symbol": "BTC-USDT", "orderId": "SL-BTC", "type": "STOP_MARKET", "stopPrice": "95.0", "positionSide": "LONG", "origQty": "2.0"},
        {"symbol": "BTC-USDT", "orderId": "TP-BTC", "type": "TAKE_PROFIT_MARKET", "positionSide": "LONG", "origQty": "2.0"},
        {"symbol": "ETH-USDT", "orderId": "SL-ETH", "type": "STOP_MARKET", "stopPrice": "105.0", "positionSide": "SHORT", "origQty": "0.5"},
        {"symbol": "ETH-USDT", "orderId": "TP-ETH", "type": "TAKE_PROFIT_MARKET", "positionSide": "SHORT", "origQty": "0.5"},
    ]}


def _now_ms():
    return int(datetime(2026, 10, 27, 10, 0, tzinfo=timezone.utc).timestamp() * 1000)


def test_daily_reconciliation_detects_position_mismatch_and_persists_health(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-A": {"symbol": "BTC", "direction": "LONG", "remaining_qty": 1.0, "closed": False},
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-A", "symbol": "BTC", "direction": "LONG", "ts": now_ms,
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "BTC-USDT", "positionSide": "LONG", "positionAmt": "2.0",
    }])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", _stub_snapshot)
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [
            {"symbol": "BTC-USDT", "asset": "USDT", "income_type": "REALIZED_PNL", "amount": -1.0},
            {"symbol": "BTC-USDT", "asset": "USDT", "income_type": "TRADING_FEE", "amount": -0.02},
        ],
    })
    alerts = []
    monkeypatch.setattr(recon, "send_detailed", lambda text: alerts.append(text) or {"test": {"sent": True}})

    report = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=True)

    assert report["status"] == "CRITICAL"
    assert any(item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for item in report["discrepancies"])
    assert report["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["BTC-USDT"]["aggregate_net"] == -1.02
    assert "never used to attribute per-position" in report["checks"]["daily_exchange_income_aggregates"]["scope"]
    assert alerts and "CRITICAL" in alerts[0]
    health_rows = (data / "health.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(health_rows) == 1
    assert json.loads(health_rows[0])["status"] == "CRITICAL"


def test_missing_active_state_is_unknown_not_interpreted_as_empty(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "ETH-USDT", "positionSide": "SHORT", "positionAmt": "0.5",
    }])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", _stub_snapshot)
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })
    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert report["checks"]["local_active_state"]["status"] == "UNKNOWN"
    assert not any(item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for item in report["discrepancies"])
    assert any(item["code"] == "LOCAL_ACTIVE_STATE_UNAVAILABLE" for item in report["discrepancies"])


def test_clean_first_run_bootstraps_empty_local_state_only_after_confirmed_flat_exchange(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert report["status"] == "OK"
    assert report["checks"]["runtime_state_initialization"]["status"] == "BOOTSTRAPPED_EMPTY_ACCOUNT"
    assert report["checks"]["local_active_state"]["status"] == "OK"
    assert report["checks"]["trade_journal"]["status"] == "OK"
    assert json.loads((data / "active_trades.json").read_text(encoding="utf-8")) == {}
    assert (data / "trades.jsonl").read_text(encoding="utf-8") == ""
    marker = json.loads((data / "runtime_state_initialized.json").read_text(encoding="utf-8"))
    assert marker["initialized"] is True
    assert marker["reason"] == "confirmed_empty_exchange_snapshot"
    assert not any(item["code"] == "LOCAL_ACTIVE_STATE_UNAVAILABLE" for item in report["discrepancies"])


def test_runtime_state_loss_after_initialization_is_not_silently_bootstrapped(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "runtime_state_initialized.json").write_text(json.dumps({
        "version": 1, "initialized": True, "initialized_at_ts_ms": _now_ms(),
        "reason": "confirmed_empty_exchange_snapshot",
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert report["checks"]["local_active_state"]["status"] == "UNKNOWN"
    assert any(item["code"] == "LOCAL_ACTIVE_STATE_UNAVAILABLE" for item in report["discrepancies"])
    assert not (data / "active_trades.json").exists()


def test_clean_state_is_not_bootstrapped_when_exchange_snapshot_has_live_exposure(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "ETH-USDT", "positionSide": "SHORT", "positionAmt": "0.5",
    }])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: _stub_snapshot())

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert report["checks"]["runtime_state_initialization"]["status"] == "EXPOSURE_WITHOUT_LOCAL_STATE"
    assert report["checks"]["local_active_state"]["status"] == "UNKNOWN"
    assert any(item["code"] == "LOCAL_ACTIVE_STATE_UNAVAILABLE" for item in report["discrepancies"])
    assert not (data / "active_trades.json").exists()
    assert not (data / "trades.jsonl").exists()


def test_runtime_state_is_not_bootstrapped_when_exchange_snapshot_fails(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("exchange unavailable")))

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert report["checks"]["runtime_state_initialization"]["status"] == "UNKNOWN"
    assert report["checks"]["local_active_state"]["status"] == "UNKNOWN"
    assert not (data / "active_trades.json").exists()
    assert not (data / "trades.jsonl").exists()


def test_missing_state_with_prior_successful_reconciliation_evidence_is_state_loss(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    previous = {
        "record_type": "DAILY_RECONCILIATION",
        "checks": {
            "local_active_state": {"status": "OK", "active_event_records": 0},
            "trade_journal": {"status": "OK", "records": 0},
        },
    }
    (data / "health.jsonl").write_text(json.dumps(previous) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert report["checks"]["runtime_state_initialization"]["status"] == "MARKED_EXISTING_STATE"
    assert report["checks"]["local_active_state"]["status"] == "UNKNOWN"
    assert any(item["code"] == "LOCAL_ACTIVE_STATE_UNAVAILABLE" for item in report["discrepancies"])
    assert not (data / "active_trades.json").exists()
    assert not (data / "trades.jsonl").exists()


def test_corrupt_health_history_prevents_empty_state_bootstrap(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "health.jsonl").write_text('{truncated-json\n', encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert report["checks"]["runtime_state_initialization"]["status"] == "MARKED_EXISTING_STATE"
    assert report["checks"]["local_active_state"]["status"] == "UNKNOWN"
    assert any(item["code"] == "LOCAL_ACTIVE_STATE_UNAVAILABLE" for item in report["discrepancies"])
    assert not (data / "active_trades.json").exists()
    assert not (data / "trades.jsonl").exists()


def test_daily_reconciliation_rejects_stop_order_without_positive_trigger_price(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "BTC-USDT", "positionSide": "LONG", "positionAmt": "2.0",
    }])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **k: {"status": "ok", "orders": [{
        "symbol": "BTC-USDT", "orderId": "SL-NO-TRIGGER", "type": "STOP_MARKET", "positionSide": "LONG", "origQty": "2.0",
    }]})
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })
    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)
    matches = [item for item in report["discrepancies"] if item["code"] == "EXCHANGE_STOP_LOSS_NOT_VERIFIED"]
    assert matches
    assert matches[0]["level"] == "CRITICAL"
    assert matches[0]["sl_orders"][0]["trigger_price_valid"] is False
    assert report["status"] == "CRITICAL"


def test_daily_reconciliation_does_not_hide_zero_stop_price_with_conflicting_alias(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "BTC-USDT", "positionSide": "LONG", "positionAmt": "2.0",
    }])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **k: {"status": "ok", "orders": [{
        "symbol": "BTC-USDT", "orderId": "SL-CONFLICT", "type": "STOP_MARKET", "stopPrice": "0",
        "triggerPrice": "95", "positionSide": "LONG", "origQty": "2.0",
    }]})
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })
    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)
    matches = [item for item in report["discrepancies"] if item["code"] == "EXCHANGE_STOP_LOSS_NOT_VERIFIED"]
    assert matches
    assert matches[0]["sl_orders"][0]["trigger_price_valid"] is False
    assert report["status"] == "CRITICAL"


def test_reconciliation_exchange_api_error_is_recorded_and_does_not_raise(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("stub outage")))
    monkeypatch.setattr(recon, "send_detailed", lambda *_: {})

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=True)

    assert report["status"] == "CRITICAL"
    assert report["checks"]["exchange_positions"]["status"] == "ERROR"
    assert any(item["code"] == "EXCHANGE_POSITION_QUERY_FAILED" for item in report["discrepancies"])


def test_unknown_net_attribution_is_not_misclassified_as_failed_close(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_CLOSE", "event_id": "EVT-U", "symbol": "BTC-USDT",
        "direction": "LONG", "closed_ts": now_ms, "exit_reason": "TAKE_PROFIT_FULL",
        "pnl_costs_status": "UNVERIFIED_POSITION_ATTRIBUTION", "net_pnl_usdt": None,
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })
    report = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=False)
    assert not any(item["code"] == "DATA_ERROR_CLOSES_UNRESOLVED" for item in report["discrepancies"])
    assert report["status"] != "CRITICAL"


def test_main_failure_alert_contains_real_newline(tmp_path, monkeypatch):
    from event_engine import reconcile_daily as recon

    alerts = []
    monkeypatch.setattr(recon, "HEALTH_PATH", tmp_path / "health.jsonl")
    monkeypatch.setattr(recon, "run_reconciliation", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(recon, "_append_health", lambda path, report: None)
    monkeypatch.setattr(recon, "send_detailed", lambda message: alerts.append(message))

    assert recon.main() == 0
    assert len(alerts) == 1
    assert "</b>\\n<code>" not in alerts[0]
    assert "</b>\n<code>" in alerts[0]


def test_daily_reconciliation_uses_one_account_wide_open_orders_snapshot(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    positions = [
        {"symbol": "BTC-USDT", "positionSide": "LONG", "positionAmt": "2.0"},
        {"symbol": "ETH-USDT", "positionSide": "SHORT", "positionAmt": "-0.5"},
        {"symbol": "SOL-USDT", "positionSide": "LONG", "positionAmt": "3.0"},
    ]
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: positions)
    calls = []
    def snapshot(**kwargs):
        calls.append(kwargs)
        return {"status": "ok", "orders": _stub_snapshot()["orders"] + [
            {"symbol": "SOL-USDT", "orderId": "SL-SOL", "type": "STOP_MARKET", "stopPrice": "95", "positionSide": "LONG", "origQty": "3"},
            {"symbol": "SOL-USDT", "orderId": "TP-SOL", "type": "TAKE_PROFIT_MARKET", "positionSide": "LONG", "origQty": "3"},
        ]}
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", snapshot)
    monkeypatch.setattr(recon.bingx, "get_open_protection_directional", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not issue per-symbol openOrders calls")))
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {"status": "ok", "complete": True, "records": []})

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)
    assert len(calls) == 1
    assert report["checks"]["exchange_protection"]["positions_checked"] == 3
    assert report["checks"]["exchange_protection"]["source"] == "account_open_orders_snapshot"
    assert not any(item["code"] == "EXCHANGE_PROTECTION_STATE_UNKNOWN" for item in report["discrepancies"])


def test_open_orders_100410_is_aggregated_and_repeat_alert_is_stable(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    positions = [
        {"symbol": "BTC-USDT", "positionSide": "LONG", "positionAmt": "2.0"},
        {"symbol": "ETH-USDT", "positionSide": "SHORT", "positionAmt": "-0.5"},
        {"symbol": "SOL-USDT", "positionSide": "LONG", "positionAmt": "3.0"},
    ]
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: positions)
    timeouts = iter((1793193767293, 1793193767294))
    snapshot_calls = []
    def limited_snapshot(**kwargs):
        snapshot_calls.append(kwargs)
        unblock_ms = next(timeouts)
        return {
            "status": "error", "code": 100410, "rate_limited": True,
            "retry_after_ms": unblock_ms,
            "error": f"openOrders snapshot failed: code=100410:The endpoint trigger frequency limit rule is currently in the disabled period and will be unblocked after {unblock_ms}",
        }
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", limited_snapshot)
    monkeypatch.setattr(recon.bingx, "get_open_protection_directional", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not retry the rate-limited endpoint per symbol")))
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {"status": "ok", "complete": True, "records": []})
    alerts = []
    monkeypatch.setattr(recon, "send_detailed", lambda text: alerts.append(text) or {"chat": {"sent": True}})

    first = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=True)
    second = recon.run_reconciliation(now_ms=_now_ms() + 30_000, data_dir=data, notify=True)
    errors = [item for item in first["discrepancies"] if item["code"] == "EXCHANGE_PROTECTION_STATE_UNKNOWN"]
    assert first["status"] == "CRITICAL"
    assert len(errors) == 1
    assert errors[0]["position_count"] == 3
    assert first["checks"]["exchange_protection"]["status"] == "UNKNOWN"
    assert first["checks"]["exchange_protection"]["retry_after_ms"] == 1793193767293
    assert second["notification"]["status"] == "SUPPRESSED_REPEAT"
    assert len(snapshot_calls) == 2  # one account-level call per reconciliation, never one per position
    assert len(alerts) == 1
    assert "No per-symbol retries were attempted" in alerts[0]


def test_open_orders_snapshot_retries_once_on_non_rate_limit_error_with_fresh_connection(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "BTC-USDT", "positionSide": "LONG", "positionAmt": "1",
    }])
    calls = []
    def snapshot(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {"status": "error", "error": "ReadTimeout", "orders": [], "rate_limited": False}
        return {"status": "ok", "orders": []}
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", snapshot)
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })
    monkeypatch.setattr(recon.time, "sleep", lambda *_: None)

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert len(calls) == 2
    assert calls[0]["timeout_sec"] == 5.0 and calls[0]["retryable"] is False
    assert calls[1]["timeout_sec"] == 5.0 and calls[1]["close_connection"] is True
    assert report["checks"]["exchange_protection"]["status"] in {"OK", "WARNING"}
    assert not any(item["code"] == "EXCHANGE_PROTECTION_STATE_UNKNOWN" for item in report["discrepancies"])


def test_daily_income_reconciliation_retries_once_after_incomplete_timeout(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_CLOSE", "event_id": "EVT-RETRY", "symbol": "BTC-USDT",
        "direction": "LONG", "closed_ts": now_ms, "exit_reason": "STOP_LOSS",
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon, "MAX_INCOME_SYMBOLS", 1)
    monkeypatch.setattr(recon, "INCOME_TIMEOUT_SEC", 3.0)
    monkeypatch.setattr(recon, "INCOME_REQUEST_BUDGET", 4)
    monkeypatch.setattr(recon, "INCOME_RETRIES", 1)
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", _stub_snapshot)
    calls = []
    def income(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {"status": "error", "error": "read timeout", "complete": False, "records": []}
        return {"status": "ok", "complete": True, "records": [
            {"symbol": "BTC-USDT", "asset": "USDT", "income_type": "TRADING_FEE", "amount": -0.01},
        ]}
    monkeypatch.setattr(recon.bingx, "get_income_history", income)
    monkeypatch.setattr(recon.time, "sleep", lambda *_: None)

    report = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=False)

    assert len(calls) == 2
    assert calls[0]["timeout_sec"] == 3.0
    summary = report["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["BTC-USDT"]
    assert summary["status"] == "OK"
    assert summary["attempts"] == 2
    assert summary["trading_fees"] == -0.01
    assert not any(item["code"] == "DAILY_INCOME_QUERY_INCOMPLETE" for item in report["discrepancies"])


def test_income_unexpected_shape_details_are_exposed_in_daily_warning(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-INCOME-SHAPE", "symbol": "BTC",
        "direction": "LONG", "ts": now_ms,
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": []})
    income_calls = []
    def income_unavailable(symbol, *args, **kwargs):
        income_calls.append(symbol)
        return {
            "status": "error", "error": "income_history_unexpected_data_shape", "complete": False,
            "records": [], "shape_fingerprint": "ABC123", "shape_summary": "dict:fields=incomeHistory:dict",
            "response_type": "dict", "response_code": 0, "response_msg": "unexpected response",
            "response_keys": ["code", "data", "msg"], "response_data_type": "NoneType",
        }
    monkeypatch.setattr(recon.bingx, "get_income_history", income_unavailable)
    monkeypatch.setattr(recon, "INCOME_NULL_GRACE_SEC", 0.0)
    alerts = []
    monkeypatch.setattr(recon, "send_detailed", lambda text: alerts.append(text) or {"test": {"sent": True}})
    # A stale environment override must never split the displayed build version
    # from the canonical VERSION file.
    monkeypatch.setenv("DIVERGENCE_BUILD_VERSION", "obsolete-build")

    report = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=True)
    warning = next(item for item in report["discrepancies"] if item["code"] == "DAILY_INCOME_QUERY_INCOMPLETE")
    assert "shape_fingerprint=ABC123" in warning["detail"]
    assert "incomeHistory" in warning["detail"]
    assert "response_data_type\":\"NoneType" in warning["detail"]
    assert warning["response_diagnostics"]["response_code"] == 0
    assert warning["response_diagnostics"]["response_keys"] == ["code", "data", "msg"]
    assert income_calls == ["BTC-USDT", "BTC-USDT", None, None]
    assert "BTC-USDT" in recon._discrepancy_message_detail(warning)
    assert "account_wide_income_unexpected_data_shape" in warning["detail"] or "income_history_unexpected_data_shape" in warning["detail"]
    assert report["build_version"] == recon.APP_VERSION
    assert f"Build: <code>{recon.APP_VERSION}</code>" in alerts[0]


def test_income_null_data_is_pending_during_grace_and_warns_only_after_expiry(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-INCOME-PENDING", "symbol": "BTC",
        "direction": "LONG", "ts": now_ms,
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon, "INCOME_RETRIES", 0)
    monkeypatch.setattr(recon, "INCOME_NULL_GRACE_SEC", 1800.0)
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    null_data = {
        "status": "error", "error": "income_history_unexpected_data_shape", "complete": False,
        "records": [], "shape_fingerprint": "NULL123", "shape_summary": "NoneType",
        "response_type": "dict", "response_code": 0, "response_msg": "",
        "response_keys": ["code", "data", "msg"], "response_data_type": "NoneType",
    }
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: dict(null_data))

    first = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=False)
    first_summary = first["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["BTC-USDT"]
    assert first_summary["status"] == "PENDING"
    assert first_summary["accounting_value"] == "UNKNOWN_NOT_ZERO"
    assert first["checks"]["daily_exchange_income_aggregates"]["status"] == "PENDING"
    assert not any(item["code"] == "DAILY_INCOME_QUERY_INCOMPLETE" for item in first["discrepancies"])
    state_path = data / "reconciliation_income_pending.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["pending"]["2026-10-27|BTC-USDT"]["since_ts_ms"] == now_ms

    second = recon.run_reconciliation(now_ms=now_ms + 10 * 60_000, data_dir=data, notify=False)
    second_summary = second["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["BTC-USDT"]
    assert second_summary["status"] == "PENDING"
    assert second_summary["pending_since_ts_ms"] == now_ms
    assert not any(item["code"] == "DAILY_INCOME_QUERY_INCOMPLETE" for item in second["discrepancies"])

    expired = recon.run_reconciliation(now_ms=now_ms + 1800 * 1000, data_dir=data, notify=False)
    expired_summary = expired["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["BTC-USDT"]
    assert expired_summary["status"] == "ERROR"
    assert expired_summary["accounting_value"] == "UNKNOWN_NOT_ZERO"
    warning = next(item for item in expired["discrepancies"] if item["code"] == "DAILY_INCOME_QUERY_INCOMPLETE")
    assert "null_data_pending_for_sec=1800" in warning["detail"]
    assert expired["checks"]["daily_income_pending_state"]["status"] == "WARNING"
    assert expired["checks"]["daily_income_pending_state"]["expired_symbols"] == ["BTC-USDT"]

    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [], "query_scope": "SYMBOL",
    })
    recovered = recon.run_reconciliation(now_ms=now_ms + 1900 * 1000, data_dir=data, notify=False)
    recovered_summary = recovered["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["BTC-USDT"]
    assert recovered_summary["status"] == "OK"
    assert not any(item["code"] == "DAILY_INCOME_QUERY_INCOMPLETE" for item in recovered["discrepancies"])
    assert json.loads(state_path.read_text(encoding="utf-8"))["pending"] == {}


def test_income_null_pending_state_write_failure_does_not_silence_warning(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-INCOME-WRITE-FAIL", "symbol": "BTC",
        "direction": "LONG", "ts": now_ms,
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon, "INCOME_RETRIES", 0)
    monkeypatch.setattr(recon, "INCOME_NULL_GRACE_SEC", 1800.0)
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "error", "error": "income_history_unexpected_data_shape", "complete": False,
        "records": [], "response_code": 0, "response_data_type": "NoneType",
        "response_keys": ["code", "data", "msg"],
    })
    monkeypatch.setattr(recon, "_save_income_pending_state", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))

    report = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=False)

    codes = [item["code"] for item in report["discrepancies"]]
    assert "DAILY_INCOME_PENDING_STATE_UNAVAILABLE" in codes
    assert "DAILY_INCOME_QUERY_INCOMPLETE" in codes
    summary = report["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["BTC-USDT"]
    assert summary["status"] == "ERROR"
    assert summary["accounting_value"] == "UNKNOWN_NOT_ZERO"
    assert not any(item["status"] == "PENDING" for item in report["checks"]["daily_exchange_income_aggregates"]["symbols_checked"].values())


def test_corrupt_income_pending_state_fails_closed_without_overwrite(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-INCOME-CORRUPT", "symbol": "BTC",
        "direction": "LONG", "ts": now_ms,
    }) + "\n", encoding="utf-8")
    pending_path = data / "reconciliation_income_pending.json"
    original = b'{"version":99,"pending":{}}'
    pending_path.write_bytes(original)
    monkeypatch.setattr(recon, "INCOME_RETRIES", 0)
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "error", "error": "income_history_unexpected_data_shape", "complete": False,
        "records": [], "response_code": 0, "response_data_type": "NoneType",
        "response_keys": ["code", "data", "msg"],
    })

    report = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=False)

    codes = {item["code"] for item in report["discrepancies"]}
    assert "DAILY_INCOME_PENDING_STATE_UNAVAILABLE" in codes
    assert "DAILY_INCOME_QUERY_INCOMPLETE" in codes
    assert pending_path.read_bytes() == original


def test_position_symbol_canonicalization_keeps_trump_and_sol_separate(monkeypatch):
    from event_engine import bingx

    catalog = {
        "TRUMP-USDT": {"symbol": "TRUMP-USDT", "displayName": "TRUMP-USDT"},
        "SOL-USDT": {"symbol": "SOL-USDT", "displayName": "SOL-USDT"},
    }
    monkeypatch.setattr(bingx, "CACHE", {
        "ts": 1_800_000_000.0,
        "data": catalog,
        "by_display_name": {},
    })

    assert recon._canonical_position_symbol("TRUMP") == "TRUMP-USDT"
    assert recon._canonical_position_symbol("TRUMPUSDT") == "TRUMP-USDT"
    assert recon._canonical_position_symbol("TRUMP-USDT") == "TRUMP-USDT"
    assert recon._canonical_position_symbol("SOL") == "SOL-USDT"
    assert recon._canonical_position_symbol("SOL-USDT") == "SOL-USDT"

    # Historical/unknown spellings are unresolved keys, never aliases for
    # either currently supported instrument.
    assert recon._canonical_position_symbol("TRUMPSOL-USDT") == "TRUMPSOL-USDT"
    assert recon._canonical_position_symbol("TRUMPSOLUSDT") == "TRUMPSOL-USDT"
    assert recon._canonical_position_symbol("TRUMP-SOL-USDT") == "TRUMP-SOL-USDT"


def test_bingx_display_name_is_canonicalized_from_loaded_contract_catalog(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "CACHE", {
        "ts": 1_800_000_000.0,
        "data": {"NIULAI-USDT": {"symbol": "NIULAI-USDT", "displayName": "牛来"}},
        "by_display_name": {"牛来": {"symbol": "NIULAI-USDT", "displayName": "牛来"}},
    })

    assert recon._canonical_position_symbol("牛来") == "NIULAI-USDT"
    assert recon._canonical_position_symbol("牛来-USDT") == "NIULAI-USDT"
    assert recon._canonical_position_symbol("NIULAI-USDT") == "NIULAI-USDT"


def test_reconciliation_loads_catalog_once_to_match_display_name_and_api_symbol(tmp_path, monkeypatch):
    from event_engine import bingx

    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-NIULAI": {
            "symbol": "牛来", "direction": "SHORT", "remaining_qty": 144.4,
            "closed": False,
            "sl_order": {"order_id": "SL-N", "stop_price": 0.074, "qty": 144.4},
            "tp_orders": [{"leg": "tp1", "order_id": "TP-N", "price": 0.066, "qty": 144.4}],
        },
    }, ensure_ascii=False), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")

    catalog_calls = []
    def load_catalog():
        catalog_calls.append(True)
        bingx.CACHE.update(
            ts=1_800_000_000.0,
            data={"NIULAI-USDT": {"symbol": "NIULAI-USDT", "displayName": "牛来"}},
            by_display_name={"牛来": {"symbol": "NIULAI-USDT", "displayName": "牛来"}},
        )
        return bingx.CACHE["data"]

    monkeypatch.setattr(recon.bingx, "contracts", load_catalog)
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "NIULAI-USDT", "positionSide": "SHORT", "positionAmt": "144.4",
    }])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": [
        {"symbol": "NIULAI-USDT", "orderId": "SL-N", "type": "STOP_MARKET", "stopPrice": "0.074", "positionSide": "SHORT", "side": "BUY", "origQty": "144.4"},
        {"symbol": "NIULAI-USDT", "orderId": "TP-N", "type": "TAKE_PROFIT_MARKET", "stopPrice": "0.066", "positionSide": "SHORT", "side": "BUY", "origQty": "144.4"},
    ]})
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert catalog_calls == [True]
    assert report["checks"]["bingx_contract_catalog"]["status"] == "OK"
    assert not any(item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for item in report["discrepancies"])
    assert report["checks"]["exchange_positions"]["active_position_keys"] == 1




def test_reconciliation_keeps_non_latin_identity_unknown_if_catalog_cannot_resolve(tmp_path, monkeypatch):
    from event_engine import bingx

    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-NIULAI": {"symbol": "牛来", "direction": "SHORT", "remaining_qty": 144.4, "closed": False},
    }, ensure_ascii=False), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(bingx, "CACHE", {"ts": 0, "data": {}, "by_display_name": {}})
    catalog_calls = []
    monkeypatch.setattr(recon.bingx, "contracts", lambda: catalog_calls.append(True) or {})
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "NIULAI-USDT", "positionSide": "SHORT", "positionAmt": -144.4,
    }])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": []})
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert catalog_calls == [True]
    assert any(item["code"] == "POSITION_SYMBOL_IDENTITY_UNRESOLVED" for item in report["discrepancies"])
    assert not any(item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for item in report["discrepancies"])
    assert report["checks"]["exchange_protection"]["by_position"]["NIULAI-USDT:SHORT"]["status"] == "UNKNOWN"



def test_catalog_unavailable_does_not_hide_unmatched_ascii_position(tmp_path, monkeypatch):
    from event_engine import bingx

    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-LOCAL": {"symbol": "LOCALCOIN", "direction": "SHORT", "remaining_qty": 2.0, "closed": False},
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(bingx, "CACHE", {"ts": 0, "data": {}, "by_display_name": {}})
    monkeypatch.setattr(recon.bingx, "contracts", lambda: {})
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "OTHERCOIN-USDT", "positionSide": "SHORT", "positionAmt": -2.0,
    }])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": []})
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert any(item["code"] == "POSITION_SYMBOL_CATALOG_UNAVAILABLE" for item in report["discrepancies"])
    mismatch = [item for item in report["discrepancies"] if item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH"]
    assert len(mismatch) == 2
    assert {item["symbol"] for item in mismatch} == {"LOCALCOIN-USDT", "OTHERCOIN-USDT"}


def test_active_local_positions_excludes_confirmed_closed_lifecycle_records():
    active = {
        "LIVE": {"symbol": "BTC", "direction": "SHORT", "remaining_qty": 2.0, "closed": False},
        "CLEANUP": {"symbol": "ETH", "direction": "SHORT", "remaining_qty": 0.5,
                    "closed": False, "close_cleanup_pending": True},
        "NOTIFY": {"symbol": "ADA", "direction": "LONG", "remaining_qty": 13.0,
                   "closed": False, "close_notification_pending": True},
        "JOURNAL": {"symbol": "DOT", "direction": "SHORT", "remaining_qty": 7.8,
                    "closed": False, "close_journal_pending": True},
        "GONE": {"symbol": "LTC", "direction": "SHORT", "remaining_qty": 0.1,
                 "closed": False, "position_gone_confirmation": {"status": "CONFIRMED"}},
        "QUARANTINE": {"symbol": "XRP", "direction": "SHORT", "remaining_qty": 0.0,
                       "closed": False, "protection_cleanup_only": True},
    }

    positions, errors = recon._active_local_positions(active)

    assert positions == {("BTC-USDT", "SHORT"): 2.0}
    assert errors == []
    assert len(recon._post_close_lifecycle_pending(active)) == 5


def test_daily_reconciliation_classifies_exact_unapplied_tp_fill_as_warning(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-HBAR": {
            "symbol": "HBAR", "direction": "SHORT", "remaining_qty": 139.0,
            "initial_qty": 139.0, "closed": False, "tp_filled_qty": {},
            "tp_orders": [
                {"leg": "tp1", "order_id": "TP1-HBAR"},
                {"leg": "tp2", "order_id": "TP2-HBAR"},
            ],
            "sl_order": {"order_id": "SL-HBAR"},
        },
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "SYMBOL_MAP", {})
    position_reads = []
    def read_positions(**kwargs):
        position_reads.append(kwargs)
        return [{"symbol": "HBAR-USDT", "positionSide": "SHORT", "positionAmt": -104.0}]
    monkeypatch.setattr(recon.bingx, "get_positions", read_positions)
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": [
        {"symbol": "HBAR-USDT", "orderId": "SL-HBAR", "type": "STOP_MARKET", "stopPrice": "0.08",
         "positionSide": "SHORT", "origQty": "104"},
        {"symbol": "HBAR-USDT", "orderId": "TP2-HBAR", "type": "TAKE_PROFIT_MARKET",
         "positionSide": "SHORT", "origQty": "104"},
    ]})
    def read_order(symbol, order_id, **kwargs):
        assert kwargs.get("timeout_sec", 0) <= recon.TRACKER_FILL_ORDER_TIMEOUT_SEC
        return {
            "status": "ok", "order_id": order_id,
            "order_status": "FILLED" if order_id == "TP1-HBAR" else "NEW",
            "executed_qty": 35.0 if order_id == "TP1-HBAR" else 0.0,
            "avg_price": 0.06839 if order_id == "TP1-HBAR" else 0.0,
        }
    monkeypatch.setattr(recon.bingx, "get_order", read_order)
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert not any(item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for item in report["discrepancies"])
    pending = [item for item in report["discrepancies"] if item["code"] == "TRACKER_EXIT_FILL_PENDING"]
    assert len(pending) == 1
    assert pending[0]["confirmed_unapplied_fill_qty"] == 35.0
    assert pending[0]["local_qty"] == 139.0
    assert pending[0]["exchange_qty"] == 104.0
    assert pending[0]["fill_evidence"][0]["order_id"] == "TP1-HBAR"
    assert pending[0]["fill_evidence"][0]["avg_price_available"] is True
    assert "avgPrice=present" in recon._discrepancy_message_detail(pending[0])
    assert len(position_reads) == 2  # the post-fill evidence must be checked against a fresh position snapshot
    assert report["checks"]["tracker_exit_fill_reconciliation"]["position_refresh_status"] == "OK"
    assert report["status"] == "WARNING"


def test_daily_reconciliation_keeps_critical_when_confirmed_tp_fill_does_not_explain_delta(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-HBAR": {
            "symbol": "HBAR", "direction": "SHORT", "remaining_qty": 139.0,
            "closed": False, "tp_filled_qty": {},
            "tp_orders": [{"leg": "tp1", "order_id": "TP1-HBAR"}],
        },
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "SYMBOL_MAP", {})
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "HBAR-USDT", "positionSide": "SHORT", "positionAmt": -104.0,
    }])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": [
        {"symbol": "HBAR-USDT", "orderId": "SL-HBAR", "type": "STOP_MARKET", "stopPrice": "0.08",
         "positionSide": "SHORT", "origQty": "104"},
        {"symbol": "HBAR-USDT", "orderId": "TP-HBAR", "type": "TAKE_PROFIT_MARKET",
         "positionSide": "SHORT", "origQty": "104"},
    ]})
    monkeypatch.setattr(recon.bingx, "get_order", lambda *_a, **_k: {
        "status": "ok", "order_status": "FILLED", "executed_qty": 25.0,
    })
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    mismatch = [item for item in report["discrepancies"] if item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH"]
    assert len(mismatch) == 1
    assert mismatch[0]["level"] == "CRITICAL"
    assert mismatch[0]["confirmed_unapplied_fill_qty"] == 25.0
    assert report["status"] == "CRITICAL"


def test_pending_exit_fill_evidence_does_not_start_request_below_transport_minimum(tmp_path, monkeypatch):
    active = {
        "EVT-HBAR": {
            "symbol": "HBAR", "direction": "SHORT", "remaining_qty": 139.0,
            "closed": False, "tp_filled_qty": {},
            "tp_orders": [{"leg": "tp1", "order_id": "TP1-HBAR"}],
        },
    }
    queried = []
    monkeypatch.setattr(recon.bingx, "get_order", lambda *a, **k: queried.append((a, k)))
    monkeypatch.setattr(recon.time, "monotonic", lambda: 100.0)
    state = {
        "queries_used": 0,
        "query_budget": 5,
        "started_monotonic": 100.0,
        "time_budget_sec": 0.5,
    }

    qty, evidence, exhausted = recon._pending_exit_fill_evidence(
        active, ("HBAR-USDT", "SHORT"), 35.0, state,
    )

    assert qty == 0.0
    assert evidence == []
    assert exhausted is True
    assert state["queries_used"] == 0
    assert queried == []



def test_pending_exit_fill_evidence_accepts_rest_partiallyfilled_status(monkeypatch):
    active = {
        "EVT-REST": {
            "symbol": "HBAR", "direction": "SHORT", "remaining_qty": 1.0,
            "closed": False, "tp_filled_qty": {}, "tp_filled_qty_by_order": {"TP-REST": 0.2},
            "tp_orders": [{"leg": "tp1", "order_id": "TP-REST", "qty": 1.0}],
        },
    }
    monkeypatch.setattr(recon.bingx, "get_order", lambda *_a, **_k: {
        "status": "ok", "order_id": "TP-REST", "order_status": "PARTIALLYFILLED", "executed_qty": 0.5,
        "avg_price": 99.0, "orig_qty": 1.0,
    })
    monkeypatch.setattr(recon.time, "monotonic", lambda: 10.0)
    state = {"queries_used": 0, "query_budget": 5, "started_monotonic": 10.0, "time_budget_sec": 10.0}
    qty, evidence, exhausted = recon._pending_exit_fill_evidence(
        active, ("HBAR-USDT", "SHORT"), 0.3, state,
    )
    assert qty == pytest.approx(0.3)
    assert evidence[0]["order_status"] == "PARTIALLY_FILLED"
    assert evidence[0]["unapplied_fill_qty"] == pytest.approx(0.3)
    assert exhausted is False

def test_daily_reconciliation_keeps_critical_when_fresh_position_read_disagrees_with_fill(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-HBAR": {
            "symbol": "HBAR", "direction": "SHORT", "remaining_qty": 139.0,
            "closed": False, "tp_filled_qty": {},
            "tp_orders": [{"leg": "tp1", "order_id": "TP1-HBAR"}],
        },
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "SYMBOL_MAP", {})
    position_reads = iter((
        [{"symbol": "HBAR-USDT", "positionSide": "SHORT", "positionAmt": -104.0}],
        [{"symbol": "HBAR-USDT", "positionSide": "SHORT", "positionAmt": -100.0}],
    ))
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: next(position_reads))
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": []})
    monkeypatch.setattr(recon.bingx, "get_order", lambda *_a, **_k: {
        "status": "ok", "order_status": "FILLED", "executed_qty": 35.0,
    })
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    mismatch = [item for item in report["discrepancies"] if item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH"]
    assert len(mismatch) == 1
    assert mismatch[0]["level"] == "CRITICAL"
    assert mismatch[0]["confirmed_unapplied_fill_qty"] == 35.0
    assert mismatch[0]["exchange_qty"] == 100.0
    assert "latest exchange position" in mismatch[0]["detail"]
    assert report["checks"]["tracker_exit_fill_reconciliation"]["position_refresh_status"] == "OK"


def test_daily_reconciliation_keeps_critical_when_post_fill_position_refresh_fails(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-HBAR": {
            "symbol": "HBAR", "direction": "SHORT", "remaining_qty": 139.0,
            "closed": False, "tp_filled_qty": {},
            "tp_orders": [{"leg": "tp1", "order_id": "TP1-HBAR"}],
        },
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "SYMBOL_MAP", {})
    position_reads = iter((
        [{"symbol": "HBAR-USDT", "positionSide": "SHORT", "positionAmt": -104.0}],
        RuntimeError("position endpoint unavailable during refresh"),
    ))

    def read_positions(**kwargs):
        value = next(position_reads)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(recon.bingx, "get_positions", read_positions)
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": []})
    monkeypatch.setattr(recon.bingx, "get_order", lambda *_a, **_k: {
        "status": "ok", "order_status": "FILLED", "executed_qty": 35.0,
    })
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    mismatch = [item for item in report["discrepancies"] if item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH"]
    assert len(mismatch) == 1
    assert mismatch[0]["level"] == "CRITICAL"
    assert mismatch[0]["position_refresh_error"].startswith("RuntimeError:")
    assert report["checks"]["tracker_exit_fill_reconciliation"]["position_refresh_status"] == "ERROR"
    assert report["status"] == "CRITICAL"


def test_daily_reconciliation_classifies_filled_break_even_stop_as_pending_exit(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-STRK": {
            "symbol": "STRK", "direction": "SHORT", "remaining_qty": 174.094,
            "closed": False, "tp_filled_qty": {"tp1": 58.032},
            "tp_orders": [{"leg": "tp1", "order_id": "TP1-STRK"}],
            "sl_order": {"order_id": "BE-SL-STRK"},
        },
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "SYMBOL_MAP", {})
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": []})
    queried = []
    def order_lookup(symbol, order_id, **kwargs):
        queried.append(order_id)
        if order_id == "TP1-STRK":
            return {"status": "ok", "order_status": "FILLED", "executed_qty": 58.032}
        if order_id == "BE-SL-STRK":
            return {"status": "ok", "order_status": "FILLED", "executed_qty": 174.094}
        return {"status": "error"}
    monkeypatch.setattr(recon.bingx, "get_order", order_lookup)
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    pending = [item for item in report["discrepancies"] if item["code"] == "TRACKER_EXIT_FILL_PENDING"]
    assert len(pending) == 1
    assert pending[0]["confirmed_unapplied_fill_qty"] == 174.094
    assert [item["source"] for item in pending[0]["fill_evidence"]] == ["SL"]
    assert queried == ["TP1-STRK", "BE-SL-STRK"]
    assert not any(item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for item in report["discrepancies"])


def test_entry_resolution_quarantine_is_not_mistaken_for_confirmed_close():
    active = {
        "ENTRY_PENDING": {
            "symbol": "XRP", "direction": "SHORT", "remaining_qty": 1.0,
            "closed": False, "entry_order_resolution_pending": True,
            "close_cleanup_pending": True,
        },
    }
    positions, errors = recon._active_local_positions(active)
    assert positions == {("XRP-USDT", "SHORT"): 1.0}
    assert errors == []


def test_daily_reconciliation_keeps_close_lifecycle_visible_without_counting_as_position(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-CLOSED": {
            "symbol": "LTC", "direction": "SHORT", "remaining_qty": 0.1,
            "closed": False, "close_cleanup_pending": True,
        },
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "SYMBOL_MAP", {})
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": []})
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert report["checks"]["local_active_state"]["active_position_keys"] == 0
    assert report["checks"]["local_active_state"]["post_close_lifecycle_pending_records"] == 1
    assert not any(item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for item in report["discrepancies"])
    assert any(item["code"] == "LOCAL_CLOSE_LIFECYCLE_PENDING" for item in report["discrepancies"])
    assert report["status"] == "WARNING"


def test_daily_reconciliation_respects_bounded_tracker_order_query_budget(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-HBAR": {
            "symbol": "HBAR", "direction": "SHORT", "remaining_qty": 139.0,
            "closed": False, "tp_filled_qty": {},
            "tp_orders": [
                {"leg": "tp2", "order_id": "TP2-HBAR"},
                {"leg": "tp1", "order_id": "TP1-HBAR"},
            ],
        },
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(recon, "MAX_TRACKER_FILL_ORDER_QUERIES", 1)
    monkeypatch.setattr(recon.bingx, "SYMBOL_MAP", {})
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [{
        "symbol": "HBAR-USDT", "positionSide": "SHORT", "positionAmt": -104.0,
    }])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {"status": "ok", "orders": [
        {"symbol": "HBAR-USDT", "orderId": "SL-HBAR", "type": "STOP_MARKET", "stopPrice": "0.08",
         "positionSide": "SHORT", "origQty": "104"},
        {"symbol": "HBAR-USDT", "orderId": "TP2-HBAR", "type": "TAKE_PROFIT_MARKET",
         "positionSide": "SHORT", "origQty": "104"},
    ]})
    queried = []
    def order_lookup(symbol, order_id, **kwargs):
        queried.append(order_id)
        return {"status": "ok", "order_status": "NEW", "executed_qty": 0.0}
    monkeypatch.setattr(recon.bingx, "get_order", order_lookup)
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert queried == ["TP1-HBAR"]
    assert report["checks"]["tracker_exit_fill_reconciliation"]["order_queries_used"] == 1
    assert any(item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for item in report["discrepancies"])
    mismatch = next(item for item in report["discrepancies"] if item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH")
    assert "budget was exhausted" in mismatch["detail"]


def test_daily_income_does_not_fallback_for_nonzero_code_even_when_data_is_null(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-BTC", "symbol": "BTC",
        "direction": "LONG", "ts": now_ms,
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon, "MAX_INCOME_SYMBOLS", 1)
    monkeypatch.setattr(recon, "INCOME_RETRIES", 0)
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", _stub_snapshot)
    calls = []
    def income(symbol, *args, **kwargs):
        calls.append(symbol)
        return {"status": "error", "complete": False, "records": [],
                "error": "100410", "response_code": 100410, "response_data_type": "NoneType"}
    monkeypatch.setattr(recon.bingx, "get_income_history", income)
    report = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=False)
    assert calls == ["BTC-USDT"]
    summary = report["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["BTC-USDT"]
    assert summary["status"] != "OK"
    assert any(item["code"] == "DAILY_INCOME_QUERY_INCOMPLETE" for item in report["discrepancies"])


def test_daily_income_uses_one_account_wide_fallback_and_filters_by_real_symbol(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-BTC", "symbol": "BTC",
        "direction": "LONG", "ts": now_ms,
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon, "MAX_INCOME_SYMBOLS", 1)
    monkeypatch.setattr(recon, "INCOME_RETRIES", 1)
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", _stub_snapshot)
    calls = []

    def income(symbol, *args, **kwargs):
        calls.append(symbol)
        if symbol is not None or calls.count(None) == 1:
            return {
                "status": "error", "complete": False, "records": [],
                "error": "income_history_unexpected_data_shape",
                "response_data_type": "NoneType", "response_code": 0,
                "response_keys": ["code", "data", "msg"],
            }
        return {
            "status": "ok", "complete": True, "symbol": None,
            "query_scope": "ACCOUNT_WIDE", "records": [
                {"symbol": "BTC-USDT", "asset": "USDT", "income_type": "TRADING_FEE", "amount": -0.12, "time": now_ms},
                {"symbol": "ETH-USDT", "asset": "USDT", "income_type": "TRADING_FEE", "amount": -5.0, "time": now_ms},
                {"symbol": "", "asset": "USDT", "income_type": "TRANSFER", "amount": 100.0, "time": now_ms},
            ],
        }

    monkeypatch.setattr(recon.bingx, "get_income_history", income)
    report = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=False)

    assert calls == ["BTC-USDT", "BTC-USDT", None, None]
    summary = report["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["BTC-USDT"]
    assert summary["status"] == "OK"
    assert summary["trading_fees"] == pytest.approx(-0.12)
    assert summary["source_scope"].startswith("ACCOUNT_WIDE_FILTERED_BY_SYMBOL")
    assert not any(item["code"] == "DAILY_INCOME_QUERY_INCOMPLETE" for item in report["discrepancies"])


def test_unresolved_data_error_from_previous_utc_day_remains_critical_with_recovery_detail(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = int(datetime(2026, 11, 6, 11, 0, tzinfo=timezone.utc).timestamp() * 1000)
    previous_day_close = int(datetime(2026, 11, 5, 19, 0, tzinfo=timezone.utc).timestamp() * 1000)
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_CLOSE", "event_id": "EVT-VIRTUAL", "symbol": "VIRTUAL",
        "direction": "SHORT", "closed_ts": previous_day_close, "exit_reason": "DATA_ERROR",
        "data_error": "close_fill_not_confirmed", "exit_order_ids": ["SL-REPLACED"],
        "fill_history_recovery": {
            "status": "PENDING", "attempts": 4,
            "last_error": "incomplete_close_fills:4.235/16.94", "next_retry_ts": now_ms + 1000,
        },
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", _stub_snapshot)
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=False)

    item = next(x for x in report["discrepancies"] if x["code"] == "DATA_ERROR_CLOSES_UNRESOLVED")
    assert item["count"] == 1
    assert item["trades"][0]["symbol"] == "VIRTUAL"
    assert item["trades"][0]["fill_history_recovery"]["last_error"].startswith("incomplete_close_fills")
    detail = recon._discrepancy_message_detail(item)
    assert "VIRTUAL SHORT" in detail
    assert "EVT-VIRTUAL" in detail
    assert "incomplete_close_fills" in detail
    assert report["status"] == "CRITICAL"


def test_empty_exchange_snapshot_with_local_active_position_is_rechecked_and_protection_is_unknown(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-BTC": {
            "symbol": "BTC", "direction": "LONG", "remaining_qty": 2.0,
            "initial_qty": 2.0, "closed": False, "tp_filled_qty": {},
            "tp_orders": [], "sl_order": {"order_id": "SL-BTC"},
        },
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-BTC", "symbol": "BTC",
        "direction": "LONG", "ts": _now_ms(),
    }) + "\n", encoding="utf-8")

    reads = []
    def read_positions(**kwargs):
        diag = kwargs.get("diagnostics")
        reads.append(1)
        if isinstance(diag, dict):
            diag.update({
                "http_status": 200, "response_code": 0, "response_msg": "",
                "response_data_type": "list", "request_elapsed_ms": len(reads),
            })
        return []

    open_order_calls = []
    monkeypatch.setattr(recon.bingx, "get_positions", read_positions)
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: open_order_calls.append(1) or {
        "status": "ok", "orders": [
            {"symbol": "BTC-USDT", "orderId": "SL-BTC", "type": "STOP_MARKET", "stopPrice": "90",
             "positionSide": "LONG", "origQty": "2"},
            {"symbol": "BTC-USDT", "orderId": "TP-BTC", "type": "TAKE_PROFIT_MARKET",
             "positionSide": "LONG", "origQty": "2"},
        ],
    })
    monkeypatch.setattr(recon.bingx, "get_order", lambda *a, **k: {
        "status": "ok", "order_status": "NEW", "executed_qty": 0.0,
    })
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert len(reads) == 3
    assert len(open_order_calls) == 1
    exchange = report["checks"]["exchange_positions"]
    assert exchange["status"] == "UNKNOWN"
    assert exchange["empty_snapshot_recheck"] == "EMPTY_CONFIRMED"
    assert exchange["first_snapshot_diagnostics"]["http_status"] == 200
    assert exchange["retry_snapshot_diagnostics"][0]["response_code"] == 0
    assert report["checks"]["exchange_protection"]["status"] == "UNKNOWN"
    assert report["checks"]["exchange_protection"]["positions_checked"] == 1
    visible = report["checks"]["exchange_protection"]["by_position"]["BTC-USDT:LONG"]
    assert visible["status"] == "UNKNOWN"
    assert visible["visible_sl_orders"][0]["order_id"] == "SL-BTC"
    assert any(x["code"] == "EXCHANGE_POSITION_SNAPSHOT_EMPTY_WITH_LOCAL_ACTIVE_STATE" for x in report["discrepancies"])
    assert not any(x["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for x in report["discrepancies"])
    critical = next(x for x in report["discrepancies"] if x["code"] == "EXCHANGE_POSITION_SNAPSHOT_EMPTY_WITH_LOCAL_ACTIVE_STATE")
    assert critical["unconfirmed_position_count"] == 1
    assert "first_snapshot" not in critical and "second_snapshot" not in critical

    # Volatile request timings belong in checks, not the alert fingerprint.
    second_report = recon.run_reconciliation(now_ms=_now_ms() + 1000, data_dir=data, notify=False)
    assert second_report["checks"]["exchange_positions"]["first_snapshot_diagnostics"]["request_elapsed_ms"] != exchange["first_snapshot_diagnostics"]["request_elapsed_ms"]
    assert recon._alert_signature(report["discrepancies"]) == recon._alert_signature(second_report["discrepancies"])


def test_empty_first_exchange_snapshot_recovers_on_second_read_and_uses_second_snapshot(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-BTC": {
            "symbol": "BTC", "direction": "LONG", "remaining_qty": 2.0,
            "closed": False, "tp_orders": [], "sl_order": {"order_id": "SL-BTC"},
        },
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-BTC", "symbol": "BTC",
        "direction": "LONG", "ts": _now_ms(),
    }) + "\n", encoding="utf-8")
    reads = iter(([], [{"symbol": "BTC-USDT", "positionSide": "LONG", "positionAmt": "2"}]))
    calls = []
    def read_positions(**kwargs):
        calls.append(1)
        return next(reads)
    monkeypatch.setattr(recon.bingx, "get_positions", read_positions)
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", _stub_snapshot)
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })
    alerts = []
    monkeypatch.setattr(recon, "send_detailed", lambda message: alerts.append(message) or {"test": {"sent": True}})

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=True)

    assert len(calls) == 2
    assert alerts == []
    assert report["checks"]["exchange_positions"]["status"] == "OK"
    assert report["checks"]["exchange_positions"]["empty_snapshot_recheck"] == "RECOVERED_NONEMPTY"
    assert report["checks"]["exchange_positions"]["active_position_keys"] == 1
    recovered = next(x for x in report["discrepancies"] if x["code"] == "EXCHANGE_POSITION_EMPTY_SNAPSHOT_RECOVERED")
    assert recovered["level"] == "INFO"
    assert report["status"] == "OK"
    assert any(x["code"] == "EXCHANGE_POSITION_EMPTY_SNAPSHOT_RECOVERED" for x in report["discrepancies"])
    assert not any(x["code"] == "EXCHANGE_POSITION_SNAPSHOT_EMPTY_WITH_LOCAL_ACTIVE_STATE" for x in report["discrepancies"])
    assert not any(x["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for x in report["discrepancies"])


def test_empty_exchange_snapshot_second_read_error_keeps_position_and_protection_unknown(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "active_trades.json").write_text(json.dumps({
        "EVT-BTC": {
            "symbol": "BTC", "direction": "LONG", "remaining_qty": 2.0,
            "closed": False, "tp_orders": [], "sl_order": {"order_id": "SL-BTC"},
        },
    }), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")
    calls = {"n": 0}
    def read_positions(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return []
        raise RuntimeError("temporary second-read failure")
    monkeypatch.setattr(recon.bingx, "get_positions", read_positions)
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", _stub_snapshot)
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert calls["n"] == 2
    assert report["checks"]["exchange_positions"]["status"] == "UNKNOWN"
    assert report["checks"]["exchange_positions"]["empty_snapshot_recheck"] == "ERROR"
    assert report["checks"]["exchange_protection"]["status"] == "UNKNOWN"
    assert any(x["code"] == "EXCHANGE_POSITION_EMPTY_SNAPSHOT_UNCONFIRMED" for x in report["discrepancies"])
    assert not any(x["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for x in report["discrepancies"])


def test_confirmed_empty_exchange_snapshot_aggregates_all_local_positions_without_zero_qty_claims(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    symbols = [f"COIN{i:02d}" for i in range(17)]
    active = {
        f"EVT-{symbol}": {
            "symbol": symbol, "direction": "SHORT", "remaining_qty": float(i + 1),
            "initial_qty": float(i + 1), "closed": False,
            "tp_orders": [], "sl_order": {},
        }
        for i, symbol in enumerate(symbols)
    }
    (data / "active_trades.json").write_text(json.dumps(active), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")

    reads = []
    def read_positions(**kwargs):
        reads.append(1)
        if isinstance(kwargs.get("diagnostics"), dict):
            kwargs["diagnostics"].update({
                "http_status": 200, "response_code": 0,
                "response_data_type": "list", "api_rows": 0,
            })
        return []

    monkeypatch.setattr(recon.bingx, "get_positions", read_positions)
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {
        "status": "ok", "orders": [],
    })
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert len(reads) == 3
    assert report["checks"]["exchange_positions"]["status"] == "UNKNOWN"
    assert report["checks"]["exchange_protection"]["status"] == "UNKNOWN"
    assert report["checks"]["exchange_protection"]["positions_checked"] == 17
    assert not any(item["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH" for item in report["discrepancies"])
    critical = [item for item in report["discrepancies"] if item["code"] == "EXCHANGE_POSITION_SNAPSHOT_EMPTY_WITH_LOCAL_ACTIVE_STATE"]
    assert len(critical) == 1
    assert critical[0]["local_position_count"] == 17
    assert critical[0]["unconfirmed_position_count"] == 17
    detail = recon._discrepancy_message_detail(critical[0])
    assert "17 local position(s)" in detail
    assert "+13 more" in detail


def test_later_post_fill_snapshot_recovers_after_two_empty_reads_and_checks_remaining_positions(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    active = {
        "EVT-BTC": {
            "symbol": "BTC", "direction": "SHORT", "remaining_qty": 2.0,
            "initial_qty": 2.0, "closed": False, "tp_filled_qty": {},
            "tp_orders": [{"leg": "tp1", "order_id": "TP-BTC"}],
            "sl_order": {"order_id": "SL-BTC"},
        },
        "EVT-ETH": {
            "symbol": "ETH", "direction": "LONG", "remaining_qty": 3.0,
            "initial_qty": 3.0, "closed": False, "tp_filled_qty": {},
            "tp_orders": [], "sl_order": {"order_id": "SL-ETH"},
        },
    }
    (data / "active_trades.json").write_text(json.dumps(active), encoding="utf-8")
    (data / "trades.jsonl").write_text("", encoding="utf-8")

    reads = []
    def read_positions(**kwargs):
        reads.append(1)
        if len(reads) <= 3:
            return []
        return [{"symbol": "ETH-USDT", "positionSide": "LONG", "positionAmt": "3"}]

    monkeypatch.setattr(recon.bingx, "get_positions", read_positions)
    def fill_evidence(_active, key, _delta, _query_state):
        if key == ("BTC-USDT", "SHORT"):
            return 2.0, [{
                "order_id": "TP-BTC", "source": "TP:tp1", "order_status": "FILLED",
                "executed_qty": 2.0, "unapplied_fill_qty": 2.0, "avg_price_available": True,
            }], False
        return 0.0, [], False
    monkeypatch.setattr(recon, "_pending_exit_fill_evidence", fill_evidence)
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", lambda **kwargs: {
        "status": "ok", "orders": [
            {"symbol": "ETH-USDT", "orderId": "SL-ETH", "type": "STOP_MARKET",
             "stopPrice": "90", "positionSide": "LONG", "origQty": "3"},
        ],
    })
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k: {
        "status": "ok", "complete": True, "records": [],
    })

    report = recon.run_reconciliation(now_ms=_now_ms(), data_dir=data, notify=False)

    assert len(reads) == 4
    exchange = report["checks"]["exchange_positions"]
    assert exchange["status"] == "OK"
    assert exchange["empty_snapshot_recheck"] == "RECOVERED_NONEMPTY_POST_FILL"
    assert exchange["active_position_keys"] == 1
    assert any(x["code"] == "EXCHANGE_POSITION_EMPTY_SNAPSHOT_RECOVERED" for x in report["discrepancies"])
    pending = [x for x in report["discrepancies"] if x["code"] == "TRACKER_EXIT_FILL_PENDING"]
    assert len(pending) == 1 and pending[0]["symbol"] == "BTC-USDT"
    mismatches = [x for x in report["discrepancies"] if x["code"] == "ACTIVE_POSITION_QTY_OR_IDENTITY_MISMATCH"]
    assert mismatches == []
    # BTC's full fill is still pending tracker application; ETH is visible on the
    # latest exchange snapshot and must have its protection checked normally.
    assert report["checks"]["exchange_protection"]["status"] in {"OK", "WARNING"}
    assert "ETH-USDT:LONG" in report["checks"]["exchange_protection"]["by_position"]
    assert not any(x["code"] == "EXCHANGE_POSITION_SNAPSHOT_EMPTY_WITH_LOCAL_ACTIVE_STATE" for x in report["discrepancies"])


def test_daily_income_warning_alert_fingerprint_ignores_pending_age_but_keeps_error_identity(tmp_path):
    first = [{
        "level": "WARNING", "code": "DAILY_INCOME_QUERY_INCOMPLETE", "symbol": "TRX-USDT",
        "detail": (
            'income_history_unexpected_data_shape; shape_fingerprint=bf40c8436b6e; '
            'null_data_pending_for_sec=2767; grace_sec=1800 (attempts=2)'
        ),
        "response_diagnostics": {
            "response_code": 0, "response_data_type": "NoneType", "http_status": 200,
            "request_elapsed_ms": 31,
        },
    }]
    later_same_incident = [{
        "level": "WARNING", "code": "DAILY_INCOME_QUERY_INCOMPLETE", "symbol": "TRX-USDT",
        "detail": (
            'income_history_unexpected_data_shape; shape_fingerprint=bf40c8436b6e; '
            'null_data_pending_for_sec=8151; grace_sec=1800 (attempts=2)'
        ),
        "response_diagnostics": {
            "response_code": 0, "response_data_type": "NoneType", "http_status": 200,
            "request_elapsed_ms": 87,
        },
    }]
    changed_http_error = [{
        **later_same_incident[0],
        "response_diagnostics": {**later_same_incident[0]["response_diagnostics"], "http_status": 502},
    }]
    changed_symbol = [{**later_same_incident[0], "symbol": "ZRO-USDT"}]

    assert recon._alert_signature(first) == recon._alert_signature(later_same_incident)
    assert recon._alert_signature(later_same_incident) != recon._alert_signature(changed_http_error)
    assert recon._alert_signature(later_same_incident) != recon._alert_signature(changed_symbol)


def test_daily_income_repeat_alert_is_suppressed_until_hourly_reminder(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-TRX-INCOME", "symbol": "TRX",
        "direction": "SHORT", "ts": now_ms,
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon, "MAX_INCOME_SYMBOLS", 1)
    monkeypatch.setattr(recon, "INCOME_RETRIES", 0)
    monkeypatch.setattr(recon, "INCOME_NULL_GRACE_SEC", 0.0)
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(recon.bingx, "get_open_orders_snapshot", _stub_snapshot)
    income_calls = []

    def null_income(symbol, *args, **kwargs):
        income_calls.append(symbol)
        return {
            "status": "error", "error": "income_history_unexpected_data_shape",
            "complete": False, "records": [], "shape_fingerprint": "NULL-TRX",
            "shape_summary": "NoneType", "response_type": "dict", "response_code": 0,
            "response_msg": "", "response_keys": ["code", "data", "msg"],
            "response_data_type": "NoneType", "http_status": 200,
            "endpoint": "/openApi/swap/v2/user/income", "method": "GET",
            "request_host": "open-api-vst.bingx.com", "response_content_type": "application/json",
            "request_elapsed_ms": 25,
        }

    monkeypatch.setattr(recon.bingx, "get_income_history", null_income)
    monkeypatch.setattr(recon.time, "sleep", lambda *_: None)
    deliveries = []
    monkeypatch.setattr(recon, "send_detailed", lambda message: deliveries.append(message) or {"chat": {"sent": True}})

    first = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=True)
    repeat = recon.run_reconciliation(now_ms=now_ms + 5 * 60_000, data_dir=data, notify=True)
    reminder = recon.run_reconciliation(now_ms=now_ms + 60 * 60_000, data_dir=data, notify=True)

    first_summary = first["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["TRX-USDT"]
    assert first_summary["response_diagnostics"]["http_status"] == 200
    assert first_summary["response_diagnostics"]["request_elapsed_ms"] == 25
    assert first_summary["response_diagnostics"]["request_host"] == "open-api-vst.bingx.com"
    assert first["status"] == "WARNING"
    assert first["notification"]["status"] == "SENT"
    assert repeat["notification"]["status"] == "SUPPRESSED_REPEAT"
    assert reminder["notification"]["status"] == "SENT"
    assert len(deliveries) == 2
    health = [json.loads(line) for line in (data / "health.jsonl").read_text(encoding="utf-8").splitlines()]
    warnings = [
        item for report in health for item in report.get("discrepancies", [])
        if item.get("code") == "DAILY_INCOME_QUERY_INCOMPLETE"
    ]
    assert len(warnings) == 3
    ages = [int(item["detail"].split("null_data_pending_for_sec=")[1].split(";")[0]) for item in warnings]
    assert ages == [0, 300, 3600]
    assert "null_data_pending_for_sec=300" in warnings[1]["detail"]
    assert income_calls.count("TRX-USDT") == 3
    assert income_calls.count(None) == 3


def test_daily_income_http_error_does_not_trigger_account_wide_null_fallback(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    now_ms = _now_ms()
    (data / "active_trades.json").write_text("{}", encoding="utf-8")
    (data / "trades.jsonl").write_text(json.dumps({
        "record_type": "TRADE_OPEN", "event_id": "EVT-ZRO-HTTP", "symbol": "ZRO",
        "direction": "LONG", "ts": now_ms,
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(recon, "MAX_INCOME_SYMBOLS", 1)
    monkeypatch.setattr(recon, "INCOME_RETRIES", 0)
    monkeypatch.setattr(recon, "INCOME_NULL_GRACE_SEC", 1800.0)
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kwargs: [])
    calls = []

    def income(symbol, *args, **kwargs):
        calls.append(symbol)
        return {
            "status": "error", "error": "income_history_http_status_error:502",
            "complete": False, "records": [], "response_code": 0,
            "response_data_type": "NoneType", "response_type": "dict",
            "response_keys": ["code", "data", "msg"], "http_status": 502,
            "endpoint": "/openApi/swap/v2/user/income", "method": "GET",
            "request_host": "open-api-vst.bingx.com", "response_content_type": "text/html",
        }

    monkeypatch.setattr(recon.bingx, "get_income_history", income)
    report = recon.run_reconciliation(now_ms=now_ms, data_dir=data, notify=False)

    assert calls == ["ZRO-USDT"]
    summary = report["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["ZRO-USDT"]
    assert summary["status"] == "ERROR"
    assert summary["accounting_value"] == "UNKNOWN_NOT_ZERO"
    warning = next(item for item in report["discrepancies"] if item["code"] == "DAILY_INCOME_QUERY_INCOMPLETE")
    assert warning["response_diagnostics"]["http_status"] == 502
    assert warning["response_diagnostics"]["response_content_type"] == "text/html"
    assert report["checks"]["daily_income_pending_state"]["status"] == "OK"
    assert report["checks"]["daily_income_pending_state"]["pending_symbols"] == []


def test_income_rotation_survives_restart_and_reports_unchecked_pending(tmp_path, monkeypatch):
    now = _now_ms()
    (tmp_path / "active_trades.json").write_text("{}")
    syms = ["BTC", "ETH", "FIL", "ENA", "SOL"]
    (tmp_path / "trades.jsonl").write_text("".join(json.dumps(dict(
        record_type="TRADE_OPEN", event_id=s, symbol=s, direction="LONG", ts=now
    )) + "\n" for s in syms))
    monkeypatch.setattr(recon, "MAX_INCOME_SYMBOLS", 2)
    monkeypatch.setattr(recon, "INCOME_RETRIES", 0)
    monkeypatch.setattr(recon.bingx, "get_positions", lambda **kw: [])
    monkeypatch.setattr(recon.bingx, "get_income_history", lambda *a, **k:
                        dict(status="ok", complete=True, records=[]))
    path = tmp_path / "reconciliation_income_pending.json"
    path.write_text(json.dumps({"version":1,"pending":{"2026-10-27|ENA-USDT":{"since_ts_ms":now-1000}}}))
    seen = []
    for i in range(3):
        report = recon.run_reconciliation(now_ms=now+i*300000, data_dir=tmp_path, notify=False)
        check = report["checks"]["daily_exchange_income_aggregates"]
        assert len(check["symbols_checked"]) == 2 and len(check["symbols_deferred"]) == 3
        seen.extend(check["symbols_checked"])
        if not i:
            assert "ENA-USDT" in seen
            state = json.loads(path.read_text())
            state["pending"]["2026-10-27|ENA-USDT"] = {"since_ts_ms":now}
            path.write_text(json.dumps(state))
        if i == 1:
            assert check["pending_not_rechecked"] == ["ENA-USDT"]
            assert check["status"] == "PENDING"
    assert len(set(seen[:5])) == 5


@pytest.mark.parametrize("change", [dict(asset="BTC"), dict(symbol="ETH-USDT"), dict(symbol=""),
    dict(income_type="NEW_TYPE"), dict(time=500), dict(amount=float("inf")), dict(amount=None)])
def test_wrong_income_never_turns_into_zero(change):
    row = dict(asset="USDT", symbol="BTC-USDT", income_type="TRADING_FEE", time=2, amount=-1)
    reply = dict(status="ok", complete=True, records=[{**row, **change}])
    assert recon._validate_daily_income(reply,"BTC-USDT",1,3)["complete"] is False


def test_null_warning_and_invalid_alert_cache(tmp_path):
    item = dict(code="DAILY_INCOME_QUERY_INCOMPLETE",symbol="FIL-USDT",
                detail="api_response="+"x"*500+"; account_wide_fallback=income_history_unexpected_data_shape; null_data_pending_for_sec=1802")
    msg = recon._discrepancy_message_detail(item)
    assert len(msg)<350 and "1802" in msg and "UNKNOWN" in msg and "FIL-USDT" in msg
    path = tmp_path / "state.json"
    path.write_text("[]")
    assert not recon._repeat_alert_suppressed([item],path,123)[0]
    assert not recon.bingx.is_income_history_null_data_shape(dict(status="error",
        error="income_history_unexpected_data_shape", response_code=0, response_data_type="NoneType",
        response_keys=["code","msg"], http_status=200))
