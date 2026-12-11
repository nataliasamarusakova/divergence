"""Regression tests: an unknown BingX position response must never mean flat."""

import os
import subprocess
import sys
from pathlib import Path


def test_position_reader_rejects_unrecognized_payload_instead_of_not_found(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "BTC-USDT")
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": {"unexpected": []}})
    result = bingx.get_position_directional("BTC", "LONG")
    assert result["status"] == "error"
    assert result["status"] != "not_found"
    assert "unrecognized_data_shape" in result["error"]


def test_position_reader_keeps_active_position_found_when_avg_price_is_missing(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "BTC-USDT")
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": [{
        "symbol": "BTC-USDT", "positionSide": "LONG", "positionAmt": "0.25",
    }]})
    result = bingx.get_position_directional("BTC", "LONG")
    assert result["status"] == "found"
    assert result["positionAmt"] == 0.25
    assert result["avgPrice"] == 0.0
    assert result["price_status"] == "unknown"


def test_emergency_close_does_not_report_closed_when_initial_position_read_errors(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "POSITION_MODE", "HEDGE")
    monkeypatch.setattr(bingx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE"})
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "BTC-USDT")
    monkeypatch.setattr(bingx, "get_contract", lambda _symbol: {"quantityPrecision": 3})
    monkeypatch.setattr(bingx, "get_position_directional", lambda *a, **k: {
        "status": "error", "error": "simulated API response parsing failure",
    })
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not POST")))

    result = bingx.emergency_close_position("BTC", "LONG", 0.25, reason_token="TEST_UNKNOWN_POSITION")
    assert result["status"] == "unknown"
    assert result["escalation_required"] is True
    assert "simulated API response parsing failure" in result["error"]


def test_emergency_close_does_not_report_closed_when_post_close_read_errors(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "POSITION_MODE", "HEDGE")
    monkeypatch.setattr(bingx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE"})
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "BTC-USDT")
    monkeypatch.setattr(bingx, "get_contract", lambda _symbol: {"quantityPrecision": 3})
    states = iter([
        {"status": "found", "positionAmt": 0.25, "avgPrice": 100.0},
        {"status": "error", "error": "simulated verification timeout"},
    ])
    monkeypatch.setattr(bingx, "get_position_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(bingx, "_request", lambda method, path, params=None, **kwargs: {
        "code": 0, "data": {"order": {"avgPrice": "99.8"}},
    } if method == "POST" else {"code": 0, "data": {"dualSidePosition": True}})

    result = bingx.emergency_close_position("BTC", "LONG", 0.25, reason_token="TEST_POST_VERIFY")
    assert result["status"] == "unknown"
    assert result["escalation_required"] is True
    assert "order" in result["error"] or "verification" in result["error"] or "state is unknown" in result["error"]


def test_emergency_close_requires_two_explicit_not_found_reads(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "POSITION_MODE", "HEDGE")
    monkeypatch.setattr(bingx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE"})
    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "BTC-USDT")
    monkeypatch.setattr(bingx, "get_contract", lambda _symbol: {"quantityPrecision": 3})
    calls = []
    states = iter([
        {"status": "not_found"},
        {"status": "not_found"},
    ])
    monkeypatch.setattr(bingx, "get_position_directional", lambda *a, **k: calls.append(1) or next(states))
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not POST")))
    monkeypatch.setattr(bingx.time, "sleep", lambda *_: None)

    result = bingx.emergency_close_position("BTC", "LONG", 0.25, reason_token="TEST_ABSENT")
    assert result["status"] == "closed"
    assert result["verification"] == "two_not_found_reads"
    assert len(calls) == 2


def test_research_unlimited_mode_overrides_all_entry_cooldown_and_quarantine_env(monkeypatch):
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env.update({
        # A stale explicit false must not override the VST research invariant.
        "RESEARCH_UNLIMITED_ENTRIES": "false",
        "EXECUTION_MODE": "vst",
        "MAX_TRADES_PER_CYCLE": "2",
        "MAX_ACTIVE_TRADES": "12",
        "MAX_ACTIVE_LONGS": "6",
        "MAX_ACTIVE_SHORTS": "6",
        "PORTFOLIO_CAP_ENABLED": "true",
        "SYMBOL_ENTRY_COOLDOWN_MIN": "25",
        "SQUEEZE_SYMBOL_ENTRY_COOLDOWN_MIN": "45",
        "SYMBOL_LOSS_COOLDOWN_MIN": "360",
        "SYMBOL_MAX_CONSECUTIVE_LOSSES": "3",
        "SYMBOL_QUARANTINE_MIN": "360",
    })
    code = (
        "import run_once; "
        "assert run_once.RESEARCH_UNLIMITED_ENTRIES is True; "
        "assert run_once.MAX_TRADES == 0; "
        "assert run_once.PORTFOLIO_CAP_ENABLED is False; "
        "assert run_once.MAX_ACTIVE_TRADES == 0; "
        "assert run_once.MAX_ACTIVE_LONGS == 0; "
        "assert run_once.MAX_ACTIVE_SHORTS == 0; "
        "assert run_once.SYMBOL_ENTRY_COOLDOWN_MIN == 0; "
        "assert run_once.SQUEEZE_SYMBOL_ENTRY_COOLDOWN_MIN == 0; "
        "assert run_once.SYMBOL_LOSS_COOLDOWN_MIN == 0; "
        "assert run_once.SYMBOL_MAX_CONSECUTIVE_LOSSES == 0; "
        "assert run_once.SYMBOL_QUARANTINE_MIN == 0"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr or result.stdout


def test_account_position_reader_rejects_unrecognized_payload_instead_of_empty_list(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": {"unexpected": []}})
    try:
        bingx.get_positions()
    except RuntimeError as exc:
        assert "unrecognized data shape" in str(exc)
    else:
        raise AssertionError("unknown positions response must not become an empty position list")


def test_account_position_reader_accepts_explicit_empty_collection(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": []})
    assert bingx.get_positions() == []


def test_protection_reader_rejects_unrecognized_payload_instead_of_no_protection(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "BTC-USDT")
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": {"unexpected": []}})
    result = bingx.get_open_protection_directional("BTC", "LONG")
    assert result["status"] == "error"
    assert "unrecognized data shape" in result["error"]


def test_protection_reader_accepts_explicit_empty_order_collection(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "BTC-USDT")
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": {"orders": []}})
    result = bingx.get_open_protection_directional("BTC", "LONG")
    assert result["status"] == "ok"
    assert result["tp_orders"] == []
    assert result["sl_orders"] == []


def test_protection_reader_rejects_unidentifiable_order_row(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "to_bx_symbol", lambda _symbol: "BTC-USDT")
    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": [{"type": "LIMIT"}]})
    result = bingx.get_open_protection_directional("BTC", "LONG")
    assert result["status"] == "error"
    assert "not identifiable" in result["error"]


def test_account_wide_open_orders_rejects_rows_missing_type_or_symbol(monkeypatch):
    from event_engine import bingx

    monkeypatch.setattr(bingx, "_request", lambda *a, **k: {"code": 0, "data": [{"orderId": "1", "symbol": "BTC-USDT"}]})
    result = bingx.get_open_orders_snapshot()
    assert result["status"] == "error"
    assert "missing type or symbol" in result["error"]


def test_get_positions_exposes_sanitized_empty_snapshot_diagnostics(monkeypatch):
    from event_engine import bingx

    def fake_request(*args, **kwargs):
        metadata = kwargs.get("response_metadata")
        if isinstance(metadata, dict):
            metadata.update({
                "http_status": 200, "endpoint": bingx.POSITION_PATH,
                "method": "GET", "request_host": "open-api-vst.bingx.com",
            })
        return {"code": 0, "msg": "", "data": []}

    monkeypatch.setattr(bingx, "_request", fake_request)
    diagnostics = {}
    assert bingx.get_positions(retryable=False, diagnostics=diagnostics) == []
    assert diagnostics["http_status"] == 200
    assert diagnostics["response_code"] == 0
    assert diagnostics["response_data_type"] == "list"
    assert diagnostics["api_rows"] == 0
    assert diagnostics["active_position_rows"] == 0
    assert diagnostics["request_host"] == "open-api-vst.bingx.com"


def test_get_positions_rejects_non_2xx_even_if_body_looks_like_empty_success(monkeypatch):
    import pytest
    from event_engine import bingx

    def fake_request(*args, **kwargs):
        metadata = kwargs.get("response_metadata")
        if isinstance(metadata, dict):
            metadata.update({"http_status": 502, "request_host": "open-api-vst.bingx.com"})
        return {"code": 0, "msg": "", "data": []}

    monkeypatch.setattr(bingx, "_request", fake_request)
    diagnostics = {}
    with pytest.raises(RuntimeError, match="HTTP status=502"):
        bingx.get_positions(retryable=False, diagnostics=diagnostics)
    assert diagnostics["http_status"] == 502
    assert diagnostics["response_data_type"] == "list"


def test_get_positions_captures_http_status_even_when_caller_does_not_request_diagnostics(monkeypatch):
    import pytest
    from event_engine import bingx

    def fake_request(*args, **kwargs):
        metadata = kwargs.get("response_metadata")
        if isinstance(metadata, dict):
            metadata.update({"http_status": 502, "request_host": "open-api-vst.bingx.com"})
        return {"code": 0, "msg": "", "data": []}

    monkeypatch.setattr(bingx, "_request", fake_request)
    with pytest.raises(RuntimeError, match="HTTP status=502"):
        bingx.get_positions(retryable=False)


def test_positions_request_diagnostic_preserves_http_status_when_json_parse_fails(monkeypatch):
    from event_engine import bingx

    class _Response:
        status_code = 502
        headers = {"Content-Type": "text/html"}
        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr(bingx.FAST_SESSION, "request", lambda **kwargs: _Response())
    metadata = {}
    result = bingx._request(
        "GET", bingx.POSITION_PATH, {}, signed=False, retryable=False,
        response_metadata=metadata,
    )
    assert result["code"] == -1
    assert metadata["http_status"] == 502
    assert metadata["response_content_type"] == "text/html"
    assert metadata["transport_error"] == "ValueError"


def test_request_diagnostics_never_expose_signed_query_string_on_transport_error(monkeypatch):
    import json
    from event_engine import bingx

    class _Response:
        status_code = 502
        headers = {"Content-Type": "text/html"}
        def json(self):
            raise ValueError("request failed at https://open-api-vst.bingx.com/path?timestamp=123&signature=DO_NOT_LEAK")

    monkeypatch.setattr(bingx.FAST_SESSION, "request", lambda **kwargs: _Response())
    metadata = {}
    result = bingx._request(
        "GET", bingx.INCOME_HISTORY_PATH, {}, signed=False, retryable=False,
        response_metadata=metadata,
    )

    serialized = json.dumps({"result": result, "metadata": metadata})
    assert result["code"] == -1
    assert "DO_NOT_LEAK" not in serialized
    assert "signature=" not in serialized
    assert metadata["http_status"] == 502
    assert metadata["transport_error"] == "ValueError"


def test_post_filled_109421_fallback_requires_confirmed_pre_entry_absence(monkeypatch):
    import event_engine.bingx as bx

    monkeypatch.setattr(bx, "get_order", lambda *_a, **_k: {
        "status": "absent", "code": 109421, "error": "order not exist",
    })
    monkeypatch.setattr(bx, "get_order_by_client_order_id", lambda *_a, **_k: {
        "status": "absent", "code": 109421, "error": "order not exist",
    })
    position_calls = []
    monkeypatch.setattr(bx, "get_position_directional", lambda *_a, **_k: (
        position_calls.append(True) or {
            "status": "found", "positionAmt": 0.02, "avgPrice": 100.0,
        }
    ))
    monkeypatch.setattr(bx.time, "sleep", lambda *_a: None)
    post = {"code": 0, "data": {"order": {
        "status": "FILLED", "executedQty": "0.02", "avgPrice": "100.0",
    }}}
    accepted = bx._resolve_submitted_market_entry_order(
        "BNB", "LONG", order_id="OID-1", client_order_id="CLIENT-1",
        post_response=post, pre_entry_position_absent=True,
    )
    assert accepted["resolution"] == "filled"
    assert accepted["fill_confirmation_source"] == "POST_FILLED_PLUS_DIRECTIONAL_POSITION"
    assert len(position_calls) == 1

    position_calls.clear()
    rejected = bx._resolve_submitted_market_entry_order(
        "BNB", "LONG", order_id="OID-1", client_order_id="CLIENT-1",
        post_response=post, pre_entry_position_absent=False,
    )
    assert rejected["resolution"] == "unknown"
    assert position_calls == []


def test_open_market_does_not_make_directional_position_read_before_post(monkeypatch):
    import event_engine.bingx as bx
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _s: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda *_a, **_k: {
        "symbol": "TEST-USDT", "quantityPrecision": 3, "tradeMinQuantity": "0.001",
        "tradeMinUSDT": "0", "maxLongLeverage": 10,
    })
    monkeypatch.setattr(bx, "contract_exists", lambda *_a, **_k: True)
    monkeypatch.setattr(bx, "has_open_position", lambda *_a, **_k: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda *_a, **_k: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *_a, **_k: True)
    monkeypatch.setattr(bx, "_request", lambda *_a, **_k: {
        "code": 0, "data": {"order": {"orderId": "OID-NO-PREPOST-READ", "status": "FILLED", "executedQty": "0.1"}},
    })
    monkeypatch.setattr(bx, "get_order", lambda *_a, **_k: {
        "status": "ok", "order_id": "OID-NO-PREPOST-READ", "order_status": "FILLED",
        "executed_qty": 0.1, "avg_price": 100.0,
    })
    monkeypatch.setattr(bx, "get_position_directional", lambda *_a, **_k: pytest.fail("directional read must not be required before POST"))
    monkeypatch.setattr(bx, "get_order_by_client_order_id", lambda *_a, **_k: pytest.fail("client lookup is unnecessary when orderId lookup succeeds"))
    result = bx.open_market("TEST", "LONG", 100.0, "TRADE-NO-PREPOST")
    assert result["status"] == "opened"
    assert abs(result["qty"] - 0.1) < 1e-12


def test_open_market_strict_mode_refuses_missing_two_tp_preflight_before_any_request(monkeypatch):
    import event_engine.bingx as bx
    monkeypatch.setattr(bx, "REQUIRE_MULTI_TP", True)
    def unexpected_request(*_a, **_k):
        raise AssertionError("must reject before exchange request")
    monkeypatch.setattr(bx, "_request", unexpected_request)
    result = bx.open_market("TEST", "LONG", 100.0, "TRADE-NO-PREFLIGHT")
    assert result["status"] == "error"
    assert result["error"] == "required_two_tp_preflight_missing_or_invalid"
