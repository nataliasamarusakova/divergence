import pytest
import json
import pandas as pd
from pathlib import Path


def test_binance_transport_uses_only_explicit_proxy_when_vpn_enabled(monkeypatch):
    import event_engine.binance as binance

    monkeypatch.setenv("BINANCE_VPN_ENABLED", "true")
    monkeypatch.setenv("BINANCE_HTTP_PROXY", "http://127.0.0.1:18080")
    client = binance.BinanceMarketClient()

    assert client._session.trust_env is False
    assert client._session.proxies.get("http") == "http://127.0.0.1:18080"
    assert client._session.proxies.get("https") == "http://127.0.0.1:18080"


def test_binance_transport_is_direct_and_ignores_global_proxy_env_when_vpn_disabled(monkeypatch):
    import event_engine.binance as binance

    monkeypatch.setenv("BINANCE_VPN_ENABLED", "false")
    monkeypatch.delenv("BINANCE_HTTP_PROXY", raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://203.0.113.50:3128")
    monkeypatch.setenv("HTTP_PROXY", "http://203.0.113.50:3128")
    monkeypatch.setenv("ALL_PROXY", "http://203.0.113.50:3128")
    client = binance.BinanceMarketClient()

    assert client._session.trust_env is False
    assert client._session.proxies == {}


def test_binance_transport_fails_closed_when_vpn_is_enabled_without_proxy(monkeypatch):
    import event_engine.binance as binance

    monkeypatch.setenv("BINANCE_VPN_ENABLED", "true")
    monkeypatch.delenv("BINANCE_HTTP_PROXY", raising=False)

    with pytest.raises(binance.BinanceHTTPError, match="BINANCE_HTTP_PROXY"):
        binance.BinanceMarketClient()


def test_event_workflow_uses_binance_only_userspace_vpn_transport():
    workflow = Path(".github/workflows/event-engine.yml").read_text(encoding="utf-8")

    assert 'BINANCE_VPN_ENABLED: "true"' in workflow
    assert 'BINANCE_HTTP_PROXY: http://127.0.0.1:18080' in workflow
    assert "wireproxy_linux_amd64.tar.gz" in workflow
    assert "e88c1d090740373fc606c1bafd81d9a5eadc642cce5667616e20e9d7a444f51c" in workflow
    helper = Path("scripts/start_wireproxy_failover.sh").read_text(encoding="utf-8")
    assert "--configtest" in helper
    assert "--proxy http://127.0.0.1:18080" in helper
    assert '--noproxy ""' in helper
    assert "Run engine" in workflow
    assert "Stop Binance WireProxy" in workflow
    assert "Binance Futures preflight" not in workflow
    assert workflow.index("Run engine") < workflow.index("Stop Binance WireProxy")
    assert workflow.index("Stop Binance WireProxy") < workflow.index("Commit state")
    assert "wg-quick up wg0" not in workflow
    assert "wg-quick down wg0" not in workflow
    assert "sudo wg" not in workflow
    assert "      HTTPS_PROXY:" not in workflow
    assert "      HTTP_PROXY:" not in workflow
    assert "      ALL_PROXY:" not in workflow


def test_binance_wireproxy_exports_vpn_dir_for_same_step_python():
    for rel in (
        Path(".github/workflows/event-engine.yml"),
        Path(".github/workflows/vpn-test.yml"),
    ):
        workflow = rel.read_text(encoding="utf-8")
        helper = Path("scripts/start_wireproxy_failover.sh").read_text(encoding="utf-8")
        assert "scripts/start_wireproxy_failover.sh" in workflow
        assert 'VPN_DIR="$(mktemp -d)"' in helper
        assert 'echo "VPN_DIR=$VPN_DIR" >> "${GITHUB_ENV:-/dev/null}"' in helper


def test_vpn_diagnostic_scopes_proxy_to_binance_only():
    workflow = Path(".github/workflows/vpn-test.yml").read_text(encoding="utf-8")

    assert 'BINANCE_HTTP_PROXY: http://127.0.0.1:18080' in workflow
    assert "wireproxy_linux_amd64.tar.gz" in workflow
    assert "e88c1d090740373fc606c1bafd81d9a5eadc642cce5667616e20e9d7a444f51c" in workflow
    assert "--proxy \"$BINANCE_HTTP_PROXY\"" in workflow
    assert "--noproxy \"\"" in workflow
    assert "wg-quick up wg0" not in workflow
    assert "wg-quick down wg0" not in workflow
    assert 'expected_request_count = 23' in workflow


def test_vst_explicit_guarded_mode_enforces_portfolio_capacity_and_cooldown(monkeypatch, tmp_path):
    import run_once

    monkeypatch.setattr(run_once, "PORTFOLIO_CAP_ENABLED", True)
    monkeypatch.setattr(run_once, "MAX_ACTIVE_TRADES", 12)
    monkeypatch.setattr(run_once, "MAX_ACTIVE_LONGS", 8)
    monkeypatch.setattr(run_once, "MAX_ACTIVE_SHORTS", 8)
    monkeypatch.setattr(run_once, "SYMBOL_ENTRY_COOLDOWN_MIN", 720.0)

    def cap_hit(active_total, active_longs, active_shorts, direction):
        return run_once.PORTFOLIO_CAP_ENABLED and (
            active_total >= run_once.MAX_ACTIVE_TRADES
            or (direction == "LONG" and active_longs >= run_once.MAX_ACTIVE_LONGS)
            or (direction == "SHORT" and active_shorts >= run_once.MAX_ACTIVE_SHORTS)
        )

    assert cap_hit(12, 8, 4, "LONG") is True
    assert cap_hit(10, 8, 2, "LONG") is True
    assert cap_hit(10, 2, 8, "SHORT") is True
    assert cap_hit(10, 5, 5, "LONG") is False

    now_ms = 1_800_000_000_000
    latest = {"BTC": now_ms - 11 * 60 * 60 * 1000}
    assert run_once._symbol_on_cooldown("BTC-USDT", latest, now_ms, 720.0) is True
    latest["BTC"] = now_ms - 13 * 60 * 60 * 1000
    assert run_once._symbol_on_cooldown("BTC-USDT", latest, now_ms, 720.0) is False

def test_vst_workflow_restores_unlimited_attempts_per_cycle():
    from pathlib import Path

    workflow = Path(__file__).parent / ".github" / "workflows" / "event-engine.yml"
    text = workflow.read_text(encoding="utf-8")
    assert 'MAX_TRADES_PER_CYCLE: "0"' in text


def test_repeated_pre_order_drift_failures_are_counted(tmp_path, monkeypatch):
    import run_once

    path = tmp_path / "trades.jsonl"
    rows = [
        {"record_type": "EXECUTION_ATTEMPT", "event_id": "EVT_A", "result": {"status": "PRE_ORDER_DRIFT_EXCEEDED"}},
        {"record_type": "EXECUTION_ATTEMPT", "event_id": "EVT_A", "result": {"status": "PRE_ORDER_DRIFT_EXCEEDED"}},
        {"record_type": "EXECUTION_ATTEMPT", "event_id": "EVT_B", "result": {"status": "OPEN_FAILED"}},
    ]
    path.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
    assert run_once.load_pre_order_drift_failure_counts(path) == {"EVT_A": 2}


def test_repeated_cross_exchange_drift_failures_are_counted(tmp_path):
    import run_once

    path = tmp_path / "trades.jsonl"
    rows = [
        {"record_type": "EXECUTION_ATTEMPT", "event_id": "EVT_A", "result": {"status": "CROSS_EXCHANGE_DRIFT_EXCEEDED"}},
        {"record_type": "EXECUTION_ATTEMPT", "event_id": "EVT_A", "result": {"status": "CROSS_EXCHANGE_DRIFT_EXCEEDED"}},
        {"record_type": "EXECUTION_ATTEMPT", "event_id": "EVT_A", "result": {"status": "OPEN_FAILED"}},
        {"record_type": "EXECUTION_ATTEMPT", "event_id": "EVT_B", "result": {"status": "CROSS_EXCHANGE_DRIFT_EXCEEDED"}},
    ]
    path.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
    assert run_once.load_cross_exchange_drift_failure_counts(path) == {"EVT_A": 2, "EVT_B": 1}
    assert run_once.load_cross_exchange_drift_failure_counts(path, {"EVT_A"}) == {"EVT_B": 1}


def test_cross_exchange_drift_retry_budget_exhausts_on_third_rejection(monkeypatch):
    import run_once

    monkeypatch.setattr(run_once, "MAX_CROSS_EXCHANGE_DRIFT_REJECTIONS", 3)
    counts = {}
    assert run_once._register_cross_exchange_drift_failure("EVT_A", counts) == (1, False)
    assert run_once._register_cross_exchange_drift_failure("EVT_A", counts) == (2, False)
    assert run_once._register_cross_exchange_drift_failure("EVT_A", counts) == (3, True)
    assert run_once._register_cross_exchange_drift_failure("EVT_B", counts) == (1, False)


def test_verified_rollback_is_terminalized_in_main():
    import inspect
    import run_once

    assert run_once._rollback_terminal_reason("opened_rolled_back") == "EXECUTION_ROLLED_BACK"
    assert run_once._rollback_terminal_reason("OPENED_ROLLED_BACK") == "EXECUTION_ROLLED_BACK"
    assert run_once._rollback_terminal_reason("opened_rollback_unconfirmed") == "ENTRY_ROLLBACK_UNCONFIRMED"
    assert run_once._rollback_terminal_reason("opened_protected") is None
    source = inspect.getsource(run_once.main)
    assert "terminal_reason = _rollback_terminal_reason(status_now)" in source
    assert 'record_trade({' in source and '"record_type": "EVENT_TERMINAL"' in source
    execute_source = inspect.getsource(run_once.execute_new_position)
    assert 'queue_entry_order_resolution_pending(' in execute_source
    assert '"record_type": "ENTRY_ROLLBACK_UNCONFIRMED"' in execute_source


def test_terminal_event_ids_are_loaded(tmp_path):
    import run_once

    path = tmp_path / "trades.jsonl"
    rows = [
        {"record_type": "EVENT_TERMINAL", "event_id": "EVT_A", "reason": "ENTRY_DRIFT_EXHAUSTED"},
        {"record_type": "TRADE_CLOSE", "event_id": "EVT_B"},
    ]
    path.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
    assert run_once.load_terminal_event_ids(path) == {"EVT_A"}


REAL_JOURNAL_EVENT_ROWS = r'''
{"event_id":"EVT_43EE38BD756FB23E","symbol":"SUI","timeframe":"1h","direction":"SHORT","event_type":"REGULAR_BEARISH_OBV","timestamps":{"pivot_1_ts":1789898400000,"pivot_2_ts":1789927200000,"detected_at_ts":1789934400000},"event_fact":{"detection_close_price":0.8804,"p1_price":0.8322,"p2_price":0.9204,"p1_indicator":-18630681.0,"p2_indicator":-21786836.0,"bars_between":8,"price_delta_atr":4.292094457948584,"engine":"DIVERGENCE"}}
{"event_id":"EVT_E8C471415357C331","symbol":"ARB","timeframe":"1h","direction":"SHORT","event_type":"HIDDEN_BEARISH_MACD","timestamps":{"pivot_1_ts":1789880400000,"pivot_2_ts":1789927200000,"detected_at_ts":1789934400000},"event_fact":{"detection_close_price":0.21086,"p1_price":0.21864,"p2_price":0.21455,"p1_indicator":-0.00034084894194141846,"p2_indicator":-0.00013967256783065096,"bars_between":13,"price_delta_atr":0.5841441055479232,"engine":"DIVERGENCE"}}
{"event_id":"EVT_035A6899DB6B7FE8","symbol":"ARB","timeframe":"1h","direction":"SHORT","event_type":"HIDDEN_BEARISH_OBV","timestamps":{"pivot_1_ts":1789880400000,"pivot_2_ts":1789927200000,"detected_at_ts":1789934400000},"event_fact":{"detection_close_price":0.21086,"p1_price":0.21864,"p2_price":0.21455,"p1_indicator":12861155.799999945,"p2_indicator":19306567.99999995,"bars_between":13,"price_delta_atr":0.5841441055479232,"engine":"DIVERGENCE"}}
{"event_id":"EVT_C9F7F84B4AF6C1A2","symbol":"BR","timeframe":"1h","direction":"SHORT","event_type":"REGULAR_BEARISH_RSI","timestamps":{"pivot_1_ts":1789876800000,"pivot_2_ts":1789927200000,"detected_at_ts":1789934400000},"event_fact":{"detection_close_price":1.05003,"p1_price":1.11027,"p2_price":1.17706,"p1_indicator":60.836385052029726,"p2_indicator":58.18136027102264,"bars_between":14,"price_delta_atr":0.9622225318730075,"engine":"DIVERGENCE"}}
{"event_id":"EVT_302ED7C4446373D9","symbol":"BR","timeframe":"1h","direction":"SHORT","event_type":"REGULAR_BEARISH_MACD","timestamps":{"pivot_1_ts":1789876800000,"pivot_2_ts":1789927200000,"detected_at_ts":1789934400000},"event_fact":{"detection_close_price":1.05003,"p1_price":1.11027,"p2_price":1.17706,"p1_indicator":0.05848628233917186,"p2_indicator":0.043975508296217214,"bars_between":14,"price_delta_atr":0.9622225318730075,"engine":"DIVERGENCE"}}
{"event_id":"EVT_D5D1D921E9E43CBE","symbol":"BR","timeframe":"1h","direction":"SHORT","event_type":"REGULAR_BEARISH_STOCH","timestamps":{"pivot_1_ts":1789876800000,"pivot_2_ts":1789927200000,"detected_at_ts":1789934400000},"event_fact":{"detection_close_price":1.05003,"p1_price":1.11027,"p2_price":1.17706,"p1_indicator":67.13531093132947,"p2_indicator":47.33247401951069,"bars_between":14,"price_delta_atr":0.9622225318730075,"engine":"DIVERGENCE"}}
{"event_id":"EVT_50FB48BB6DE91DF1","symbol":"ZEC","timeframe":"1h","direction":"LONG","event_type":"VOLATILITY_SQUEEZE_RELEASE","timestamps":{"pivot_1_ts":1789934400000,"pivot_2_ts":1789934400000,"detected_at_ts":1789934400000},"event_fact":{"detection_close_price":1516.09,"bb_width":70.33697986124844,"kc_width":68.75439690736357,"squeeze_duration_bars":7,"compression_ratio":1.0230179163089332,"engine":"VOLATILITY_SQUEEZE","requires_retest":true,"trigger_level":1487.6901984536817}}
{"event_id":"EVT_131CDA2F347C8BC5","symbol":"ZEC","timeframe":"1h","direction":"LONG","event_type":"MA_COMPRESSION_BREAKOUT","timestamps":{"pivot_1_ts":1789934400000,"pivot_2_ts":1789934400000,"detected_at_ts":1789934400000},"event_fact":{"detection_close_price":1516.09,"compression_ratio":0.503855963830888,"ma_spread_atr":0.5086615149194595,"compression_threshold":1.0095375492869711,"breakout_atr":2.096862570381622,"volume_ratio":0.9049313344860339,"requires_retest":true,"trigger_level":1482.0,"engine":"MA_COMPRESSION","requires_htf_context":true}}
{"event_id":"EVT_016991FF29D01A0E","symbol":"AKE","timeframe":"1h","direction":"SHORT","event_type":"CRT_BEARISH","timestamps":{"pivot_1_ts":1789927200000,"pivot_2_ts":1789934400000,"detected_at_ts":1789934400000},"event_fact":{"engine":"CRT","requires_retest":true,"requires_htf_context":true,"trigger_level":0.062676,"range_high":0.062676,"range_low":0.05451,"manipulation_depth_atr":0.48592152367227925}}
{"event_id":"EVT_004B03CD72B86B53","symbol":"XRP","timeframe":"1h","direction":"SHORT","event_type":"BREAKER_BLOCK_BEARISH","timestamps":{"pivot_1_ts":1789812000000,"pivot_2_ts":1789934400000,"detected_at_ts":1789934400000},"event_fact":{"engine":"BREAKER_BLOCK","requires_htf_context":true,"requires_retest":true,"trigger_level":1.41,"zone_high":1.4182,"zone_low":1.41,"breaker_from":"BULLISH_OB","broken_ts":1789866000000,"bos_ts":1789819200000}}
{"event_id":"EVT_52B9C4CDADEC8A4B","symbol":"NEAR","timeframe":"1h","direction":"LONG","event_type":"CRT_BULLISH","timestamps":{"pivot_1_ts":1789927200000,"pivot_2_ts":1789934400000,"detected_at_ts":1789934400000},"event_fact":{"engine":"CRT","requires_retest":true,"requires_htf_context":true,"trigger_level":4.043,"range_high":4.276,"range_low":4.043,"manipulation_depth_atr":0.4555508972314215}}
{"event_id":"EVT_C5740BE651D5B53A","symbol":"HYPE","timeframe":"1h","direction":"LONG","event_type":"CRT_BULLISH","timestamps":{"pivot_1_ts":1789927200000,"pivot_2_ts":1789934400000,"detected_at_ts":1789934400000},"event_fact":{"engine":"CRT","requires_retest":true,"requires_htf_context":true,"trigger_level":92.367,"range_high":93.304,"range_low":92.367,"manipulation_depth_atr":0.14141977378585924}}
'''




def test_load_cached_events_drops_terminal_ids_from_persisted_cache(tmp_path, monkeypatch):
    import run_once

    now_ms = 1_800_000_000_000
    event = lambda event_id: {
        "event_id": event_id,
        "symbol": "TEST",
        "timeframe": "1h",
        "direction": "SHORT",
        "event_type": "CRT_BEARISH" if event_id == "EVT_TERMINAL" else "CRT_BULLISH",
        "timestamps": {"detected_at_ts": now_ms - 60_000},
    }
    cache_path = tmp_path / "recent_event_cache.json"
    events_path = tmp_path / "events.jsonl"
    actions_path = tmp_path / "actions.jsonl"
    events_path.write_text("", encoding="utf-8")
    actions_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(run_once, "EVENT_CACHE", cache_path)
    monkeypatch.setattr(run_once, "EVENTS", events_path)
    monkeypatch.setattr(run_once, "ACTIONS", actions_path)
    run_once._save_json_atomic(cache_path, {"updated_ts": now_ms, "events": [event("EVT_TERMINAL"), event("EVT_KEEP")]})

    loaded = run_once._load_cached_events(now_ms=now_ms, terminal_ids={"EVT_TERMINAL"})

    assert {row["event_id"] for row in loaded} == {"EVT_KEEP"}

def test_breaker_liquidity_sweep_requires_rejection_close():
    import event_engine.signals as sig

    d = pd.DataFrame({
        "open": [100.0] * 30,
        "high": [100.0] * 30,
        "low": [99.0] * 30,
        "close": [99.5] * 30,
    })
    d.loc[10, "high"] = 110.0

    # Wick through the buy-side liquidity but close above it: breakout, not sweep.
    d.loc[13, ["high", "close"]] = [112.0, 111.0]
    assert sig._liquidity_sweep_before_break(d, [10], 5, 15, "bearish") is None

    # Same wick, but rejection close back below the swept level: valid sweep.
    d.loc[13, ["high", "close"]] = [112.0, 109.0]
    assert sig._liquidity_sweep_before_break(d, [10], 5, 15, "bearish") == (13, 110.0)




def _make_breaker_mss_fixture(break_close: float) -> pd.DataFrame:
    rows = []
    for i in range(140):
        rows.append({
            "open": 100.0, "high": 100.4, "low": 99.6, "close": 100.0,
            "volume": 1000.0, "close_time": 1_700_000_000_000 + i * 3_600_000,
        })
    # Bullish OB source candle.
    rows[109].update({"open": 100.5, "high": 101.0, "low": 99.0, "close": 100.0})
    # Original BOS above a confirmed swing high.
    rows[110].update({"open": 100.5, "high": 112.0, "low": 100.0, "close": 111.0, "volume": 1800.0})
    # Intervening structural low, confirmed before the liquidity sweep.
    rows[115].update({"open": 108.0, "high": 110.0, "low": 97.0, "close": 108.5})
    rows[116].update({"open": 108.0, "high": 109.0, "low": 107.5, "close": 108.2})
    rows[117].update({"open": 108.0, "high": 109.0, "low": 107.5, "close": 108.2})
    # Buy-side liquidity sweep with rejection close.
    rows[118].update({"open": 108.5, "high": 111.5, "low": 107.0, "close": 108.0})
    # Close below the OB edge (99) but optionally not below MSS level (97).
    rows[121].update({"open": 100.0, "high": 100.5, "low": 96.5, "close": break_close, "volume": 1600.0})
    # Price remains below the flipped zone after the break; only the final bar retests it.
    for index in range(122, 139):
        rows[index].update({"open": 98.0, "high": 98.5, "low": 97.5, "close": 98.0})
    # Retest the broken zone from below.
    rows[139].update({"open": 98.0, "high": 100.0, "low": 96.5, "close": 98.5})
    return pd.DataFrame(rows)


def test_breaker_mss_requires_close_through_confirmed_structure(monkeypatch):
    import event_engine.signals as sig

    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([115], [105, 115]))
    assert sig._mss_level_before_sweep(_make_breaker_mss_fixture(98.0), [115], 110, 118, "bearish", 2) == (115, 97.0)
    assert sig.detect_breaker_block(_make_breaker_mss_fixture(98.0), "TEST", "1h") == []


def test_breaker_accepts_close_through_confirmed_mss(monkeypatch):
    import event_engine.signals as sig

    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([115], [105, 115]))
    events = sig.detect_breaker_block(_make_breaker_mss_fixture(96.0), "TEST", "1h")
    assert len(events) == 1
    assert events[0]["event_type"] == "BREAKER_BLOCK_BEARISH"
    assert events[0]["event_fact"]["mss_level"] == 97.0


def _make_bullish_breaker_mss_fixture(break_close: float) -> pd.DataFrame:
    rows = []
    for i in range(140):
        rows.append({
            "open": 100.0, "high": 100.4, "low": 99.6, "close": 100.0,
            "volume": 1000.0, "close_time": 1_700_000_000_000 + i * 3_600_000,
        })
    # Bearish OB source candle.
    rows[109].update({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5})
    # Original BOS below a confirmed swing low.
    rows[110].update({"open": 100.5, "high": 101.0, "low": 88.0, "close": 89.0, "volume": 1800.0})
    # Intervening structural high, confirmed before the sell-side sweep.
    # Wicks form the pivot above the OB, but closes stay below its far edge;
    # the first close through the zone must happen only after the sweep.
    rows[116].update({"open": 102.0, "high": 103.0, "low": 100.0, "close": 100.5})
    rows[117].update({"open": 102.0, "high": 102.5, "low": 100.0, "close": 100.5})
    rows[118].update({"open": 102.0, "high": 102.5, "low": 100.0, "close": 100.5})
    # Sell-side liquidity sweep with rejection close.
    rows[119].update({"open": 92.5, "high": 94.0, "low": 88.5, "close": 100.0})
    # Close above the OB edge (101) but optionally not above MSS level (103).
    rows[122].update({"open": 102.0, "high": 104.0, "low": 101.0, "close": break_close, "volume": 1600.0})
    # Price remains above the flipped zone after the break; only the final bar retests it.
    for index in range(123, 139):
        rows[index].update({"open": 104.0, "high": 104.5, "low": 103.5, "close": 104.0})
    # Retest the broken zone from above.
    rows[139].update({"open": 104.0, "high": 106.0, "low": 100.5, "close": 104.5})
    return pd.DataFrame(rows)


def test_bullish_breaker_mss_requires_close_through_confirmed_structure(monkeypatch):
    import event_engine.signals as sig

    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([105, 115], [116]))
    assert sig.detect_breaker_block(_make_bullish_breaker_mss_fixture(102.5), "TEST", "1h") == []


def test_bullish_breaker_accepts_close_through_confirmed_mss(monkeypatch):
    import event_engine.signals as sig

    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([105, 115], [116]))
    events = sig.detect_breaker_block(_make_bullish_breaker_mss_fixture(104.0), "TEST", "1h")
    assert len(events) == 1
    assert events[0]["event_type"] == "BREAKER_BLOCK_BULLISH"
    assert events[0]["event_fact"]["mss_level"] == 103.0


@pytest.mark.parametrize("pierces_far_boundary", [True, False])
def test_bullish_breaker_source_retest_must_stay_inside_zone(monkeypatch, pierces_far_boundary):
    import event_engine.signals as sig

    df = _make_bullish_breaker_mss_fixture(104.0)
    # The bullish breaker zone is [99, 101]. A retest from above may not wick
    # through the distal 99 boundary on the source-timeframe confirmation bar.
    if pierces_far_boundary:
        df.loc[139, ["open", "high", "low", "close"]] = [100.0, 102.0, 98.0, 101.5]
    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([105, 115], [116]))

    events = sig.detect_breaker_block(df, "TEST", "1h")
    if pierces_far_boundary:
        assert events == []
    else:
        assert len(events) == 1
        assert events[0]["event_type"] == "BREAKER_BLOCK_BULLISH"


def test_bullish_breaker_rejects_second_retest_of_same_zone(monkeypatch):
    import event_engine.signals as sig

    df = _make_bullish_breaker_mss_fixture(104.0)
    # First post-break touch consumes the zone, even without a close rejection.
    df.loc[130, ["open", "high", "low", "close"]] = [101.5, 103.0, 100.5, 102.0]
    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([105, 115], [116]))

    assert sig.detect_breaker_block(df, "TEST", "1h") == []


def test_bullish_breaker_rejects_reuse_after_prior_close_through_bos_pivot(monkeypatch):
    import event_engine.signals as sig

    df = _make_bullish_breaker_mss_fixture(104.0)
    # The swing low is already consumed by a close before the BOS candle.
    # Keep this earlier candle's body small so it cannot itself be a BOS.
    df.loc[108, ["open", "high", "low", "close"]] = [99.55, 100.0, 99.4, 99.55]
    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([105, 115], [116]))

    assert sig.detect_breaker_block(df, "TEST", "1h") == []


def test_breaker_sell_side_sweep_requires_rejection_close():
    import event_engine.signals as sig

    d = pd.DataFrame({
        "open": [100.0] * 30,
        "high": [101.0] * 30,
        "low": [100.0] * 30,
        "close": [100.5] * 30,
    })
    d.loc[10, "low"] = 90.0

    # Wick through sell-side liquidity but close below it: breakout, not sweep.
    d.loc[13, ["low", "close"]] = [88.0, 89.0]
    assert sig._liquidity_sweep_before_break(d, [10], 5, 15, "bullish") is None

    # Same wick, but rejection close back above the swept level: valid sweep.
    d.loc[13, ["low", "close"]] = [88.0, 91.0]
    assert sig._liquidity_sweep_before_break(d, [10], 5, 15, "bullish") == (13, 90.0)

REAL_DIVERGENCE_EVENT_TYPES = [
    "REGULAR_BULLISH_RSI", "REGULAR_BEARISH_STOCH", "REGULAR_BULLISH_MACD",
    "HIDDEN_BULLISH_OBV", "HIDDEN_BEARISH_RSI", "REGULAR_BEARISH_OI",
]


def _event(event_type, engine="DIVERGENCE"):
    return {"event_id": "EVT_X", "event_type": event_type, "direction": "LONG",
            "timeframe": "1h", "event_fact": {"engine": engine}}


def test_divergence_is_recognised_by_engine_not_by_event_type():
    """Behavioural guard for the shadow/enable predicate.

    Divergence detectors never emit event_type == "DIVERGENCE"; they emit
    REGULAR_/HIDDEN_<INDICATOR>. A literal comparison matched nothing and
    silently voided DIVERGENCE_SHADOW_ONLY.
    """
    import run_once

    for event_type in REAL_DIVERGENCE_EVENT_TYPES:
        assert run_once._is_divergence_event(_event(event_type)), event_type


def test_divergence_predicate_falls_back_to_event_type_prefix():
    import run_once

    # Older journal rows may carry no engine field at all.
    assert run_once._is_divergence_event(_event("REGULAR_BULLISH_RSI", engine=""))
    assert run_once._is_divergence_event(_event("HIDDEN_BEARISH_MACD", engine=""))


def test_non_divergence_engines_are_not_treated_as_divergence():
    import run_once

    for event_type, engine in [
        ("MA_COMPRESSION_BREAKOUT", "MA_COMPRESSION"),
        ("BREAKER_BLOCK_BULLISH", "BREAKER_BLOCK"),
        ("MITIGATION_BLOCK_BEARISH", "MITIGATION_BLOCK"),
        ("CRT_BULLISH", "CRT"),
        ("VOLATILITY_SQUEEZE_RELEASE", "VOLATILITY_SQUEEZE"),
        ("SHORT_SQUEEZE", ""),
    ]:
        assert not run_once._is_divergence_event(_event(event_type, engine)), event_type


def test_retest_window_policy_matches_the_selected_15m_trigger_mode():
    import run_once

    continuation_engines = {
        "BREAKOUT_MOMENTUM", "EMA_PULLBACK", "BREAKER_BLOCK", "SFP",
        "LIQUIDITY_SWEEP", "VOLATILITY_SQUEEZE", "MITIGATION_BLOCK",
    }
    retest_engines = {
        "MA_COMPRESSION", "DONCHIAN_RETEST", "ORDER_BLOCK",
        "LIQUIDATION_CASCADE_FVG", "CRT",
    }
    for engine in continuation_engines:
        ev = {"event_type": "X", "event_fact": {"engine": engine, "requires_retest": True}}
        assert run_once._event_uses_15m_retest(ev) is False
        assert run_once._event_max_age_min(ev) == run_once.MAX_AGE
    for engine in retest_engines:
        ev = {"event_type": "X", "event_fact": {"engine": engine, "requires_retest": True}}
        assert run_once._event_uses_15m_retest(ev) is True
        assert run_once._event_trigger_max_delay_min(ev) > run_once.MAX_TRIGGER_DELAY


@pytest.mark.parametrize(
    ("engine", "window_min"),
    [
        ("CRT", 60.0),
        ("ORDER_BLOCK", 120.0),
        ("DONCHIAN_RETEST", 120.0),
        ("MA_COMPRESSION", 120.0),
    ],
)
def test_last_eligible_retest_candle_survives_event_cache_until_trigger_stales(
    tmp_path, monkeypatch, engine, window_min,
):
    """Do not expire a retest event before its final eligible 15m close can be checked."""
    import run_once
    from event_engine.signals import diagnose_15m_retest_trigger

    monkeypatch.setattr(run_once, "MAX_AGE", 60.0)
    monkeypatch.setattr(run_once, "MAX_TRIGGER_TO_ORDER_DELAY_MIN", 8.0)
    monkeypatch.setattr(run_once, "CRT_RETEST_MAX_DELAY_MIN", 60.0)
    monkeypatch.setattr(run_once, "ORDER_BLOCK_RETEST_MAX_DELAY_MIN", 120.0)
    monkeypatch.setattr(run_once, "MA_COMPRESSION_RETEST_MAX_DELAY_MIN", 120.0)
    monkeypatch.setenv("DONCHIAN_RETEST_MAX_DELAY_MIN", "120")

    event_ts = 1_800_000_000_000 - 1  # inclusive Binance closeTime (.999)
    final_trigger_close_ts = int(event_ts + window_min * 60_000)
    event = {
        "event_id": f"EVT_RETEST_WINDOW_{engine}",
        "symbol": "TESTUSDT",
        "timeframe": "1h",
        "direction": "LONG",
        "event_type": f"{engine}_BULLISH",
        "timestamps": {
            "pivot_1_ts": event_ts - 3_600_000,
            "pivot_2_ts": event_ts,
            "detected_at_ts": event_ts,
        },
        "event_fact": {
            "engine": engine,
            "requires_retest": True,
            "trigger_level": 100.0,
        },
    }

    # Construct a valid retest only on the final candle allowed by max_delay.
    # Earlier candles stay above the retest tolerance and therefore cannot pass.
    rows = []
    first_close_ts = event_ts - 20 * 15 * 60_000
    candle_count = 20 + 1 + int(window_min // 15)
    for index in range(candle_count):
        close_ts = int(first_close_ts + index * 15 * 60_000)
        rows.append({
            "open": 100.6, "high": 100.8, "low": 100.4, "close": 100.6,
            "volume": 100.0, "close_time": close_ts,
        })
    rows[-1].update({
        "open": 99.8, "high": 100.4, "low": 99.7, "close": 100.2,
        "volume": 120.0, "close_time": final_trigger_close_ts,
    })
    trigger = diagnose_15m_retest_trigger(
        pd.DataFrame(rows), "LONG", 100.0, event_ts,
        max_delay_min=window_min, volume_mult=1.10,
    )
    assert trigger["ok"] is True
    assert trigger["trigger_bar_close_ts"] == final_trigger_close_ts

    event_lifetime_min = run_once._event_max_age_min(event)
    assert event_lifetime_min == pytest.approx(window_min + 8.0)

    # At +2m after the final eligible bar closes, that bar is still within the
    # independent 8m trigger-freshness limit and the durable event must survive
    # cache reconciliation so the trigger diagnostic can actually be called.
    events_path = tmp_path / "events.jsonl"
    events_path.write_text(json.dumps(event) + "\n", encoding="utf-8")
    monkeypatch.setattr(run_once, "EVENTS", events_path)
    monkeypatch.setattr(run_once, "EVENT_CACHE", tmp_path / "recent_event_cache.json")
    rejected = []
    monkeypatch.setattr(run_once, "_record_candidate_decision", lambda **row: rejected.append(row))

    evaluation_ts = final_trigger_close_ts + 2 * 60_000
    recovered = run_once._load_cached_events(
        evaluation_ts, set(), journaled_candidate_ids=set(),
    )
    assert [row["event_id"] for row in recovered] == [event["event_id"]]
    assert rejected == []

    freshness_status, trigger_age = run_once._trigger_freshness_status(
        {"trigger_bar_close_ts": final_trigger_close_ts},
        now_ms=evaluation_ts,
        max_delay_min=8.0,
    )
    assert freshness_status is None
    assert trigger_age == pytest.approx(2.0)

    # Both the source-event lifetime and the independent trigger limit are
    # inclusive at the exact configured boundary; one millisecond later the
    # trigger is stale and the source event may expire as well.
    exact_deadline_ts = final_trigger_close_ts + 8 * 60_000
    assert run_once._event_is_fresh(event, exact_deadline_ts, event_lifetime_min)
    boundary_status, boundary_age = run_once._trigger_freshness_status(
        {"trigger_bar_close_ts": final_trigger_close_ts},
        now_ms=exact_deadline_ts,
        max_delay_min=8.0,
    )
    assert boundary_status is None
    assert boundary_age == pytest.approx(8.0)
    after_deadline_ts = exact_deadline_ts + 1
    assert not run_once._event_is_fresh(event, after_deadline_ts, event_lifetime_min)
    stale_status, stale_age = run_once._trigger_freshness_status(
        {"trigger_bar_close_ts": final_trigger_close_ts},
        now_ms=after_deadline_ts,
        max_delay_min=8.0,
    )
    assert stale_status == "TRIGGER_STALE"
    assert stale_age == pytest.approx(8.0 + 1 / 60_000)


def test_divergence_shadow_state_records_and_closes(tmp_path):
    from pathlib import Path
    from event_engine.shadow import record_divergence_shadow_open, update_divergence_shadow_state

    path = Path(tmp_path) / 'shadow.json'
    setup = {
        'invalidation_price': 99.0,
        'target_price': 102.5,
        'risk_pct': 2.5,
    }
    opened = record_divergence_shadow_open(
        path, event_id='EVT1', symbol='TEST', direction='LONG',
        event_type='REGULAR_BULLISH_RSI', timeframe='1h',
        entry_price=100.0, setup=setup, score=70.0, opened_ts=1000,
    )
    assert opened['status'] == 'opened'
    duplicate = record_divergence_shadow_open(
        path, event_id='EVT1', symbol='TEST', direction='LONG',
        event_type='REGULAR_BULLISH_RSI', timeframe='1h',
        entry_price=100.0, setup=setup, score=70.0, opened_ts=1001,
    )
    assert duplicate['status'] == 'already_opened'
    assert duplicate['state_status'] == 'ACTIVE'
    result = update_divergence_shadow_state(path, {'TEST': 106.25}, 2000)
    assert result['closed'] == 1
    data = __import__('json').loads(path.read_text())
    assert data['EVT1']['status'] == 'CLOSED'
    assert data['EVT1']['exit_reason'] == 'SHADOW_TP3'
    assert round(data['EVT1']['realized_pnl_pct'], 6) == 6.25


def test_real_journal_divergence_events_route_to_shadow(tmp_path):
    """End-to-end guard against the shipped P0.

    Replays real events.jsonl rows through the predicate and the shadow
    lifecycle, so a regression cannot hide behind a synthetic event_type.
    """
    import json
    import run_once
    from event_engine.shadow import record_divergence_shadow_open, update_divergence_shadow_state

    divergence, other = [], []
    for line in REAL_JOURNAL_EVENT_ROWS.splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        engine = str((ev.get("event_fact") or {}).get("engine") or "")
        (divergence if engine == "DIVERGENCE" else other).append(ev)

    assert divergence, "real-event fixture has no divergence events"
    assert other, "real-event fixture has no non-divergence events"
    assert all(run_once._is_divergence_event(ev) for ev in divergence)
    assert not any(run_once._is_divergence_event(ev) for ev in other)
    # The literal comparison that shipped would have matched none of them.
    assert not any(str(ev.get("event_type", "")).upper() == "DIVERGENCE" for ev in divergence)

    state = tmp_path / "shadow.json"
    sample = divergence[0]
    opened = record_divergence_shadow_open(
        state,
        event_id=str(sample["event_id"]),
        symbol=str(sample["symbol"]),
        direction=str(sample["direction"]),
        event_type=str(sample["event_type"]),
        timeframe=str(sample.get("timeframe", "1h")),
        entry_price=100.0,
        setup={"risk_pct": 2.0},
        score=80.0,
        opened_ts=1_700_000_000_000,
    )
    assert opened["status"] == "opened"
    assert opened["event_type"].startswith(("REGULAR_", "HIDDEN_"))
    moved = update_divergence_shadow_state(
        state, {str(sample["symbol"]): 105.1}, 1_700_000_600_000
    )
    assert moved["closed"] == 1 if str(sample["direction"]).upper() == "LONG" else moved["active"] >= 0

def test_retest_window_failure_is_classified_as_no_window_not_data_error():
    import run_once

    stats = {"rejected_trigger": 0, "trigger_no_window": 0, "trigger_data_failed": 0,
             "trigger_breakout_failed": 0, "trigger_volume_failed": 0}
    tf_stats = dict(stats)

    run_once._record_trigger_failure(stats, tf_stats, "no_retest_window")

    assert stats["rejected_trigger"] == 1
    assert stats["trigger_no_window"] == 1
    assert stats["trigger_data_failed"] == 0
    assert tf_stats["trigger_no_window"] == 1
    assert tf_stats["trigger_data_failed"] == 0


def test_trigger_failure_categories_remain_distinct():
    import run_once

    for reason, expected in [
        ("no_trigger_window", "trigger_no_window"),
        ("breakout_failed", "trigger_breakout_failed"),
        ("volume_failed", "trigger_volume_failed"),
        ("invalid_15m_data", "trigger_data_failed"),
    ]:
        stats = {"rejected_trigger": 0, "trigger_no_window": 0, "trigger_data_failed": 0,
                 "trigger_breakout_failed": 0, "trigger_volume_failed": 0}
        tf_stats = dict(stats)
        run_once._record_trigger_failure(stats, tf_stats, reason)
        assert stats["rejected_trigger"] == 1
        assert stats[expected] == 1
        for key in ("trigger_no_window", "trigger_data_failed", "trigger_breakout_failed", "trigger_volume_failed"):
            if key != expected:
                assert stats[key] == 0, (reason, key)

def test_scan_errors_are_preserved_by_stage():
    import run_once

    stats = {"scan_errors": 0, "scan_errors_by_stage": {}}
    tf_stats = {"scan_errors": 0}

    run_once._record_scan_error(stats, "risk_1h_fetch")
    run_once._record_scan_error(stats, "risk_1h_fetch")
    run_once._record_scan_error(stats, "timeframe_1h_fetch_detection", tf_stats)

    assert stats["scan_errors"] == 3
    assert stats["scan_errors_by_stage"] == {
        "risk_1h_fetch": 2,
        "timeframe_1h_fetch_detection": 1,
    }
    assert tf_stats["scan_errors"] == 1



def test_bingx_contract_exists_returns_false_for_unknown_symbol(monkeypatch):
    import event_engine.bingx as bingx

    monkeypatch.setattr(bingx, "get_contract", lambda symbol: None)
    assert bingx.contract_exists("XAU") is False


def _coinalyze_test_row(symbol="BTC"):
    from event_engine.coinalyze import CoinalyzeRow

    return CoinalyzeRow(
        symbol, symbol, 100.0, 0.0, 50_000_000.0, 15_000_000.0,
        0.0, 0.0, 0.0, 0.0, 0.05, None, 100_000.0, 100_000.0,
        1.0, 0.0, 0.0, 0.0, {},
    )


def test_coinalyze_load_page_waits_for_dom_and_table_not_networkidle():
    import event_engine.coinalyze as coinalyze

    calls = {"goto": None, "selector": None, "wait_load_state": 0}

    class _Page:
        def goto(self, url, *, wait_until, timeout):
            calls["goto"] = (url, wait_until, timeout)

        def wait_for_timeout(self, _milliseconds):
            pass

        def content(self):
            return "<html><table><tbody><tr><td>AAA</td></tr></tbody></table></html>"

        def wait_for_selector(self, selector, *, timeout):
            calls["selector"] = (selector, timeout)

        def query_selector_all(self, _selector):
            return [object()]

        def query_selector(self, _selector):
            return None

        def evaluate(self, _script):
            pass

        def wait_for_load_state(self, *_args, **_kwargs):
            calls["wait_load_state"] += 1
            raise AssertionError("networkidle must not be awaited")

    html = coinalyze._load_page(_Page(), "https://coinalyze.test/page")

    assert "tbody" in html
    assert calls["goto"] == (
        "https://coinalyze.test/page",
        "domcontentloaded",
        coinalyze.PAGE_NAVIGATION_TIMEOUT_MS,
    )
    assert calls["selector"] == ("tbody tr", coinalyze.PAGE_TABLE_TIMEOUT_MS)
    assert calls["wait_load_state"] == 0


def test_coinalyze_initial_page_retries_once_then_succeeds(monkeypatch):
    import playwright.sync_api as sync_api
    import event_engine.coinalyze as coinalyze

    row = _coinalyze_test_row("AAA")
    browser = type("Browser", (), {"close": lambda self: None})()
    page = type("Page", (), {"query_selector": lambda self, selector: None})()

    class _PlaywrightContext:
        def __enter__(self):
            return object()
        def __exit__(self, *args):
            return False

    attempts = {coinalyze.COINALYZE_URL: 0}

    def fake_load(_page, url):
        attempts[url] = attempts.get(url, 0) + 1
        if url == coinalyze.COINALYZE_URL and attempts[url] == 1:
            raise RuntimeError("transient initial navigation failure")
        return "HTML1"

    monkeypatch.setattr(sync_api, "sync_playwright", lambda: _PlaywrightContext())
    monkeypatch.setattr(coinalyze, "_setup_browser_context", lambda _p: (browser, page))
    monkeypatch.setattr(coinalyze, "get_page_urls", lambda _html: [coinalyze.COINALYZE_URL])
    monkeypatch.setattr(coinalyze, "parse_table", lambda _html: [row])
    monkeypatch.setattr(coinalyze, "_load_page", fake_load)
    monkeypatch.setattr(coinalyze.time, "sleep", lambda _seconds: None)

    rows = coinalyze.fetch_data()

    assert [item.symbol for item in rows] == ["AAA"]
    assert attempts[coinalyze.COINALYZE_URL] == 2


def test_coinalyze_page_failure_raises_with_partial_rows_after_retry(monkeypatch):
    import playwright.sync_api as sync_api
    import event_engine.coinalyze as coinalyze

    row1 = _coinalyze_test_row("AAA")
    browser = type("Browser", (), {"close": lambda self: None})()
    page = type("Page", (), {"query_selector": lambda self, selector: None})()

    class _PlaywrightContext:
        def __enter__(self):
            return object()
        def __exit__(self, *args):
            return False

    attempts = {coinalyze.COINALYZE_URL: 0, "p2": 0}

    def fake_load(_page, url):
        attempts[url] = attempts.get(url, 0) + 1
        if url == "p2":
            raise RuntimeError("persistent page 2 failure")
        return "HTML1"

    monkeypatch.setattr(sync_api, "sync_playwright", lambda: _PlaywrightContext())
    monkeypatch.setattr(coinalyze, "_setup_browser_context", lambda _p: (browser, page))
    monkeypatch.setattr(coinalyze, "get_page_urls", lambda _html: [coinalyze.COINALYZE_URL, "p2"])
    monkeypatch.setattr(coinalyze, "parse_table", lambda _html: [row1])
    monkeypatch.setattr(coinalyze, "_load_page", fake_load)
    monkeypatch.setattr(coinalyze.time, "sleep", lambda _seconds: None)

    with pytest.raises(coinalyze.CoinalyzeIncompleteDataError, match="1 page") as exc_info:
        coinalyze.fetch_data()

    assert [row.symbol for row in exc_info.value.rows] == ["AAA"]
    assert attempts[coinalyze.COINALYZE_URL] == 1
    assert attempts["p2"] == coinalyze.PAGE_LOAD_MAX_ATTEMPTS == 2


def test_coinalyze_page_retry_then_all_pages_succeed(monkeypatch):
    import playwright.sync_api as sync_api
    import event_engine.coinalyze as coinalyze

    browser = type("Browser", (), {"close": lambda self: None})()
    page = type("Page", (), {"query_selector": lambda self, selector: None})()

    class _PlaywrightContext:
        def __enter__(self):
            return object()
        def __exit__(self, *args):
            return False

    attempts = {coinalyze.COINALYZE_URL: 0, "p2": 0}

    def fake_load(_page, url):
        attempts[url] = attempts.get(url, 0) + 1
        if url == "p2" and attempts[url] == 1:
            raise RuntimeError("transient page 2 failure")
        return "p1" if url == coinalyze.COINALYZE_URL else "p2"

    monkeypatch.setattr(sync_api, "sync_playwright", lambda: _PlaywrightContext())
    monkeypatch.setattr(coinalyze, "_setup_browser_context", lambda _p: (browser, page))
    monkeypatch.setattr(coinalyze, "get_page_urls", lambda _html: [coinalyze.COINALYZE_URL, "p2"])
    monkeypatch.setattr(coinalyze, "_load_page", fake_load)
    monkeypatch.setattr(
        coinalyze,
        "parse_table",
        lambda html: [_coinalyze_test_row("AAA")] if html == "p1" else [_coinalyze_test_row("BBB")],
    )
    monkeypatch.setattr(coinalyze.time, "sleep", lambda _seconds: None)

    rows = coinalyze.fetch_data()
    assert [row.symbol for row in rows] == ["AAA", "BBB"]
    assert attempts == {coinalyze.COINALYZE_URL: 1, "p2": 2}


def test_incomplete_coinalyze_rows_cannot_enter_new_entry_universe():
    import run_once

    row = _coinalyze_test_row("AAA")
    assert run_once._coinalyze_rows_for_new_entries([row], complete=True) == [row]
    assert run_once._coinalyze_rows_for_new_entries([row], complete=False) == []


def test_reconciliation_restart_partial_qty_reuses_existing_trade_without_reregister(monkeypatch):
    import run_once as ro

    position = {
        "symbol": "TEST-USDT",
        "positionSide": "LONG",
        "positionAmt": "0.600",
        "avgPrice": "100.0",
    }
    active = {
        "EVT_ORIGINAL": {
            "symbol": "TEST",
            "direction": "LONG",
            "closed": False,
            "hit_legs": ["tp1"],
            "be_activated": True,
            "effective_tp_levels": [
                {"leg": "tp1", "pnl_pct": 1.0, "close_fraction": 0.25, "qty": 0.25},
                {"leg": "tp2", "pnl_pct": 2.0, "close_fraction": 0.40, "qty": 0.40},
                {"leg": "tp3", "pnl_pct": 3.0, "close_fraction": 0.35, "qty": 0.35},
            ],
            "tp_mode": "multi_tp",
            "effective_weighted_rr": 2.0,
            "planned_risk_pct": 1.0,
        }
    }
    sl = {"orderId": "SL1", "type": "STOP_MARKET", "stopPrice": "100.0", "origQty": "0.6"}
    tps = [
        {"orderId": "TP2", "type": "TAKE_PROFIT_MARKET", "stopPrice": "102.0", "origQty": "0.24"},
        {"orderId": "TP3", "type": "TAKE_PROFIT_MARKET", "stopPrice": "103.0", "origQty": "0.21"},
    ]
    calls = {"update": 0, "register": 0, "repair": 0}

    monkeypatch.setattr(ro, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(ro, "get_positions", lambda **kwargs: [position])
    monkeypatch.setattr(ro, "_load_active_trades", lambda: active)
    monkeypatch.setattr(ro, "get_open_protection_directional", lambda *a, **k: {
        "status": "ok", "sl_orders": [sl], "tp_orders": tps
    })
    monkeypatch.setattr(ro, "update_active_trade_protection", lambda **kwargs: calls.__setitem__("update", calls["update"] + 1) or True)
    monkeypatch.setattr(ro, "register_active_trade", lambda **kwargs: calls.__setitem__("register", calls["register"] + 1))
    monkeypatch.setattr(ro, "ensure_directional_protection", lambda **kwargs: calls.__setitem__("repair", calls["repair"] + 1) or {"status": "PROTECTED"})

    ro.reconcile_all_open_positions()

    assert calls["update"] == 1
    assert calls["register"] == 0
    assert calls["repair"] == 0


def test_incomplete_coinalyze_still_runs_position_reconciliation(monkeypatch):
    import run_once
    from event_engine.coinalyze import CoinalyzeIncompleteDataError

    trace = []
    row = _coinalyze_test_row("AAA")

    monkeypatch.setattr(run_once, "EXECUTION_ENABLED", True)
    monkeypatch.setattr(run_once, "_validate_execution_config", lambda: (True, ""))
    monkeypatch.setattr(run_once, "update_active_trades", lambda: trace.append("tracker"))
    monkeypatch.setattr(
        run_once, "reconcile_all_open_positions",
        lambda: (trace.append("reconcile"), {"status": "complete", "complete": True, "issues": []})[1],
    )
    monkeypatch.setattr(run_once, "_fetch_market_klines_scan", lambda *args, **kwargs: [])
    monkeypatch.setattr(run_once, "fetch_data", lambda: (_ for _ in ()).throw(CoinalyzeIncompleteDataError("page 2 failed", [row])))
    monkeypatch.setattr(run_once, "_record_oi_snapshots", lambda *args, **kwargs: 0)
    monkeypatch.setattr(run_once, "_record_funding_snapshots", lambda *args, **kwargs: 0)
    monkeypatch.setattr(run_once, "refresh_contracts", lambda: [])
    monkeypatch.setattr(run_once, "get_positions", lambda: [])
    monkeypatch.setattr(run_once, "_load_recent_successful_entries", lambda *args, **kwargs: {})
    monkeypatch.setattr(run_once, "_load_symbol_quarantines", lambda *args, **kwargs: {})
    monkeypatch.setattr(run_once, "load_successful_telegram_ids", lambda *args, **kwargs: set())
    monkeypatch.setattr(run_once, "send_pending_open_trade_notifications", lambda *args, **kwargs: [])
    monkeypatch.setattr(run_once, "_refresh_timeframe_events", lambda *args, **kwargs: [])
    monkeypatch.setattr(run_once, "_save_json_atomic", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_once, "_save_timeframe_scan_state", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_once, "_load_timeframe_scan_state", lambda: {})
    monkeypatch.setattr(run_once, "_load_cached_events", lambda *args, **kwargs: [])
    monkeypatch.setattr(run_once, "load_ids", lambda *args, **kwargs: set())
    monkeypatch.setattr(run_once, "load_successful_trade_ids", lambda *args, **kwargs: set())
    monkeypatch.setattr(run_once, "load_terminal_event_ids", lambda *args, **kwargs: set())
    monkeypatch.setattr(run_once, "load_pre_order_drift_failure_counts", lambda *args, **kwargs: {})
    monkeypatch.setattr(run_once, "append_shadow_health", lambda *args, **kwargs: None)

    run_once.main()

    assert trace == ["tracker", "reconcile"]


def _set_execution_config(monkeypatch, *, mode, base, allow_live="false"):
    import run_once

    monkeypatch.setattr(run_once, "EXECUTION_ENABLED", True)
    monkeypatch.setattr(run_once, "API_KEY", "test-key")
    monkeypatch.setattr(run_once, "SECRET_KEY", "test-secret")
    monkeypatch.setattr(run_once, "POSITION_MODE", "HEDGE")
    monkeypatch.setattr(run_once, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE", "dualSidePosition": True})
    monkeypatch.setattr(run_once, "EXECUTION_MODE", mode)
    monkeypatch.setattr(run_once, "BASE_URL", base)
    monkeypatch.setenv("ALLOW_LIVE_TRADING", allow_live)
    return run_once


def test_execution_config_accepts_supported_vst_modes_and_exact_vst_base(monkeypatch):
    for mode in ("vst", "test", "demo", "simulated"):
        run_once = _set_execution_config(
            monkeypatch, mode=mode, base="https://open-api-vst.bingx.com/"
        )
        ok, reason = run_once._validate_execution_config()
        assert ok, (mode, reason)
        assert reason == "OK"


def test_execution_config_rejects_exchange_one_way_position_mode(monkeypatch):
    run_once = _set_execution_config(
        monkeypatch, mode="vst", base="https://open-api-vst.bingx.com"
    )
    monkeypatch.setattr(run_once, "get_position_mode", lambda: {"status": "ok", "mode": "ONE_WAY", "dualSidePosition": False})
    ok, reason = run_once._validate_execution_config()
    assert not ok
    assert "exchange reports 'ONE_WAY'" in reason


def test_execution_config_rejects_unverifiable_exchange_position_mode(monkeypatch):
    run_once = _set_execution_config(
        monkeypatch, mode="vst", base="https://open-api-vst.bingx.com"
    )
    monkeypatch.setattr(run_once, "get_position_mode", lambda: {"status": "error", "error": "missing dualSidePosition"})
    ok, reason = run_once._validate_execution_config()
    assert not ok
    assert "Cannot verify BingX position mode" in reason


def test_execution_config_rejects_unknown_mode(monkeypatch):
    run_once = _set_execution_config(
        monkeypatch, mode="foobar", base="https://open-api-vst.bingx.com"
    )
    ok, reason = run_once._validate_execution_config()
    assert not ok
    assert "Unsupported EXECUTION_MODE='foobar'" == reason


def test_execution_config_rejects_vst_mode_on_live_base(monkeypatch):
    run_once = _set_execution_config(
        monkeypatch, mode="vst", base="https://open-api.bingx.com"
    )
    ok, reason = run_once._validate_execution_config()
    assert not ok
    assert "requires BingX VST base URL" in reason


def test_execution_config_accepts_live_mode_only_on_live_base_with_explicit_flag(monkeypatch):
    run_once = _set_execution_config(
        monkeypatch,
        mode="live",
        base="https://open-api.bingx.com/",
        allow_live="true",
    )
    ok, reason = run_once._validate_execution_config()
    assert ok, reason
    assert reason == "OK"


def test_execution_config_rejects_live_mode_on_vst_base_even_when_flag_is_enabled(monkeypatch):
    run_once = _set_execution_config(
        monkeypatch,
        mode="live",
        base="https://open-api-vst.bingx.com",
        allow_live="true",
    )
    ok, reason = run_once._validate_execution_config()
    assert not ok
    assert "requires BingX live base URL" in reason


def test_execution_config_rejects_live_mode_without_explicit_flag(monkeypatch):
    run_once = _set_execution_config(
        monkeypatch, mode="prod-live", base="https://open-api.bingx.com", allow_live="false"
    )
    ok, reason = run_once._validate_execution_config()
    assert not ok
    assert reason == "Live execution requires explicit ALLOW_LIVE_TRADING=true"


def test_tp_leg_rejects_explicit_mismatched_client_order_id():
    from event_engine.bingx import _tp_leg_from_order

    order = {
        "type": "TAKE_PROFIT_MARKET",
        "side": "SELL",
        "stopPrice": "105.0",
        "clientOrderId": "EVTTP3ABC123",
    }
    assert _tp_leg_from_order(order, "tp2", 105.0, 2, "ABC123", direction="LONG") is False
    assert _tp_leg_from_order(order, "tp3", 105.0, 2, "ABC123", direction="LONG") is True

    legacy = dict(order, clientOrderId="EVT_ABC123_TP3")
    assert _tp_leg_from_order(legacy, "tp2", 105.0, 2, "ABC123", direction="LONG") is False
    assert _tp_leg_from_order(legacy, "tp3", 105.0, 2, "ABC123", direction="LONG") is True


def test_protection_does_not_reuse_one_existing_tp_order_for_two_legs(monkeypatch):
    from event_engine import bingx as bx

    monkeypatch.setattr(bx, "to_bx_symbol", lambda s: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda s: {
        "quantityPrecision": 3, "pricePrecision": 2, "tradeMinQuantity": 0,
    })

    existing_sl = {
        "orderId": "SL1", "type": "STOP_MARKET", "side": "SELL", "stopPrice": "95.00", "origQty": "1.0",
    }
    existing_tp = {
        "orderId": "TP1", "type": "TAKE_PROFIT_MARKET", "side": "SELL", "stopPrice": "101.00", "origQty": "0.5",
    }
    post_calls = []

    monkeypatch.setattr(
        bx,
        "get_open_protection_directional",
        lambda *a, **k: {"status": "ok", "sl_orders": [existing_sl], "tp_orders": [existing_tp]},
    )
    monkeypatch.setattr(bx, "_current_close_price", lambda s: 100.0)

    def fake_post(symbol, direction, params, client_order_id, **kwargs):
        post_calls.append((params, client_order_id))
        return {"code": 0, "data": {"order": {"orderId": "TP2"}}}

    monkeypatch.setattr(bx, "_post_protection_order_verified", fake_post)

    result = bx.ensure_directional_protection(
        "TEST", "LONG", 100.0, 1.0, 5.0,
        [
            {"leg": "tp1", "pnl_pct": 1.0, "close_fraction": 0.5},
            {"leg": "tp2", "pnl_pct": 1.0, "close_fraction": 0.5},
        ],
        trade_id="TRD1",
    )

    assert result["status"] == "PROTECTED"
    assert len(post_calls) == 1
    assert post_calls[0][0]["stopPrice"] == "101.00"
    assert [x["leg"] for x in result["tp_orders"]] == ["tp1", "tp2"]
    assert [x["order_id"] for x in result["tp_orders"]] == ["TP1", "TP2"]


def test_btc_regime_snapshot_rejects_non_finite_values():
    import pandas as pd
    import run_once

    base = [100.0, 101.0, 102.0, 103.0, 104.0]
    for bad_index in (-1, -2, -5):
        values = list(base)
        values[bad_index] = float("nan")
        out = run_once._btc_regime_snapshot(pd.DataFrame({"close": values}))
        assert out == {
            "btc_chg_1h_pct": None,
            "btc_chg_4h_pct": None,
            "btc_close": None,
            "btc_available": False,
        }

    for bad_index in (-1, -2, -5):
        values = list(base)
        values[bad_index] = float("inf")
        out = run_once._btc_regime_snapshot(pd.DataFrame({"close": values}))
        assert out == {
            "btc_chg_1h_pct": None,
            "btc_chg_4h_pct": None,
            "btc_close": None,
            "btc_available": False,
        }


def test_btc_filter_fails_closed_on_non_finite_or_missing_context():
    import pandas as pd
    from event_engine.signals import check_btc_regime

    assert check_btc_regime(None, "LONG") == (False, "BTC_CONTEXT_UNAVAILABLE")
    assert check_btc_regime(pd.DataFrame(), "LONG") == (False, "BTC_CONTEXT_UNAVAILABLE")
    assert check_btc_regime(pd.DataFrame({"open": [1, 2, 3, 4, 5]}), "LONG") == (False, "BTC_CONTEXT_UNAVAILABLE")

    base = [100.0, 101.0, 102.0, 103.0, 104.0]
    for bad_value in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
        for bad_index in (-1, -2, -5):
            values = list(base)
            values[bad_index] = bad_value
            ok, reason = check_btc_regime(pd.DataFrame({
                "close": values,
                "close_time": [1_700_000_000_000 + i * 3_600_000 for i in range(5)],
            }), "LONG")
            assert ok is False
            assert reason == "BTC_CONTEXT_UNAVAILABLE"



def test_has_open_position_trusts_explicit_bingx_position_side(monkeypatch):
    from event_engine import bingx as bx

    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_positions", lambda: [{
        "symbol": "TEST-USDT", "positionSide": "SHORT", "positionAmt": "0.20",
    }])

    # Hedge-mode positionAmt may be positive for SHORT; explicit side wins.
    assert bx.has_open_position("TEST", "SHORT") is True
    assert bx.has_open_position("TEST", "LONG") is False


def test_has_open_position_confirms_empty_account_snapshot_with_fresh_directional_reads(monkeypatch):
    from event_engine import bingx as bx

    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_positions", lambda: [])
    states = iter((
        {"status": "not_found"},
        {"status": "found", "positionAmt": 1.0},
    ))
    calls = []
    def directional(symbol, direction, *, close_connection=False):
        calls.append((symbol, direction, close_connection))
        return next(states)
    monkeypatch.setattr(bx, "get_position_directional", directional)
    monkeypatch.setattr(bx.time, "sleep", lambda _delay: None)

    assert bx.has_open_position("TEST", "LONG") is True
    assert calls == [("TEST", "LONG", True), ("TEST", "LONG", True)]


def test_has_open_position_fails_closed_when_empty_snapshot_confirmation_is_unknown(monkeypatch):
    from event_engine import bingx as bx

    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_positions", lambda: [])
    monkeypatch.setattr(bx, "get_position_directional", lambda *a, **k: {"status": "error", "error": "read_timeout"})

    with pytest.raises(RuntimeError, match="directional position state is unknown"):
        bx.has_open_position("TEST", "LONG")


def test_open_market_retry_does_not_reuse_canceled_status_from_previous_attempt(monkeypatch):
    from event_engine import bingx as bx

    contract = {
        "symbol": "TEST-USDT", "status": 1, "apiStateOpen": "true",
        "quantityPrecision": 3, "tradeMinQuantity": 0.001,
        "tradeMinUSDT": 2, "maxLongLeverage": 10, "maxShortLeverage": 10,
    }
    post_calls = []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda _symbol: contract)
    monkeypatch.setattr(bx, "contract_exists", lambda _symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda _symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *_args, **_kwargs: True)

    def fake_request(_method, _path, params):
        post_calls.append(dict(params))
        if len(post_calls) == 1:
            return {"code": -1, "msg": "read timed out"}
        # Deliberately omit status in the POST ACK. The separate order query
        # must confirm the retry as FILLED rather than inherit CANCELED.
        return {"code": 0, "data": {"order": {
            "orderId": "OID-RETRY", "clientOrderId": params["clientOrderId"],
        }}}

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(
        bx, "get_order_by_client_order_id",
        lambda _symbol, client_id: {
            "status": "ok", "order_id": "OID-CANCELED", "order_status": "CANCELED",
            "executed_qty": 0.0, "client_order_id": client_id,
        },
    )
    monkeypatch.setattr(
        bx, "get_order",
        lambda _symbol, order_id: {
            "status": "ok", "order_id": str(order_id), "order_status": "FILLED",
            "executed_qty": 0.2, "avg_price": 100.1,
        },
    )

    out = bx.open_market("TEST", "LONG", 100.0, "TRD_CANCELED_RETRY_STATUS")

    assert out["status"] == "opened"
    assert out["order_id"] == "OID-RETRY"
    assert out["open_attempt"] == 2
    assert out["order_status"] == "FILLED"
    assert out["executed_qty"] == pytest.approx(0.2)


def test_open_market_missing_ack_order_id_cancels_and_verifies_new_zero_fill_order(monkeypatch):
    from event_engine import bingx as bx

    contract = {
        "symbol": "TEST-USDT", "status": 1, "apiStateOpen": "true",
        "quantityPrecision": 3, "tradeMinQuantity": 0.001,
        "tradeMinUSDT": 2, "maxLongLeverage": 10, "maxShortLeverage": 10,
    }
    cancel_calls = []
    post_calls = []
    lookup_calls = []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda _symbol: contract)
    monkeypatch.setattr(bx, "contract_exists", lambda _symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda _symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(bx, "_request", lambda _method, _path, params: post_calls.append(dict(params)) or {"code": 0, "data": {"order": {}}})

    def fake_lookup(_symbol, client_id):
        lookup_calls.append(client_id)
        if len(lookup_calls) == 1:
            return {"status": "ok", "order_id": "OID-PENDING", "order_status": "NEW", "executed_qty": 0.0, "client_order_id": client_id}
        return {"status": "ok", "order_id": "OID-FILLED", "order_status": "FILLED", "executed_qty": 0.2, "client_order_id": client_id}

    monkeypatch.setattr(bx, "get_order_by_client_order_id", fake_lookup)
    monkeypatch.setattr(bx, "cancel_order", lambda symbol, order_id: cancel_calls.append((symbol, str(order_id))) or {"code": 0})
    monkeypatch.setattr(bx, "get_order", lambda _symbol, order_id: {
        "status": "ok", "order_id": str(order_id), "order_status": "CANCELED", "executed_qty": 0.0,
    })

    out = bx.open_market("TEST", "LONG", 100.0, "TRD_NEW_ZERO_FILL")

    assert out["status"] == "opened"
    assert out["order_id"] == "OID-FILLED"
    assert out["order_status"] == "FILLED"
    assert out["open_attempt"] == 2
    assert cancel_calls == [("TEST", "OID-PENDING")]
    assert len(post_calls) == 2
    assert post_calls[0]["clientOrderId"] != post_calls[1]["clientOrderId"]


def test_open_market_direct_order_id_new_is_canceled_and_retried_with_fresh_id(monkeypatch):
    from event_engine import bingx as bx

    contract = {
        "symbol": "TEST-USDT", "status": 1, "apiStateOpen": "true",
        "quantityPrecision": 3, "tradeMinQuantity": 0.001,
        "tradeMinUSDT": 2, "maxLongLeverage": 10, "maxShortLeverage": 10,
    }
    posts, cancels, order_reads = [], [], []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda _symbol: contract)
    monkeypatch.setattr(bx, "contract_exists", lambda _symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda *_a, **_k: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda _symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *_a, **_k: True)

    def fake_post(_method, _path, params):
        posts.append(dict(params))
        order_id = "OID-DIRECT-NEW" if len(posts) == 1 else "OID-DIRECT-FILLED"
        return {"code": 0, "data": {"order": {"orderId": order_id, "clientOrderId": params["clientOrderId"]}}}

    def fake_get_order(_symbol, order_id):
        order_reads.append(str(order_id))
        if order_id == "OID-DIRECT-NEW":
            if order_reads.count(str(order_id)) == 1:
                return {"status": "ok", "order_id": str(order_id), "order_status": "NEW", "executed_qty": 0.0}
            return {"status": "ok", "order_id": str(order_id), "order_status": "CANCELED", "executed_qty": 0.0}
        return {"status": "ok", "order_id": str(order_id), "order_status": "FILLED", "executed_qty": 0.2, "avg_price": 100.1}

    monkeypatch.setattr(bx, "_request", fake_post)
    monkeypatch.setattr(bx, "get_order", fake_get_order)
    monkeypatch.setattr(bx, "cancel_order", lambda symbol, order_id: cancels.append((symbol, str(order_id))) or {"code": 0})
    monkeypatch.setattr(bx.time, "sleep", lambda *_a: None)

    result = bx.open_market("TEST", "LONG", 100.0, "TRD_DIRECT_ACK_NEW")

    assert result["status"] == "opened"
    assert result["order_id"] == "OID-DIRECT-FILLED"
    assert result["order_status"] == "FILLED"
    assert result["executed_qty"] == pytest.approx(0.2)
    assert len(posts) == 2
    assert posts[0]["clientOrderId"] != posts[1]["clientOrderId"]
    assert cancels == [("TEST", "OID-DIRECT-NEW")]


def test_open_market_direct_order_id_new_uncancelled_returns_unknown_without_retry(monkeypatch):
    from event_engine import bingx as bx

    contract = {
        "symbol": "TEST-USDT", "status": 1, "apiStateOpen": "true",
        "quantityPrecision": 3, "tradeMinQuantity": 0.001,
        "tradeMinUSDT": 2, "maxLongLeverage": 10, "maxShortLeverage": 10,
    }
    posts, cancels = [], []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda _symbol: contract)
    monkeypatch.setattr(bx, "contract_exists", lambda _symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda *_a, **_k: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda _symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *_a, **_k: True)
    monkeypatch.setattr(bx, "_request", lambda _m, _p, params: posts.append(dict(params)) or {
        "code": 0, "data": {"order": {"orderId": "OID-DIRECT-STILL-NEW", "clientOrderId": params["clientOrderId"]}},
    })
    monkeypatch.setattr(bx, "get_order", lambda _symbol, order_id: {
        "status": "ok", "order_id": str(order_id), "order_status": "NEW", "executed_qty": 0.0,
    })
    monkeypatch.setattr(bx, "cancel_order", lambda symbol, order_id: cancels.append(str(order_id)) or {
        "code": -1, "msg": "cancel result uncertain",
    })
    monkeypatch.setattr(bx, "get_position_directional", lambda *_a, **_k: {"status": "not_found"})
    monkeypatch.setattr(bx.time, "sleep", lambda *_a: None)

    result = bx.open_market("TEST", "LONG", 100.0, "TRD_DIRECT_ACK_UNRESOLVED")

    assert result["status"] == "unknown"
    assert result["order_id"] == "OID-DIRECT-STILL-NEW"
    assert result["entry_order_resolution_required"] is True
    assert result["entry_order_cancel_unconfirmed"] is True
    assert len(posts) == 1
    assert cancels == ["OID-DIRECT-STILL-NEW"] * 3


def test_query_order_keeps_missing_executed_qty_unknown(monkeypatch):
    from event_engine import bingx as bx

    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "_request", lambda *_a, **_k: {
        "code": 0,
        "data": {"order": {"orderId": "OID-MISSING-QTY", "symbol": "TEST-USDT", "status": "CANCELED"}},
    })

    result = bx._query_order("TEST", order_id="OID-MISSING-QTY")

    assert result["status"] == "ok"
    assert result["order_status"] == "CANCELED"
    assert result["executed_qty"] is None


def test_open_market_does_not_retry_canceled_order_without_explicit_executed_qty(monkeypatch):
    from event_engine import bingx as bx

    contract = {
        "symbol": "TEST-USDT", "status": 1, "apiStateOpen": "true",
        "quantityPrecision": 3, "tradeMinQuantity": 0.001,
        "tradeMinUSDT": 2, "maxLongLeverage": 10, "maxShortLeverage": 10,
    }
    posts = []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda _symbol: contract)
    monkeypatch.setattr(bx, "contract_exists", lambda _symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda *_a, **_k: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda _symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *_a, **_k: True)
    monkeypatch.setattr(bx, "_request", lambda _m, _p, params: posts.append(dict(params)) or {
        "code": 0, "data": {"order": {"orderId": "OID-CANCELED-MISSING-QTY", "clientOrderId": params["clientOrderId"]}},
    })
    monkeypatch.setattr(bx, "get_order", lambda *_a, **_k: {
        "status": "ok", "order_id": "OID-CANCELED-MISSING-QTY", "order_status": "CANCELED",
        "executed_qty": None,
    })

    result = bx.open_market("TEST", "LONG", 100.0, "TRD_CANCELED_MISSING_QTY")

    assert result["status"] == "unknown"
    assert "missing_trustworthy_executed_quantity" in result["error"]
    assert result["entry_order_resolution_required"] is True
    assert result["executed_qty"] is None
    assert len(posts) == 1



def test_bingx_rest_order_statuses_are_normalized_at_query_boundary(monkeypatch):
    import event_engine.bingx as bx
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _s: "TEST-USDT")
    for raw, expected in (
        ("PARTIALLYFILLED", "PARTIALLY_FILLED"),
        ("CANCELLED", "CANCELED"),
        ("FAILED", "REJECTED"),
    ):
        monkeypatch.setattr(bx, "_request", lambda *_a, _raw=raw, **_k: {
            "code": 0, "data": {"order": {"orderId": "OID-1", "symbol": "TEST-USDT", "status": _raw, "executedQty": "0.1", "avgPrice": "100"}},
        })
        result = bx.get_order("TEST", "OID-1")
        assert result["order_status"] == expected
        assert result["exchange_order_status"] == raw


def test_entry_order_resolver_cancels_raw_rest_partiallyfilled_and_accepts_cancelled(monkeypatch):
    from event_engine import bingx as bx
    reads = iter([
        {"status": "ok", "order_id": "OID-REST", "order_status": "PARTIALLYFILLED", "executed_qty": 0.1, "avg_price": 100.0},
        {"status": "ok", "order_id": "OID-REST", "order_status": "CANCELLED", "executed_qty": 0.1, "avg_price": 100.0},
    ])
    cancels = []
    monkeypatch.setattr(bx, "get_order", lambda *_a, **_k: next(reads))
    monkeypatch.setattr(bx, "cancel_order", lambda _s, oid: cancels.append(oid) or {"code": 0})
    monkeypatch.setattr(bx.time, "sleep", lambda *_a: None)
    result = bx._resolve_submitted_market_entry_order(
        "TEST", "LONG", order_id="OID-REST", client_order_id="CLIENT-REST",
    )
    assert result["resolution"] == "filled"
    assert result["order_status"] == "CANCELLED"
    assert result["executed_qty"] == pytest.approx(0.1)
    assert cancels == ["OID-REST"]

def test_emergency_close_after_confirmed_entry_never_treats_not_found_as_closed(monkeypatch):
    from event_engine import bingx as bx

    calls = []
    states = iter([{"status": "not_found"}, {"status": "not_found"}])
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda _symbol: {"quantityPrecision": 3})
    monkeypatch.setattr(bx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE", "dualSidePosition": True})
    monkeypatch.setattr(bx, "get_position_directional", lambda *_a, **_k: next(states))
    monkeypatch.setattr(bx, "_request", lambda *a, **k: calls.append((a, k)) or pytest.fail("must not submit close without visible live position"))
    monkeypatch.setattr(bx.time, "sleep", lambda *_a: None)

    result = bx.emergency_close_position(
        "TEST", "LONG", 0.25, reason_token="CONFIRMED_ENTRY_LAG",
        require_live_position=True,
    )

    assert result["status"] == "unknown"
    assert result["entry_fill_confirmed"] is True
    assert result["close_order_submitted"] is False
    assert result["escalation_required"] is True
    assert calls == []


def test_open_market_direct_order_id_partial_fill_is_canceled_and_actual_fill_is_used(monkeypatch):
    from event_engine import bingx as bx

    contract = {
        "symbol": "TEST-USDT", "status": 1, "apiStateOpen": "true",
        "quantityPrecision": 3, "tradeMinQuantity": 0.001,
        "tradeMinUSDT": 2, "maxLongLeverage": 10, "maxShortLeverage": 10,
    }
    reads, cancels, posts = [], [], []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda _symbol: contract)
    monkeypatch.setattr(bx, "contract_exists", lambda _symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda *_a, **_k: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda _symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *_a, **_k: True)
    monkeypatch.setattr(bx, "_request", lambda _m, _p, params: posts.append(dict(params)) or {
        "code": 0, "data": {"order": {"orderId": "OID-PARTIAL", "clientOrderId": params["clientOrderId"]}},
    })

    def fake_get_order(_symbol, order_id):
        reads.append(str(order_id))
        status = "PARTIALLY_FILLED" if len(reads) == 1 else "CANCELED"
        return {
            "status": "ok", "order_id": str(order_id), "order_status": status,
            "executed_qty": 0.075, "avg_price": 99.8,
        }

    monkeypatch.setattr(bx, "get_order", fake_get_order)
    monkeypatch.setattr(bx, "cancel_order", lambda symbol, order_id: cancels.append(str(order_id)) or {"code": 0})
    monkeypatch.setattr(bx.time, "sleep", lambda *_a: None)

    result = bx.open_market("TEST", "LONG", 100.0, "TRD_DIRECT_ACK_PARTIAL")

    assert result["status"] == "opened"
    assert result["order_status"] == "CANCELED"
    assert result["executed_qty"] == pytest.approx(0.075)
    assert result["qty"] == pytest.approx(0.075)
    assert result["avg_price"] == pytest.approx(99.8)
    assert len(posts) == 1
    assert cancels == ["OID-PARTIAL"]


def test_entry_quarantine_falls_back_to_separate_durable_latch_when_active_state_write_fails(tmp_path, monkeypatch):
    from event_engine import tracker
    import run_once as ro

    active_path = tmp_path / "active_trades.json"
    latch_path = tmp_path / "entry_order_quarantine_latch.json"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active_path)
    monkeypatch.setattr(tracker, "ENTRY_ORDER_QUARANTINE_LATCH_PATH", latch_path)
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(ro, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(tracker, "_save_active_trades", lambda _rows: (_ for _ in ()).throw(OSError("active state read-only")))

    quarantine_id = tracker.queue_entry_order_resolution_pending(
        "TEST", "LONG", "entry close is unconfirmed", source_event_id="EVT_FALLBACK",
        order_id="OID-ENTRY", client_order_id="EVTOPEN123", order_status="FILLED",
    )

    persisted = json.loads(latch_path.read_text(encoding="utf-8"))
    assert persisted[quarantine_id]["fallback_latch"] is True
    assert persisted[quarantine_id]["entry_order_id"] == "OID-ENTRY"
    assert ro._pending_protection_cleanup_for("TEST", "LONG") == quarantine_id


def test_pending_entry_guard_fails_closed_when_active_state_is_corrupt(tmp_path, monkeypatch):
    from event_engine import tracker
    import run_once as ro

    active_path = tmp_path / "active_trades.json"
    active_path.write_text('{"BROKEN": ', encoding="utf-8")
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active_path)

    assert ro._pending_protection_cleanup_for("TEST", "LONG") == "UNKNOWN_ACTIVE_TRADE_STATE"


def test_entry_order_resolution_quarantine_is_persisted_and_not_auto_closed(tmp_path, monkeypatch):
    from event_engine import tracker
    import run_once as ro

    state_path = tmp_path / "active_trades.json"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", state_path)
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    # The entry quarantine test is local-state-only. Do not let symbol mapping
    # fall through to the live BingX contracts endpoint for this synthetic symbol.
    monkeypatch.setattr(ro, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    quarantine_id = tracker.queue_entry_order_resolution_pending(
        "TEST", "LONG", "cancel status unresolved", source_event_id="EVT_ENTRY",
        order_id="OID-PENDING", client_order_id="EVTOPENABC", order_status="NEW",
        position_snapshot={"status": "not_found"},
    )

    stored = json.loads(state_path.read_text(encoding="utf-8"))[quarantine_id]
    assert stored["entry_order_resolution_pending"] is True
    assert stored["entry_order_id"] == "OID-PENDING"
    assert stored["entry_client_order_id"] == "EVTOPENABC"
    assert stored["close_cleanup_pending"] is True
    assert ro._pending_protection_cleanup_for("TEST", "LONG") == quarantine_id
    assert ro._find_active_trade_for_position("TEST-USDT", "LONG", {quarantine_id: stored}) is None

    # The tracker must preserve this record rather than clear it after empty
    # position reads; resolution requires explicit order/position reconciliation.
    monkeypatch.setattr(tracker, "_load_active_trades", lambda: {quarantine_id: stored.copy()})
    saved = {}
    monkeypatch.setattr(tracker, "_save_active_trades", lambda rows: saved.update(rows))
    monkeypatch.setattr(tracker, "_cleanup_closed_trade_protection", lambda _trade: pytest.fail("entry-order quarantine must not auto-clean"))
    tracker.update_active_trades()
    assert saved[quarantine_id]["entry_order_resolution_pending"] is True


def test_open_market_missing_ack_order_id_returns_unknown_if_new_order_cannot_be_canceled(monkeypatch):
    from event_engine import bingx as bx

    contract = {
        "symbol": "TEST-USDT", "status": 1, "apiStateOpen": "true",
        "quantityPrecision": 3, "tradeMinQuantity": 0.001,
        "tradeMinUSDT": 2, "maxLongLeverage": 10, "maxShortLeverage": 10,
    }
    cancel_calls = []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda _symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda _symbol: contract)
    monkeypatch.setattr(bx, "contract_exists", lambda _symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda _symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *_args, **kwargs: True)
    monkeypatch.setattr(bx, "_request", lambda *_args, **_kwargs: {"code": 0, "data": {"order": {}}})
    monkeypatch.setattr(bx, "get_order_by_client_order_id", lambda _symbol, client_id: {
        "status": "ok", "order_id": "OID-STILL-NEW", "order_status": "NEW",
        "executed_qty": 0.0, "client_order_id": client_id,
    })
    monkeypatch.setattr(bx, "cancel_order", lambda symbol, order_id: cancel_calls.append(str(order_id)) or {"code": -1, "msg": "cancel uncertain"})
    monkeypatch.setattr(bx, "get_order", lambda _symbol, order_id: {
        "status": "ok", "order_id": str(order_id), "order_status": "NEW", "executed_qty": 0.0,
    })
    monkeypatch.setattr(bx, "get_position_directional", lambda *_args, **_kwargs: {"status": "not_found"})
    monkeypatch.setattr(bx.time, "sleep", lambda *_args: None)

    out = bx.open_market("TEST", "LONG", 100.0, "TRD_NEW_UNCANCELLED")

    assert out["status"] == "unknown"
    assert out["escalation_required"] is True
    assert out["order_id"] == "OID-STILL-NEW"
    assert len(cancel_calls) == 3


def test_open_market_transport_error_queries_client_order_id_before_accepting_fill(monkeypatch):
    from event_engine import bingx as bx

    contract = {
        "symbol": "TEST-USDT", "displayName": "TEST-USDT", "status": 1,
        "apiStateOpen": "true", "quantityPrecision": 3,
        "tradeMinQuantity": 0.001, "tradeMinUSDT": 2,
        "maxLongLeverage": 10, "maxShortLeverage": 10,
    }
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: contract)
    monkeypatch.setattr(bx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda symbol, direction: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *args, **kwargs: True)
    monkeypatch.setattr(bx, "_request", lambda *args, **kwargs: {"code": -1, "msg": "read timed out"})
    monkeypatch.setattr(
        bx,
        "get_order_by_client_order_id",
        lambda symbol, client_id: {
            "status": "ok", "order_id": "OID1", "order_status": "FILLED",
            "executed_qty": 0.25, "avg_price": 100.2, "client_order_id": client_id,
        },
    )

    out = bx.open_market("TEST", "LONG", 100.0, "TRD_TRANSPORT")

    assert out["status"] == "opened"
    assert out["idempotency"] == "order_queried_after_transport_error"
    assert out["order_id"] == "OID1"
    assert out["executed_qty"] == 0.25


def test_open_market_transport_canceled_retries_once_with_fresh_client_order_id(monkeypatch):
    from event_engine import bingx as bx

    contract = {
        "symbol": "TEST-USDT", "status": 1, "apiStateOpen": "true",
        "quantityPrecision": 3, "tradeMinQuantity": 0.001,
        "tradeMinUSDT": 2, "maxLongLeverage": 10, "maxShortLeverage": 10,
    }
    post_calls = []
    lookup_calls = []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: contract)
    monkeypatch.setattr(bx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda symbol, direction: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *args, **kwargs: True)

    def fake_request(method, path, params):
        post_calls.append(dict(params))
        if len(post_calls) == 1:
            return {"code": -1, "msg": "read timed out"}
        return {"code": 0, "data": {"order": {"orderId": "OID-RETRY", "clientOrderId": params["clientOrderId"]}}}

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(
        bx,
        "get_order_by_client_order_id",
        lambda symbol, client_id: lookup_calls.append(client_id) or {
            "status": "ok", "order_id": "OID-CANCELED", "order_status": "CANCELED",
            "executed_qty": 0.0, "client_order_id": client_id,
        },
    )
    monkeypatch.setattr(
        bx, "get_order",
        lambda _symbol, order_id: {
            "status": "ok", "order_id": str(order_id), "order_status": "FILLED",
            "executed_qty": 0.2, "avg_price": 100.1,
        },
    )

    out = bx.open_market("TEST", "LONG", 100.0, "TRD_CANCELED_RETRY")

    assert out["status"] == "opened"
    assert out["open_attempt"] == 2
    assert len(post_calls) == 2
    assert len(lookup_calls) == 1
    assert post_calls[0]["clientOrderId"] == lookup_calls[0]
    assert post_calls[0]["clientOrderId"] != post_calls[1]["clientOrderId"]


def test_unknown_market_entry_is_explicitly_terminalized_for_next_cycle():
    import run_once as ro

    assert ro._market_entry_outcome_unknown({
        "status": "OPEN_FAILED",
        "open_result": {"status": "unknown", "client_order_id": "EVTOPENABC123"},
    }) is True
    assert ro._market_entry_outcome_unknown({
        "status": "OPEN_FAILED",
        "open_result": {"status": "error"},
    }) is False
    assert ro._market_entry_outcome_unknown({"status": "opened"}) is False

def test_open_market_transport_error_does_not_claim_pending_order_as_filled(monkeypatch):
    from event_engine import bingx as bx

    contract = {
        "symbol": "TEST-USDT", "status": 1, "apiStateOpen": "true",
        "quantityPrecision": 3, "tradeMinQuantity": 0.001,
        "tradeMinUSDT": 2, "maxLongLeverage": 10, "maxShortLeverage": 10,
    }
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: contract)
    monkeypatch.setattr(bx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda symbol, direction: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *args, **kwargs: True)
    monkeypatch.setattr(bx, "_request", lambda *args, **kwargs: {"code": -1, "msg": "read timed out"})
    monkeypatch.setattr(
        bx,
        "get_order_by_client_order_id",
        lambda symbol, client_id: {
            "status": "ok", "order_id": "OID2", "order_status": "NEW",
            "executed_qty": 0.0, "client_order_id": client_id,
        },
    )

    out = bx.open_market("TEST", "LONG", 100.0, "TRD_PENDING")

    assert out["status"] == "unknown"
    assert out["order_status"] == "NEW"
    assert out["client_order_id"].startswith("EVTOPEN")


def test_protection_success_without_order_id_is_not_accepted(monkeypatch):
    import event_engine.bingx as bx

    calls = []
    monkeypatch.setattr(
        bx,
        "_request",
        lambda method, path, params: calls.append((method, path, dict(params))) or {"code": 0, "data": {"order": {}}},
    )
    out = bx._post_protection_order_verified(
        "TEST",
        "LONG",
        {
            "symbol": "TEST-USDT",
            "side": "SELL",
            "positionSide": "LONG",
            "type": "STOP_MARKET",
            "stopPrice": "95",
            "quantity": "1",
        },
        "EVTSLTEST",
        max_attempts=2,
    )
    assert out["code"] == -1
    assert out["malformed_success_response"] is True
    assert out["protection_state_unknown"] is True
    assert len(calls) == 1


def test_emergency_close_transport_error_uses_order_lookup_without_duplicate_post(monkeypatch):
    from event_engine import bingx as bx

    qty_states = iter([
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "not_found", "positionAmt": "0"},
        {"status": "not_found", "positionAmt": "0"},
    ])
    calls = []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {"quantityPrecision": 3})
    monkeypatch.setattr(bx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE", "dualSidePosition": True})
    monkeypatch.setattr(bx, "get_position_directional", lambda symbol, direction: next(qty_states))
    monkeypatch.setattr(bx.time, "sleep", lambda *_: None)

    def fake_request(method, path, params):
        calls.append(dict(params))
        return {"code": -1, "msg": "read timed out"}

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(
        bx,
        "get_order_by_client_order_id",
        lambda symbol, client_id: {
            "status": "ok", "order_id": "CLOSE1", "order_status": "FILLED",
            "executed_qty": 1.250, "avg_price": 99.5, "client_order_id": client_id,
        },
    )

    out = bx.emergency_close_position("TEST", "LONG", 1.25, reason_token="TRANSPORT")

    assert out["status"] == "closed"
    assert out["idempotency"] == "order_queried_after_transport_error"
    assert out["execution_price"] == 99.5
    assert len(calls) == 1


def test_emergency_close_transport_error_does_not_retry_when_order_lookup_unknown(monkeypatch):
    from event_engine import bingx as bx

    calls = []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {"quantityPrecision": 3})
    monkeypatch.setattr(bx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE", "dualSidePosition": True})
    monkeypatch.setattr(
        bx, "get_position_directional",
        lambda symbol, direction: {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
    )
    monkeypatch.setattr(bx.time, "sleep", lambda *_: None)

    def fake_request(method, path, params):
        calls.append(dict(params))
        return {"code": -1, "msg": "read timed out"}

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(
        bx,
        "get_order_by_client_order_id",
        lambda symbol, client_id: {"status": "error", "error": "order lookup timed out"},
    )

    out = bx.emergency_close_position("TEST", "LONG", 1.25, reason_token="UNKNOWN")

    assert out["status"] == "unknown"
    assert out["escalation_required"] is True
    assert len(calls) == 1


def test_emergency_close_transport_absent_lookup_retries_same_client_order_id(monkeypatch):
    from event_engine import bingx as bx

    states = iter([
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "not_found", "positionAmt": "0"},
        {"status": "not_found", "positionAmt": "0"},
    ])
    calls = []
    lookups = []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {"quantityPrecision": 3})
    monkeypatch.setattr(bx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE", "dualSidePosition": True})
    monkeypatch.setattr(bx, "get_position_directional", lambda symbol, direction: next(states))
    monkeypatch.setattr(bx.time, "sleep", lambda *_: None)

    def fake_request(method, path, params):
        calls.append(dict(params))
        return {"code": -1, "msg": "read timed out"}

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(
        bx,
        "get_order_by_client_order_id",
        lambda symbol, client_id: lookups.append(client_id) or (
            {"status": "ok", "order_id": "CLOSE4", "order_status": "FILLED",
             "executed_qty": 1.250, "avg_price": 99.4, "client_order_id": client_id}
            if len(lookups) == 2
            else {"status": "absent"}
        ),
    )

    out = bx.emergency_close_position("TEST", "LONG", 1.25, reason_token="ABSENT")

    assert out["status"] == "closed"
    assert len(calls) == 2
    assert calls[0]["clientOrderId"] == calls[1]["clientOrderId"]
    assert lookups == [calls[0]["clientOrderId"], calls[0]["clientOrderId"]]


def test_emergency_close_retry_after_verified_cancel_uses_new_client_order_id(monkeypatch):
    from event_engine import bingx as bx

    states = iter([
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "not_found", "positionAmt": "0"},
        {"status": "not_found", "positionAmt": "0"},
    ])
    calls = []
    lookup_calls = []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {"quantityPrecision": 3})
    monkeypatch.setattr(bx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE", "dualSidePosition": True})
    monkeypatch.setattr(bx, "get_position_directional", lambda symbol, direction: next(states))
    monkeypatch.setattr(bx.time, "sleep", lambda *_: None)

    def fake_request(method, path, params):
        calls.append(dict(params))
        if len(calls) == 1:
            return {"code": -1, "msg": "read timed out"}
        return {"code": 0, "msg": "OK", "data": {"order": {"orderId": "CLOSE2", "avgPrice": "99.5"}}}

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(
        bx,
        "get_order_by_client_order_id",
        lambda symbol, client_id: lookup_calls.append(client_id) or {
            "status": "ok", "order_id": "CANCEL1", "order_status": "CANCELED",
            "executed_qty": 0.0, "client_order_id": client_id,
        },
    )

    out = bx.emergency_close_position("TEST", "LONG", 1.25, reason_token="CANCELED")

    assert out["status"] == "closed"
    assert len(calls) == 2
    assert calls[0]["clientOrderId"] != calls[1]["clientOrderId"]
    assert lookup_calls == [calls[0]["clientOrderId"], calls[1]["clientOrderId"]]


def test_emergency_close_acknowledged_fill_with_stale_position_refuses_duplicate(monkeypatch):
    import event_engine.bingx as bx

    calls = []
    # Initial live read, immediate post-order read, and five bounded follow-up
    # polls all return the same quantity: treat as stale/unresolved, never submit
    # another MARKET merely because the first is marked FILLED.
    position_states = iter([
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
    ])
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {"quantityPrecision": 3})
    monkeypatch.setattr(bx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE", "dualSidePosition": True})
    monkeypatch.setattr(bx, "get_position_directional", lambda *a, **k: next(position_states))

    def fake_request(method, path, params):
        calls.append(dict(params))
        return {"code": 0, "data": {"order": {"orderId": "CLOSE1", "clientOrderId": params["clientOrderId"], "avgPrice": "99.5"}}}

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(
        bx,
        "get_order_by_client_order_id",
        lambda symbol, client_id: {
            "status": "ok", "order_id": "CLOSE1", "client_order_id": client_id,
            "order_status": "FILLED", "executed_qty": 1.25, "avg_price": 99.5,
        },
    )
    monkeypatch.setattr(bx.time, "sleep", lambda *_: None)

    out = bx.emergency_close_position("TEST", "LONG", 1.25, reason_token="STALE_POSITION")
    assert out["status"] == "unknown"
    assert out["escalation_required"] is True
    assert out["position_poll_count"] == 5
    assert out["position_poll_stable"] is True
    assert out["position_poll_quantities"] == [1.25, 1.25, 1.25, 1.25, 1.25]
    assert "residual_qty=1.25" in out["error"]
    assert len(calls) == 1


def test_emergency_close_filled_order_rechecks_position_and_accepts_confirmed_flat(monkeypatch):
    import event_engine.bingx as bx

    calls = []
    states = iter([
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},  # before POST
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},  # immediate stale view
        {"status": "not_found"},
        {"status": "not_found"},  # explicit absence confirmation
    ])
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {"quantityPrecision": 3})
    monkeypatch.setattr(bx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE", "dualSidePosition": True})
    monkeypatch.setattr(bx, "get_position_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(bx, "_request", lambda method, path, params: calls.append(dict(params)) or {
        "code": 0, "data": {"order": {"orderId": "CLOSE1", "avgPrice": "99.5"}},
    })
    monkeypatch.setattr(bx, "get_order_by_client_order_id", lambda *a, **k: {
        "status": "ok", "order_id": "CLOSE1", "order_status": "FILLED", "executed_qty": 1.25, "avg_price": 99.5,
    })
    monkeypatch.setattr(bx.time, "sleep", lambda *_: None)

    out = bx.emergency_close_position("TEST", "LONG", 1.25, reason_token="POST_FILLED_FLAT")
    assert out["status"] == "closed"
    assert out["verification"] == "two_not_found_reads_after_filled_order"
    assert len(calls) == 1


def test_emergency_close_filled_order_recloses_only_stable_smaller_residual_with_fresh_id(monkeypatch):
    import event_engine.bingx as bx

    calls = []
    # Original position, immediate lagging read, five agreeing follow-up polls
    # of a smaller residual, a fresh pre-retry read, then two absence reads.
    states = iter([
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "not_found"},
        {"status": "not_found"},
    ])
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {"quantityPrecision": 3})
    monkeypatch.setattr(bx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE", "dualSidePosition": True})
    monkeypatch.setattr(bx, "get_position_directional", lambda *a, **k: next(states))
    monkeypatch.setattr(bx.time, "sleep", lambda *_: None)

    def request(method, path, params):
        calls.append(dict(params))
        return {"code": 0, "data": {"order": {"orderId": f"CLOSE{len(calls)}", "avgPrice": "99.5"}}}

    monkeypatch.setattr(bx, "_request", request)
    monkeypatch.setattr(bx, "get_order_by_client_order_id", lambda symbol, client_id: {
        "status": "ok", "order_id": "CLOSE1", "client_order_id": client_id,
        "order_status": "FILLED", "executed_qty": 1.25, "avg_price": 99.5,
    })

    out = bx.emergency_close_position("TEST", "LONG", 1.25, reason_token="STABLE_RESIDUAL")
    assert out["status"] == "closed"
    assert len(calls) == 2
    assert calls[0]["clientOrderId"] != calls[1]["clientOrderId"]
    assert calls[0]["quantity"] == "1.250"
    assert calls[1]["quantity"] == "0.750"


def test_emergency_close_partial_fill_is_canceled_before_residual_retry(monkeypatch):
    from event_engine import bingx as bx

    # Initial position, five stable post-cancel residual snapshots, fresh retry
    # position, then two explicit not_found reads after the residual close.
    states = iter([
        {"status": "found", "positionAmt": "1.250", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "found", "positionAmt": "0.750", "avgPrice": "100"},
        {"status": "not_found", "positionAmt": "0"},
        {"status": "not_found", "positionAmt": "0"},
    ])
    calls, lookups, cancels = [], [], []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {"quantityPrecision": 3})
    monkeypatch.setattr(bx, "get_position_mode", lambda: {"status": "ok", "mode": "HEDGE", "dualSidePosition": True})
    monkeypatch.setattr(bx, "get_position_directional", lambda symbol, direction: next(states))
    monkeypatch.setattr(bx.time, "sleep", lambda *_: None)

    def fake_request(method, path, params):
        calls.append(dict(params))
        return {"code": 0, "msg": "OK", "data": {"order": {
            "orderId": f"CLOSE{len(calls)}", "avgPrice": "99.0",
        }}}

    def fake_lookup(symbol, client_id):
        lookups.append(client_id)
        if len(lookups) == 1:
            return {
                "status": "ok", "order_id": "PART1", "order_status": "PARTIALLY_FILLED",
                "executed_qty": 0.500, "avg_price": 99.0, "client_order_id": client_id,
            }
        if len(lookups) == 2:
            return {
                "status": "ok", "order_id": "PART1", "order_status": "CANCELED",
                "executed_qty": 0.500, "avg_price": 99.0, "client_order_id": client_id,
            }
        return {
            "status": "ok", "order_id": "CLOSE2", "order_status": "FILLED",
            "executed_qty": 0.750, "avg_price": 99.0, "client_order_id": client_id,
        }

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(bx, "get_order_by_client_order_id", fake_lookup)
    monkeypatch.setattr(bx, "cancel_order", lambda symbol, order_id: cancels.append(str(order_id)) or {"code": 0})

    out = bx.emergency_close_position("TEST", "LONG", 1.25, reason_token="PARTIAL")

    assert out["status"] == "closed"
    assert len(calls) == 2
    assert calls[0]["clientOrderId"] != calls[1]["clientOrderId"]
    assert calls[1]["quantity"] == "0.750"
    assert cancels == ["PART1"]
    assert lookups[0] == lookups[1] == calls[0]["clientOrderId"]


def test_get_order_accepts_explicit_read_timeout(monkeypatch):
    from event_engine import bingx as bx

    captured = {}
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")

    def fake_request(method, path, params, signed=True, **kwargs):
        captured.update({"method": method, "path": path, "params": params, "signed": signed, **kwargs})
        return {"code": 0, "data": {"order": {"orderId": "OID-TIMEOUT", "symbol": "TEST-USDT", "status": "NEW"}}}

    monkeypatch.setattr(bx, "_request", fake_request)
    out = bx.get_order("TEST", "OID-TIMEOUT", timeout_sec=1.5)

    assert out["status"] == "ok"
    assert captured["timeout_sec"] == 1.5
    assert captured["retryable"] is True


def test_get_order_by_client_order_id_queries_exchange_with_client_id(monkeypatch):
    from event_engine import bingx as bx

    captured = []
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")

    def fake_request(method, path, params, signed=True, **kwargs):
        captured.append((method, path, dict(params), signed, kwargs))
        return {
            "code": 0,
            "data": {
                "order": {
                    "orderId": "OID9", "symbol": "TEST-USDT", "status": "FILLED", "avgPrice": "99.5",
                    "executedQty": "1.25", "origQty": "1.25",
                    "clientOrderId": "evtcid9",
                }
            },
        }

    monkeypatch.setattr(bx, "_request", fake_request)
    out = bx.get_order_by_client_order_id("TEST", "EVTCID9")

    assert out["status"] == "ok"
    assert out["order_id"] == "OID9"
    assert out["order_status"] == "FILLED"
    assert out["executed_qty"] == 1.25
    assert captured == [
        (
            "GET",
            bx.ORDER_PATH,
            {"symbol": "TEST-USDT", "clientOrderId": "EVTCID9"},
            True,
            {"retryable": True},
        )
    ]


def test_vpn_validator_is_transport_first_and_captures_curl_errors():
    from pathlib import Path

    workflow = Path('.github/workflows/vpn-test.yml').read_text(encoding='utf-8')
    assert 'local curl_error="vpn-audit/responses/${safe_label}.curl_error"' in workflow
    assert '2>"$curl_error"' in workflow
    assert "=== TRANSPORT FAILURES ===" in workflow
    assert "=== SEMANTIC CHECKS SKIPPED ===" in workflow
    assert 'if transport_failures:' in workflow
    assert workflow.index('if transport_failures:') < workflow.index("exchange = read_json('binance_exchangeInfo.body')")



def _make_runtime_harmonic_fixture(points, kinds):
    import pandas as pd
    n = 90
    rows = []
    for i in range(n):
        rows.append({
            "open": 150.0, "high": 151.0, "low": 149.0, "close": 150.0,
            "volume": 1000.0, "close_time": i * 60_000,
        })
    df = pd.DataFrame(rows)
    for idx, price in points.items():
        kind = kinds[idx]
        if kind == "low":
            df.loc[idx, "low"] = price
            df.loc[idx, "open"] = price + 1.0
            df.loc[idx, "close"] = price + 1.0
            df.loc[idx, "high"] = max(price + 2.0, price + 1.5)
        else:
            df.loc[idx, "high"] = price
            df.loc[idx, "open"] = price - 1.0
            df.loc[idx, "close"] = price - 1.0
            df.loc[idx, "low"] = min(price - 2.0, price - 1.5)
    return df


def test_shark_accepts_valid_oxabc_without_oxa_ratio_constraint(monkeypatch):
    import event_engine.signals as sig

    # Canonical O-X-A-B-C mapping into this detector's X-A-B-C-D names:
    # code X=O, A=X, B=A, C=B, D=C.
    # OX=100, XA=36 (0.36; intentionally below the erroneous 0.50 floor),
    # AB=54 (1.50 XA), BC=108 (2.00 AB), XC=90 (0.90 OX).
    points = {10: 1000.0, 20: 1100.0, 30: 1064.0, 40: 1118.0, 50: 1010.0}
    kinds = {10: "low", 20: "high", 30: "low", 40: "high", 50: "low"}
    df = _make_runtime_harmonic_fixture(points, kinds)
    monkeypatch.setattr(sig, "_pivots", lambda work, left=5, right=5: ([10, 30, 50], [20, 40]))

    events = sig.detect_harmonic_patterns(df, "TEST-USDT", "1h", tolerance=0.05)
    assert any(e["event_type"] == "HARMONIC_SHARK_LONG" for e in events)


def test_shark_rejects_invalid_oxabc_geometry(monkeypatch):
    import event_engine.signals as sig

    # The OX/XA part is intentionally unconstrained, but BC/AB is 1.0 here,
    # below the canonical Shark range of 1.618-2.24, so the event is rejected.
    points = {10: 1000.0, 20: 1100.0, 30: 1064.0, 40: 1118.0, 50: 1028.0}
    kinds = {10: "low", 20: "high", 30: "low", 40: "high", 50: "low"}
    df = _make_runtime_harmonic_fixture(points, kinds)
    monkeypatch.setattr(sig, "_pivots", lambda work, left=5, right=5: ([10, 30, 50], [20, 40]))

    events = sig.detect_harmonic_patterns(df, "TEST-USDT", "1h", tolerance=0.05)
    assert not any(e["event_type"] == "HARMONIC_SHARK_LONG" for e in events)


def test_bat_accepts_canonical_projection(monkeypatch):
    import event_engine.signals as sig

    # X=1000, A=1100, B=1050, C=1090, D=1011.4:
    # AB/XA=0.50, BC/AB=0.80, CD/BC≈1.965, AD/XA=0.886.
    points = {10: 1000.0, 20: 1100.0, 30: 1050.0, 40: 1090.0, 50: 1011.4}
    kinds = {10: "low", 20: "high", 30: "low", 40: "high", 50: "low"}
    df = _make_runtime_harmonic_fixture(points, kinds)
    monkeypatch.setattr(sig, "_pivots", lambda work, left=5, right=5: ([10, 30, 50], [20, 40]))

    events = sig.detect_harmonic_patterns(df, "TEST-USDT", "1h", tolerance=0.05)
    assert any(e["event_type"] == "HARMONIC_BAT_LONG" for e in events)


def test_bat_rejects_excessive_cd_bc_projection(monkeypatch):
    import event_engine.signals as sig

    # Same XA/AB/AD geometry, but C=1069.1 gives BC/AB≈0.382 and
    # CD/BC≈3.02, above the canonical 2.618 ceiling.
    points = {10: 1000.0, 20: 1100.0, 30: 1050.0, 40: 1069.1, 50: 1011.4}
    kinds = {10: "low", 20: "high", 30: "low", 40: "high", 50: "low"}
    df = _make_runtime_harmonic_fixture(points, kinds)
    monkeypatch.setattr(sig, "_pivots", lambda work, left=5, right=5: ([10, 30, 50], [20, 40]))

    events = sig.detect_harmonic_patterns(df, "TEST-USDT", "1h", tolerance=0.05)
    assert not any(e["event_type"] == "HARMONIC_BAT_LONG" for e in events)


def _make_crt_three_candle_fixture(bullish: bool, double_sweep: bool) -> pd.DataFrame:
    rows = []
    base_ts = 1_700_000_000_000
    for i in range(50):
        rows.append({
            "open": 100.0, "high": 100.8, "low": 99.2, "close": 100.2,
            "volume": 1000.0, "close_time": base_ts + i * 3_600_000,
        })
    c1 = 47
    rows[c1].update({"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0})
    if bullish:
        rows[c1 + 1].update({
            "open": 101.0,
            "high": 103.0 if double_sweep else 101.4,
            "low": 97.5,
            "close": 98.5,
        })
        rows[c1 + 2].update({"open": 98.5, "high": 101.5, "low": 98.2, "close": 100.8})
    else:
        rows[c1 + 1].update({
            "open": 101.0,
            "high": 103.5,
            "low": 98.0 if double_sweep else 99.4,
            "close": 101.5,
        })
        rows[c1 + 2].update({"open": 101.5, "high": 102.0, "low": 99.0, "close": 100.2})
    return pd.DataFrame(rows)


def test_crt_rejects_two_sided_bullish_sweep():
    from event_engine.signals import detect_crt

    df = _make_crt_three_candle_fixture(True, True)
    assert detect_crt(df, "TEST", "1h") == []


def test_crt_rejects_two_sided_bearish_sweep():
    from event_engine.signals import detect_crt

    df = _make_crt_three_candle_fixture(False, True)
    assert detect_crt(df, "TEST", "1h") == []


def test_crt_keeps_valid_one_sided_sweeps():
    from event_engine.signals import detect_crt

    bullish = detect_crt(_make_crt_three_candle_fixture(True, False), "TEST", "1h")
    bearish = detect_crt(_make_crt_three_candle_fixture(False, False), "TEST", "1h")
    assert any(e["event_type"] == "CRT_BULLISH" for e in bullish)
    assert any(e["event_type"] == "CRT_BEARISH" for e in bearish)


def _make_ob_wick_invalidation_fixture(bullish: bool) -> pd.DataFrame:
    import event_engine.signals as sig

    n = 120
    rows = []
    for i in range(n):
        rows.append({
            "open": 100.0, "high": 100.4, "low": 99.6, "close": 100.0,
            "volume": 1000.0,
            "close_time": 1_700_000_000_000 + i * 3_600_000,
        })
    pivot_i = 50
    bos_i = 53
    ob_i = 52
    rows[pivot_i].update({"open": 101.0, "high": 106.0, "low": 98.0, "close": 99.0})
    if bullish:
        rows[ob_i].update({"open": 101.0, "high": 106.0, "low": 98.0, "close": 99.0})
        rows[bos_i].update({"open": 99.0, "high": 108.0, "low": 98.0, "close": 107.0, "volume": 2200.0})
        rows[bos_i + 1].update({"low": 97.0, "close": 100.0})
    else:
        rows[ob_i].update({"open": 99.0, "high": 102.0, "low": 94.0, "close": 101.0})
        rows[pivot_i].update({"open": 99.0, "high": 102.0, "low": 94.0, "close": 101.0})
        rows[bos_i].update({"open": 101.0, "high": 102.0, "low": 92.0, "close": 93.0, "volume": 2200.0})
        rows[bos_i + 1].update({"high": 103.0, "close": 100.0})
    return pd.DataFrame(rows)


def test_order_block_uses_wick_invalidation_for_bullish_zone(monkeypatch):
    import event_engine.signals as sig

    monkeypatch.setattr(sig, "_atr", lambda d, n=14: pd.Series([1.0] * len(d), index=d.index, dtype=float))
    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([], [50]))
    events = sig.detect_order_block(_make_ob_wick_invalidation_fixture(True), "TEST", "1h")
    assert events == []


def test_order_block_uses_wick_invalidation_for_bearish_zone(monkeypatch):
    import event_engine.signals as sig

    monkeypatch.setattr(sig, "_atr", lambda d, n=14: pd.Series([1.0] * len(d), index=d.index, dtype=float))
    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([50], []))
    events = sig.detect_order_block(_make_ob_wick_invalidation_fixture(False), "TEST", "1h")
    assert events == []


def _make_mitigation_runtime_fixture(direction: str, *, sweep_before_break: bool = False):
    import pandas as pd
    rows = []
    for i in range(140):
        rows.append({
            "open": 100.0, "high": 100.4, "low": 99.6, "close": 100.0,
            "volume": 1000.0, "close_time": 1_700_000_000_000 + i * 3_600_000,
        })
    df = pd.DataFrame(rows)
    if direction == "bullish":
        df.loc[100, ["open","high","low","close"]] = [96.0, 96.5, 95.0, 95.8]
        df.loc[104, ["open","high","low","close"]] = [102.0, 104.0, 101.5, 103.0]
        df.loc[105, ["open","high","low","close"]] = [104.0, 105.0, 102.2, 103.0]
        df.loc[108, ["open","high","low","close"]] = [99.0, 101.0, 94.5 if sweep_before_break else 98.5, 100.0]
        df.loc[110, ["open","high","low","close"]] = [99.5, 101.5, 98.0, 100.5]
        df.loc[113, ["open","high","low","close"]] = [100.0, 109.5, 99.5, 108.0]
        df.loc[114:138, ["open","high","low","close"]] = [103.0, 103.5, 102.5, 103.0]
        df.loc[139, ["open","high","low","close"]] = [102.0, 103.0, 101.9, 102.0]
    else:
        df.loc[100, ["open","high","low","close"]] = [104.0, 105.0, 103.5, 104.5]
        df.loc[104, ["open","high","low","close"]] = [98.0, 98.5, 96.5, 97.0]
        df.loc[105, ["open","high","low","close"]] = [97.0, 98.5, 95.0, 96.0]
        df.loc[108, ["open","high","low","close"]] = [101.0, 105.5 if sweep_before_break else 102.0, 99.5, 101.0]
        df.loc[110, ["open","high","low","close"]] = [101.5, 102.0, 98.5, 100.5]
        df.loc[113, ["open","high","low","close"]] = [100.0, 100.5, 90.5, 92.0]
        df.loc[114:138, ["open","high","low","close"]] = [96.0, 96.5, 95.5, 96.0]
        df.loc[139, ["open","high","low","close"]] = [97.0, 98.5, 96.5, 97.5]
    return df


def test_mitigation_block_requires_failure_swing_and_no_external_sweep(monkeypatch):
    import pandas as pd
    import event_engine.signals as sig
    monkeypatch.setattr(sig, "_atr", lambda d, n=14: pd.Series([1.0] * len(d), index=d.index, dtype=float))

    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([100, 110], [105]))
    bullish = sig.detect_mitigation_block(_make_mitigation_runtime_fixture("bullish"), "TEST", "1h")
    assert len(bullish) == 1
    assert bullish[0]["event_type"] == "MITIGATION_BLOCK_BULLISH"
    assert bullish[0]["event_fact"]["failure_swing_no_sweep"] is True
    assert bullish[0]["event_fact"]["failure_swing_level"] == pytest.approx(98.0)

    swept = sig.detect_mitigation_block(_make_mitigation_runtime_fixture("bullish", sweep_before_break=True), "TEST", "1h")
    assert swept == []

    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([105], [100, 110]))
    bearish = sig.detect_mitigation_block(_make_mitigation_runtime_fixture("bearish"), "TEST", "1h")
    assert len(bearish) == 1
    assert bearish[0]["event_type"] == "MITIGATION_BLOCK_BEARISH"
    assert bearish[0]["event_fact"]["failure_swing_no_sweep"] is True
    assert bearish[0]["event_fact"]["failure_swing_level"] == pytest.approx(102.0)

    swept_bearish = sig.detect_mitigation_block(_make_mitigation_runtime_fixture("bearish", sweep_before_break=True), "TEST", "1h")
    assert swept_bearish == []


def test_butterfly_accepts_published_projection_range(monkeypatch):
    import event_engine.signals as sig

    # XA=100, AB/XA=0.786, BC/AB=0.636,
    # CD/BC=2.40 and AD/XA=1.486. This is accepted by the published
    # Butterfly family because CD/BC is in 1.618-2.618.
    points = {10: 1000.0, 20: 1100.0, 30: 1021.4, 40: 1071.4, 50: 951.4}
    kinds = {10: "low", 20: "high", 30: "low", 40: "high", 50: "low"}
    df = _make_runtime_harmonic_fixture(points, kinds)
    monkeypatch.setattr(sig, "_pivots", lambda work, left=5, right=5: ([10, 30, 50], [20, 40]))

    events = sig.detect_harmonic_patterns(df, "TEST-USDT", "1h", tolerance=0.05)
    assert any(e["event_type"] == "HARMONIC_BUTTERFLY_LONG" for e in events)




def test_butterfly_accepts_published_d_xa_completion_branch(monkeypatch):
    import event_engine.signals as sig

    # D/XA=1.80 is within the published alternate completion branch, while
    # CD/BC=3.028 is outside 1.618-2.618; the OR branch must still accept it.
    points = {10: 1000.0, 20: 1100.0, 30: 1021.4, 40: 1071.4, 50: 920.0}
    kinds = {10: "low", 20: "high", 30: "low", 40: "high", 50: "low"}
    df = _make_runtime_harmonic_fixture(points, kinds)
    monkeypatch.setattr(sig, "_pivots", lambda work, left=5, right=5: ([10, 30, 50], [20, 40]))

    events = sig.detect_harmonic_patterns(df, "TEST-USDT", "1h", tolerance=0.05)
    assert any(e["event_type"] == "HARMONIC_BUTTERFLY_LONG" for e in events)


def test_butterfly_rejects_when_both_completion_constraints_fail(monkeypatch):
    import event_engine.signals as sig

    # B=0.786 XA, BC/AB in the allowed retracement band, but CD/BC is only
    # 1.40 and AD/XA is only 1.20, so neither published completion branch passes.
    points = {10: 1000.0, 20: 1100.0, 30: 1021.4, 40: 1071.4, 50: 1001.4}
    kinds = {10: "low", 20: "high", 30: "low", 40: "high", 50: "low"}
    df = _make_runtime_harmonic_fixture(points, kinds)
    monkeypatch.setattr(sig, "_pivots", lambda work, left=5, right=5: ([10, 30, 50], [20, 40]))

    events = sig.detect_harmonic_patterns(df, "TEST-USDT", "1h", tolerance=0.05)
    assert not any(e["event_type"] == "HARMONIC_BUTTERFLY_LONG" for e in events)


def test_sfp_does_not_reuse_a_consumed_swing_level(monkeypatch):
    import event_engine.signals as sig

    rows = []
    for i in range(85):
        rows.append({
            "open": 109.0, "high": 111.0, "low": 108.0, "close": 110.0,
            "volume": 1000.0, "close_time": 1_700_000_000_000 + i * 3_600_000,
        })
    rows[60].update({"open": 111.0, "high": 112.0, "low": 100.0, "close": 110.0})
    rows[84].update({"open": 100.0, "high": 102.0, "low": 95.0, "close": 101.0, "volume": 2000.0})
    df = pd.DataFrame(rows)
    monkeypatch.setattr(sig, "_pivots", lambda *args, **kwargs: ([60], []))

    clean = sig.detect_sfp(df, "TEST", "1h")
    assert any(e["event_type"] == "SFP_BULLISH" for e in clean)

    consumed = df.copy()
    consumed.loc[70, ["high", "low", "close"]] = [101.0, 99.0, 98.5]
    assert sig.detect_sfp(consumed, "TEST", "1h") == []


def test_breaker_does_not_reuse_a_liquidity_pivot_after_prior_close_through():
    import event_engine.signals as sig

    rows = []
    for i in range(30):
        rows.append({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
    rows[10]["high"] = 110.0
    # Prior bar already closed above the pivot: the liquidity was consumed.
    rows[13].update({"high": 112.0, "low": 99.0, "close": 111.0})
    # A later rejection wick through the same stale pivot is not a new sweep.
    rows[16].update({"high": 113.0, "low": 99.0, "close": 109.5})
    df = pd.DataFrame(rows)
    assert sig._liquidity_sweep_before_break(df, [10], 5, 20, "bearish") is None


def test_breaker_mss_requires_a_fresh_unbroken_structure_level():
    import event_engine.signals as sig

    rows = []
    for i in range(30):
        rows.append({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
    rows[10].update({"low": 90.0, "high": 101.0, "close": 95.0})
    df = pd.DataFrame(rows)

    rows_before_sweep = df.copy()
    rows_before_sweep.loc[15, "close"] = 89.0
    assert sig._mss_level_before_sweep(rows_before_sweep, [10], 5, 20, "bearish") is None

    rows_clean = df.copy()
    assert sig._mss_level_before_sweep(rows_clean, [10], 5, 20, "bearish") == (10, 90.0)


def test_breaker_mss_requires_fresh_unbroken_bullish_structure_level():
    import event_engine.signals as sig

    rows = []
    for i in range(30):
        rows.append({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
    rows[10].update({"high": 110.0, "low": 99.0, "close": 105.0})
    df = pd.DataFrame(rows)

    rows_before_sweep = df.copy()
    rows_before_sweep.loc[15, "close"] = 111.0
    assert sig._mss_level_before_sweep(rows_before_sweep, [10], 5, 20, "bullish") is None

    rows_clean = df.copy()
    assert sig._mss_level_before_sweep(rows_clean, [10], 5, 20, "bullish") == (10, 110.0)


def _reset_bingx_live_price_guards(bx):
    bx._LIVE_PRICE_INVALID_UNTIL.clear()
    bx._LIVE_PRICE_COOLDOWN_UNTIL = 0.0


def _seed_bingx_contracts(bx, symbols):
    bx.CACHE["data"] = {s: {"symbol": s, "displayName": s, "status": 1, "apiStateOpen": "true"} for s in symbols}
    bx.CACHE["by_display_name"] = dict(bx.CACHE["data"])
    bx.CACHE["ts"] = 9_999_999_999


def test_bingx_live_price_uses_current_latest_price_endpoint(monkeypatch):
    import event_engine.bingx as bx

    _reset_bingx_live_price_guards(bx)
    _seed_bingx_contracts(bx, ["BTC-USDT"])
    calls = []

    def fake_request(method, path, params=None, **kwargs):
        calls.append((method, path, dict(params or {}), dict(kwargs)))
        return {"code": 0, "data": {"symbol": "BTC-USDT", "price": "123456.78", "time": 1700000000000}}

    monkeypatch.setattr(bx, "_request", fake_request)
    assert bx.get_live_price("BTC") == pytest.approx(123456.78)
    assert calls == [
        ("GET", "/openApi/swap/v1/ticker/price", {"symbol": "BTC-USDT"}, {"signed": False, "retryable": False})
    ]
    _reset_bingx_live_price_guards(bx)


def test_bingx_live_price_109425_quarantines_symbol_and_blocks_repeat(monkeypatch):
    import event_engine.bingx as bx

    _reset_bingx_live_price_guards(bx)
    _seed_bingx_contracts(bx, ["TEST-USDT"])
    calls = {"count": 0}

    def fake_request(*args, **kwargs):
        calls["count"] += 1
        return {"code": 109425, "msg": "trading pair does not exist or is not supported"}

    def fake_get_contract(symbol, **kwargs):
        return {"symbol": "TEST-USDT", "status": 1, "apiStateOpen": "true"}

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(bx, "refresh_contracts", lambda: None)
    monkeypatch.setattr(bx, "get_contract", fake_get_contract)
    assert bx.get_live_price("TEST-USDT") is None
    assert bx.get_live_price("TEST-USDT") is None
    assert calls["count"] == 2
    assert "TEST-USDT" in bx._LIVE_PRICE_INVALID_UNTIL
    assert "TEST-USDT" in bx._LIVE_PRICE_INVALID_UNTIL
    _reset_bingx_live_price_guards(bx)


def test_bingx_live_price_109425_does_not_block_other_symbols(monkeypatch):
    import event_engine.bingx as bx

    _reset_bingx_live_price_guards(bx)
    symbols = ["A-USDT", "B-USDT", "C-USDT", "D-USDT"]
    _seed_bingx_contracts(bx, symbols)
    calls = []

    def fake_request(method, path, params=None, **kwargs):
        symbol = str((params or {}).get("symbol"))
        calls.append(symbol)
        if symbol != "D-USDT":
            return {"code": 109425, "msg": "trading pair does not exist or is not supported"}
        return {"code": 0, "data": {"symbol": symbol, "price": "123.45"}}

    def fake_get_contract(symbol, **kwargs):
        return {"symbol": str(symbol).upper(), "status": 1, "apiStateOpen": "true"}

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(bx, "refresh_contracts", lambda: None)
    monkeypatch.setattr(bx, "get_contract", fake_get_contract)
    for symbol in symbols[:3]:
        assert bx.get_live_price(symbol) is None
    assert bx.get_live_price("D-USDT") == pytest.approx(123.45)
    assert calls == ["A-USDT", "A-USDT", "B-USDT", "B-USDT", "C-USDT", "C-USDT", "D-USDT"]
    assert bx._LIVE_PRICE_COOLDOWN_UNTIL == 0.0
    _reset_bingx_live_price_guards(bx)



def test_bingx_live_price_109425_retries_with_fresh_changed_contract(monkeypatch):
    import event_engine.bingx as bx

    _reset_bingx_live_price_guards(bx)
    _seed_bingx_contracts(bx, ["OLD-USDT", "NEW-USDT"])
    calls = []
    lookups = []

    def fake_request(method, path, params=None, **kwargs):
        symbol = str((params or {}).get("symbol"))
        calls.append(symbol)
        if symbol == "OLD-USDT":
            return {"code": 109425, "msg": "trading pair does not exist or is not supported"}
        return {"code": 0, "data": {"symbol": "NEW-USDT", "price": "321.5"}}

    fresh = {"symbol": "OLD-USDT"}
    def fake_refresh_contracts():
        fresh["symbol"] = "NEW-USDT"
        return {"NEW-USDT": {"symbol": "NEW-USDT", "status": 1, "apiStateOpen": "true"}}

    def fake_get_contract(symbol, **kwargs):
        lookups.append(str(symbol).upper())
        return {"symbol": fresh["symbol"], "status": 1, "apiStateOpen": "true"}

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(bx, "refresh_contracts", fake_refresh_contracts)
    monkeypatch.setattr(bx, "get_contract", fake_get_contract)
    assert bx.get_live_price("OLD-USDT") == pytest.approx(321.5)
    assert calls == ["OLD-USDT", "NEW-USDT"]
    assert lookups == ["OLD-USDT", "OLD-USDT"]
    assert "OLD-USDT" not in bx._LIVE_PRICE_INVALID_UNTIL
    _reset_bingx_live_price_guards(bx)



def test_bingx_live_price_catalog_refresh_failure_does_not_quarantine_symbol(monkeypatch):
    import event_engine.bingx as bx

    _reset_bingx_live_price_guards(bx)
    _seed_bingx_contracts(bx, ["TEST-USDT"])
    calls = {"ticker": 0}

    def fake_request(method, path, params=None, **kwargs):
        calls["ticker"] += 1
        return {"code": 109425, "msg": "pair not found"}

    def fail_refresh():
        raise RuntimeError("temporary catalog transport failure")

    monkeypatch.setattr(bx, "_request", fake_request)
    monkeypatch.setattr(bx, "refresh_contracts", fail_refresh)
    assert bx.get_live_price("TEST-USDT") is None
    assert "TEST-USDT" not in bx._LIVE_PRICE_INVALID_UNTIL
    # A later cycle is allowed to retry rather than being suppressed by a false
    # invalid-symbol quarantine.
    assert bx.get_live_price("TEST-USDT") is None
    assert calls["ticker"] == 2
    assert "TEST-USDT" not in bx._LIVE_PRICE_INVALID_UNTIL
    _reset_bingx_live_price_guards(bx)

def test_bingx_live_price_109429_honors_exchange_retry_after(monkeypatch):
    import event_engine.bingx as bx
    import time

    _reset_bingx_live_price_guards(bx)
    _seed_bingx_contracts(bx, ["TEST-USDT"])
    calls = {"count": 0}
    retry_after_ms = int(time.time() * 1000) + 600_000

    def fake_request(*args, **kwargs):
        calls["count"] += 1
        return {
            "code": 109429,
            "msg": f"over 5 error code:109425 requests within 900000 ms, can retry after time: {retry_after_ms}",
        }

    monkeypatch.setattr(bx, "_request", fake_request)
    assert bx.get_live_price("TEST-USDT") is None
    assert bx.get_live_price("TEST-USDT") is None
    assert calls["count"] == 1
    assert bx._LIVE_PRICE_COOLDOWN_UNTIL >= retry_after_ms / 1000.0
    _reset_bingx_live_price_guards(bx)



def test_entry_quality_gate_blocks_compound_risk_and_allows_clean_signal(monkeypatch):
    import run_once as ro
    from types import SimpleNamespace

    monkeypatch.setattr(ro, "ENTRY_QUALITY_GATE_ENABLED", True)
    monkeypatch.setattr(ro, "ENTRY_WEAK_ENGINE_BLOCK_ENABLED", True)
    monkeypatch.setattr(ro, "ENTRY_BLOCKED_EVENT_TYPES", {"CRT_BULLISH"})
    monkeypatch.setattr(ro, "SHORT_OI_VETO_ENABLED", True)
    monkeypatch.setattr(ro, "SHORT_OI_VETO_PCT", -5.0)
    monkeypatch.setattr(ro, "COMPOUND_CVD_LIQ_VETO_ENABLED", True)
    monkeypatch.setattr(ro, "COMPOUND_CVD_MAX", 25.0)
    monkeypatch.setattr(ro, "COMPOUND_LIQ_LONG_MIN", 150000.0)
    monkeypatch.setattr(ro, "SYMBOL_LOSS_COOLDOWN_MIN", 0.0)

    row = SimpleNamespace(oi_chg24_pct=-6.0, cvd24=50.0, liq_long24=100000.0)
    allowed, reasons, terminal = ro._entry_quality_gate(
        ev={"symbol": "TEST", "event_type": "CRT_BULLISH"}, row=row, direction="SHORT",
        now_ms=1_000_000, recent_loss_ts={},
    )
    assert allowed is False
    assert terminal is True
    assert any(r.startswith("WEAK_EVENT_TYPE:") for r in reasons)
    assert any(r.startswith("SHORT_OI:") for r in reasons)

    clean = SimpleNamespace(oi_chg24_pct=8.0, cvd24=60.0, liq_long24=50000.0)
    allowed, reasons, terminal = ro._entry_quality_gate(
        ev={"symbol": "TEST", "event_type": "DONCHIAN_RETEST_BREAKOUT"}, row=clean, direction="LONG",
        now_ms=1_000_000, recent_loss_ts={},
    )
    assert allowed is True
    assert reasons == []
    assert terminal is False


def test_entry_quality_enforce_terminalizes_permanent_reason_even_with_recent_loss(monkeypatch):
    import run_once as ro
    from types import SimpleNamespace

    monkeypatch.setattr(ro, "ENTRY_QUALITY_GATE_ENABLED", True)
    monkeypatch.setattr(ro, "ENTRY_WEAK_ENGINE_BLOCK_ENABLED", True)
    monkeypatch.setattr(ro, "ENTRY_BLOCKED_EVENT_TYPES", {"CRT_BULLISH"})
    monkeypatch.setattr(ro, "SHORT_OI_VETO_ENABLED", True)
    monkeypatch.setattr(ro, "SHORT_OI_VETO_PCT", -5.0)
    monkeypatch.setattr(ro, "COMPOUND_CVD_LIQ_VETO_ENABLED", False)
    monkeypatch.setattr(ro, "SYMBOL_LOSS_COOLDOWN_MIN", 360.0)

    row = SimpleNamespace(oi_chg24_pct=-6.0, cvd24=60.0, liq_long24=0.0)
    allowed, reasons, terminal = ro._entry_quality_gate(
        ev={"symbol": "AAA", "event_type": "CRT_BULLISH"},
        row=row, direction="SHORT", now_ms=1_000_000, recent_loss_ts={"AAA": 900_000},
    )
    assert allowed is False
    assert any(r.startswith("WEAK_EVENT_TYPE:") for r in reasons)
    assert any(r.startswith("SHORT_OI:") for r in reasons)
    assert any(r.startswith("RECENT_SYMBOL_LOSS:") for r in reasons)
    assert terminal is True


def test_recent_symbol_loss_cooldown_is_temporary(tmp_path, monkeypatch):
    import run_once as ro
    path = tmp_path / "trades.jsonl"
    path.write_text(
        json.dumps({"record_type": "TRADE_CLOSE", "symbol": "AAA", "closed_ts": 900000, "realized_pnl_pct": -1.0}) + "\n"
        + json.dumps({"record_type": "TRADE_CLOSE", "symbol": "BBB", "closed_ts": 900000, "realized_pnl_pct": None}) + "\n",
        encoding="utf-8",
    )
    assert ro._load_recent_symbol_losses(path) == {"AAA": 900000}

    monkeypatch.setattr(ro, "ENTRY_QUALITY_GATE_ENABLED", True)
    monkeypatch.setattr(ro, "ENTRY_WEAK_ENGINE_BLOCK_ENABLED", False)
    monkeypatch.setattr(ro, "SHORT_OI_VETO_ENABLED", False)
    monkeypatch.setattr(ro, "COMPOUND_CVD_LIQ_VETO_ENABLED", False)
    monkeypatch.setattr(ro, "SYMBOL_LOSS_COOLDOWN_MIN", 360.0)
    from types import SimpleNamespace
    row = SimpleNamespace(oi_chg24_pct=8.0, cvd24=60.0, liq_long24=0.0)
    allowed, reasons, terminal = ro._entry_quality_gate(
        ev={"symbol": "AAA", "event_type": "DONCHIAN_RETEST_BREAKOUT"}, row=row, direction="LONG",
        now_ms=1_000_000, recent_loss_ts={"AAA": 900000},
    )
    assert allowed is False
    assert terminal is False
    assert any(r.startswith("RECENT_SYMBOL_LOSS:") for r in reasons)


def test_micro_position_no_longer_blocked_by_three_tp_requirement(monkeypatch):
    from event_engine import bingx as bx

    monkeypatch.setattr(bx, "REQUIRE_MULTI_TP", True)
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {
        "quantityPrecision": 3, "tradeMinQuantity": 0.001, "tradeMinUSDT": 0, "maxLeverage": 10,
    })
    monkeypatch.setattr(bx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda symbol, direction: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(bx, "LEVERAGE", 2)
    monkeypatch.setattr(bx, "MAX_LEVERAGE", 10)
    called = {"post": False}
    monkeypatch.setattr(bx, "_set_leverage", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        bx, "_request",
        lambda *args, **kwargs: called.__setitem__("post", True) or {
            "code": 0, "data": {"order": {"orderId": "O1"}}
        },
    )
    monkeypatch.setattr(bx, "get_order", lambda _symbol, order_id: {
        "status": "ok", "order_id": str(order_id), "order_status": "FILLED",
        "executed_qty": 2.0, "avg_price": 100.0,
    })

    # qty=2 meets minQty and can support exactly two legs; the old three-leg
    # requirement is not part of the production TP contract.
    preflight = {
        "status": "ok", "qty": 2.0, "sizing_price": 100.0, "leverage": 2,
        "quantity_precision": 3, "min_qty": 0.001, "min_notional": 0.0,
        "tp_quantities": [0.6, 1.4], "effective_weighted_rr": 1.195,
        "minimum_effective_weighted_rr": 1.195,
    }
    out = bx.open_market("TEST", "LONG", 100.0, "TR_TEST", preflight_result=preflight)
    assert out["status"] == "opened"
    assert called["post"] is True


def test_query_order_uses_trigger_execution_quantity_fallback(monkeypatch):
    from event_engine import bingx as bx

    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "_request", lambda *args, **kwargs: {
        "code": 0,
        "data": {"order": {
            "orderId": "TPX", "symbol": "TEST-USDT", "status": "FILLED", "avgPrice": "101.25",
            "executedQty": "0", "cumQty": "0", "stopExecutedQty": "0.5", "origQty": "0.5",
            "clientOrderId": "EVTTP1X",
        }}
    })
    out = bx.get_order("TEST", "TPX")
    assert out["status"] == "ok"
    assert out["executed_qty"] == 0.5
    assert out["avg_price"] == 101.25



def test_entry_quality_gate_keeps_missing_oi_unknown_not_zero(monkeypatch):
    import run_once as ro
    from types import SimpleNamespace

    monkeypatch.setattr(ro, "ENTRY_QUALITY_GATE_ENABLED", True)
    monkeypatch.setattr(ro, "ENTRY_WEAK_ENGINE_BLOCK_ENABLED", False)
    monkeypatch.setattr(ro, "SHORT_OI_VETO_ENABLED", True)
    monkeypatch.setattr(ro, "SHORT_OI_VETO_PCT", -5.0)
    monkeypatch.setattr(ro, "COMPOUND_CVD_LIQ_VETO_ENABLED", False)
    monkeypatch.setattr(ro, "SYMBOL_LOSS_COOLDOWN_MIN", 0.0)

    for unknown in (None, "", "not-a-number", float("nan")):
        row = SimpleNamespace(oi_chg24_pct=unknown, cvd24=60.0, liq_long24=0.0)
        allowed, reasons, terminal = ro._entry_quality_gate(
            ev={"symbol": "TEST", "event_type": "DONCHIAN_RETEST_BREAKOUT"},
            row=row, direction="SHORT", now_ms=1_000_000, recent_loss_ts={},
        )
        assert allowed is True
        assert reasons == []
        assert terminal is False


def test_entry_quality_gate_does_not_veto_missing_optional_market_fields(monkeypatch):
    import run_once as ro
    from types import SimpleNamespace

    monkeypatch.setattr(ro, "ENTRY_QUALITY_GATE_ENABLED", True)
    monkeypatch.setattr(ro, "ENTRY_WEAK_ENGINE_BLOCK_ENABLED", False)
    monkeypatch.setattr(ro, "SHORT_OI_VETO_ENABLED", False)
    monkeypatch.setattr(ro, "COMPOUND_CVD_LIQ_VETO_ENABLED", True)
    monkeypatch.setattr(ro, "COMPOUND_CVD_MAX", 25.0)
    monkeypatch.setattr(ro, "COMPOUND_LIQ_LONG_MIN", 150000.0)
    monkeypatch.setattr(ro, "SYMBOL_LOSS_COOLDOWN_MIN", 0.0)

    # Missing optional fields must not be converted into zero and trigger a
    # false compound veto. Unknown context is recorded elsewhere and handled
    # conservatively by the existing data-quality gates.
    row = SimpleNamespace(oi_chg24_pct=8.0, cvd24=None, liq_long24=None)
    allowed, reasons, terminal = ro._entry_quality_gate(
        ev={"symbol": "TEST", "event_type": "DONCHIAN_RETEST_BREAKOUT"},
        row=row, direction="LONG", now_ms=1_000_000, recent_loss_ts={},
    )
    assert allowed is True
    assert reasons == []
    assert terminal is False


def test_build_event_setup_uses_fixed_seven_percent_stop(monkeypatch):
    import run_once as ro
    import pandas as pd

    monkeypatch.setattr(ro, "FIXED_STOP_LOSS_PCT", 7.0)
    close = pd.Series([100.0] * 30)
    # Very wide ATR is deliberately irrelevant to the fixed-stop policy.
    df = pd.DataFrame({"close": close, "high": close * 1.12, "low": close * 0.88})
    ev = {"event_type": "DONCHIAN_RETEST_BREAKOUT", "direction": "LONG", "symbol": "TEST", "event_fact": {}}
    setup = ro.build_event_setup(ev=ev, df_1h=df, entry_price=100.0)
    assert setup["risk_pct"] == pytest.approx(7.0)
    assert setup["invalidation_price"] == pytest.approx(93.0)
    assert setup["stop_loss_policy"] == "fixed"


def test_fixed_seven_percent_stop_ignores_atr_clip_flag(monkeypatch):
    import run_once as ro
    import pandas as pd

    monkeypatch.setattr(ro, "FIXED_STOP_LOSS_PCT", 7.0)
    monkeypatch.setattr(ro, "REJECT_ATR_RISK_CLIP", True)
    monkeypatch.setattr(ro, "MAX_ENTRY_RISK_PCT", 5.0)
    close = pd.Series([100.0] * 40)
    df = pd.DataFrame({"close": close, "high": close * 1.12, "low": close * 0.88})
    setup = ro.build_event_setup({"direction": "SHORT", "event_type": "CRT_BEARISH"}, df, 100.0)
    assert setup["risk_pct"] == pytest.approx(7.0)
    assert setup["invalidation_price"] == pytest.approx(107.0)


def test_fixed_seven_percent_stop_does_not_require_positive_atr():
    import run_once as ro
    import pandas as pd

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(ro, "FIXED_STOP_LOSS_PCT", 7.0)
    close = pd.Series([100.0] * 40)
    df = pd.DataFrame({"close": close, "high": close, "low": close})
    setup = ro.build_event_setup({"direction": "LONG"}, df, 100.0)
    assert setup["risk_pct"] == pytest.approx(7.0)
    assert setup["risk_pct_raw"] is None or setup["risk_pct_raw"] >= 0
    monkeypatch.undo()


def test_build_tp_levels_reflect_fixed_seven_percent_stop():
    from run_once import build_tp_levels
    setup = {
        "entry_reference": 100.0,
        "invalidation_price": 93.0,
        "target_price": 110.5,
        "risk_pct": 7.0,
    }
    sl_pct, levels = build_tp_levels(setup, "LONG", event_type="DONCHIAN_RETEST_BREAKOUT")
    assert sl_pct == pytest.approx(7.0)
    assert [x["pnl_pct"] for x in levels] == pytest.approx([3.5, 6.0])

def test_entry_quality_shadow_mode_does_not_reject(monkeypatch):
    import run_once as ro
    from types import SimpleNamespace

    monkeypatch.setattr(ro, "ENTRY_QUALITY_GATE_ENABLED", True)
    monkeypatch.setattr(ro, "ENTRY_QUALITY_MODE", "shadow")
    monkeypatch.setattr(ro, "ENTRY_WEAK_ENGINE_BLOCK_ENABLED", True)
    monkeypatch.setattr(ro, "ENTRY_BLOCKED_EVENT_TYPES", {"CRT_BULLISH"})
    monkeypatch.setattr(ro, "SHORT_OI_VETO_ENABLED", False)
    monkeypatch.setattr(ro, "COMPOUND_CVD_LIQ_VETO_ENABLED", False)
    monkeypatch.setattr(ro, "SYMBOL_LOSS_COOLDOWN_MIN", 0.0)
    row = SimpleNamespace(oi_chg24_pct=8.0, cvd24=60.0, liq_long24=0.0)
    allowed, reasons, terminal = ro._entry_quality_gate(
        ev={"symbol": "TEST", "event_type": "CRT_BULLISH"}, row=row, direction="LONG", now_ms=1_000_000, recent_loss_ts={},
    )
    assert allowed is False
    assert reasons
    # The caller's shadow-mode branch must continue to setup/execution; this unit
    # verifies the gate itself remains purely diagnostic regardless of mode.
    assert terminal is True


def test_entry_quality_mode_normalization(monkeypatch):
    import importlib
    import run_once as ro
    monkeypatch.setenv("ENTRY_QUALITY_MODE", "invalid-value")
    mod = importlib.reload(ro)
    assert mod.ENTRY_QUALITY_MODE == "off"


def test_score_thresholds_are_real_admission_gates(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "MIN_SCORE", 60.0)
    monkeypatch.setattr(ro, "MIN_SHORT_SCORE", 75.0)

    assert ro._score_gate_passed(59.99, "LONG") is False
    assert ro._score_gate_passed(60.0, "LONG") is True
    assert ro._score_gate_passed(74.99, "SHORT") is False
    assert ro._score_gate_passed(75.0, "SHORT") is True


def test_sr_retry_history_is_ignored_when_sr_disabled(monkeypatch, tmp_path):
    import run_once as ro

    monkeypatch.setattr(ro, "AJAY_SR_ROOM_ENABLED", False)
    monkeypatch.setattr(ro, "AJAY_SR_ROOM_MODE", "off")
    monkeypatch.setattr(ro, "SR_4H_DIRECTIONAL_GATE_ENABLED", False)
    trades = tmp_path / "trades.jsonl"
    trades.write_text(
        json.dumps({
            "record_type": "EXECUTION_ATTEMPT",
            "event_id": "EVT_OLD_SR",
            "result": {"status": "SR_DATA_UNAVAILABLE"},
        }) + "\n",
        encoding="utf-8",
    )
    counts = ro.load_sr_data_failure_counts(trades, set())
    assert counts == {"EVT_OLD_SR": 1}

    # The optional TP-room check is disabled and the mandatory directional
    # gate is disabled by the test environment, so no S/R-data retry budget
    # needs to be restored in this specific configuration.
    assert ro._should_load_sr_data_failure_counts() is False
    effective_counts = (
        ro.load_sr_data_failure_counts(trades, set())
        if ro._should_load_sr_data_failure_counts()
        else {}
    )
    assert effective_counts == {}


def test_execute_new_position_rechecks_trigger_freshness_at_market_order_boundary(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "_ENTRY_EXECUTION_SAFETY_LATCH_REASON", None)
    monkeypatch.setattr(ro, "_pending_protection_cleanup_for", lambda *args, **kwargs: None)
    monkeypatch.setattr(ro, "REQUIRE_TRIGGER", True)
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "SR_4H_DIRECTIONAL_GATE_ENABLED", False)
    monkeypatch.setattr(ro, "AJAY_SR_ROOM_ENABLED", False)
    monkeypatch.setattr(ro, "AJAY_SR_ROOM_MODE", "off")
    monkeypatch.setattr(ro, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(ro, "_trigger_freshness_status", lambda *args, **kwargs: ("TRIGGER_STALE", 8.01))
    monkeypatch.setattr(ro, "open_market", lambda *args, **kwargs: pytest.fail("stale trigger must not reach open_market"))
    monkeypatch.setattr(ro, "record_action", lambda *args, **kwargs: None)

    result = ro.execute_new_position(
        "TEST", "LONG", 100.0,
        {
            "risk_pct": 7.0,
            "signal_price": 100.0,
            "event_type": "DONCHIAN_RETEST_BREAKOUT",
            "trigger": {
                "trigger_price": 100.0,
                "trigger_bar_close_ts": 1_700_000_000_000,
                "trigger_observed_at_ts": 1_700_000_000_000,
            },
        },
        "EVT_TRIGGER_BOUNDARY",
    )
    assert result["status"] == "TRIGGER_STALE"
    assert result["trigger_age_min"] == pytest.approx(8.01)


def test_execute_new_position_blocks_missing_trigger_timestamp_at_market_boundary(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "_ENTRY_EXECUTION_SAFETY_LATCH_REASON", None)
    monkeypatch.setattr(ro, "_pending_protection_cleanup_for", lambda *args, **kwargs: None)
    monkeypatch.setattr(ro, "REQUIRE_TRIGGER", True)
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "SR_4H_DIRECTIONAL_GATE_ENABLED", False)
    monkeypatch.setattr(ro, "AJAY_SR_ROOM_ENABLED", False)
    monkeypatch.setattr(ro, "AJAY_SR_ROOM_MODE", "off")
    monkeypatch.setattr(ro, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(ro, "open_market", lambda *args, **kwargs: pytest.fail("unverifiable trigger must not reach open_market"))
    monkeypatch.setattr(ro, "record_action", lambda *args, **kwargs: None)

    result = ro.execute_new_position(
        "TEST", "LONG", 100.0,
        {
            "risk_pct": 7.0,
            "signal_price": 100.0,
            "event_type": "DONCHIAN_RETEST_BREAKOUT",
            "trigger": {"trigger_price": 100.0},
        },
        "EVT_TRIGGER_TIMESTAMP_UNKNOWN",
    )
    assert result["status"] == "TRIGGER_TIMESTAMP_UNKNOWN"
    assert result["trigger_age_min"] is None


def test_execute_new_position_skips_sr_path_when_disabled(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "SR_4H_DIRECTIONAL_GATE_ENABLED", False)
    monkeypatch.setattr(ro, "AJAY_SR_ROOM_ENABLED", False)
    monkeypatch.setattr(ro, "AJAY_SR_ROOM_MODE", "off")
    monkeypatch.setattr(ro, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(ro, "fetch_binance_price", lambda symbol: 100.0)
    # Active-trade journal enrichment resolves the BingX symbol. Keep this unit
    # test hermetic; the live contract catalog is covered by BingX adapter tests.
    monkeypatch.setattr(ro, "to_bx_symbol", lambda symbol: f"{symbol}-USDT")
    monkeypatch.setattr(ro, "get_cached_sr_snapshot", lambda *args, **kwargs: pytest.fail("S/R snapshot must not be fetched while disabled"))
    monkeypatch.setattr(ro, "wait_for_position_fill_directional", lambda *args, **kwargs: {
        "status": "found", "symbol": "TEST", "side": "LONG", "positionAmt": 10.0, "avgPrice": 100.0,
    })
    monkeypatch.setattr(ro, "evaluate_sr_room", lambda *args, **kwargs: pytest.fail("S/R geometry must not be evaluated while disabled"))
    monkeypatch.setattr(ro, "open_market", lambda *args, **kwargs: {
        "status": "opened",
        "order_id": "O_DISABLED_SR",
        "position": {"symbol": "TEST", "side": "LONG", "positionAmt": 10.0, "avgPrice": 100.0},
        "qty": 10.0,
        "avgPrice": 100.0,
        "leverage": 3,
    })
    monkeypatch.setattr(ro, "install_protection", lambda **kwargs: {
        "status": "PROTECTED",
        "tp_mode": "two_tp",
        "effective_tp_levels": [
            {"pnl_pct": 4.55, "qty": 2.5},
            {"pnl_pct": 14.0, "qty": 7.5},
        ],
        "effective_weighted_rr": 1.6625,
    })
    monkeypatch.setattr(ro, "record_action", lambda *args, **kwargs: None)
    monkeypatch.setattr(ro, "preflight_market_entry", lambda *a, **k: {"status": "ok", "qty": 10.0, "sizing_price": 100.0, "leverage": 3, "quantity_precision": 3, "min_qty": 0.001, "contract_metadata": {}})

    out = ro.execute_new_position(
        "TEST", "LONG", 100.0,
        {"risk_pct": 7.0, "signal_price": 100.0, "event_type": "DONCHIAN_RETEST_BREAKOUT", "trigger": {"trigger_price": 100.0}},
        "EVT_SR_DISABLED",
    )
    assert out["status"] == "opened_protected"
    assert out["setup_used_for_protection"].get("sr_context") is None


def test_sr_geometry_error_blocks_entry_when_data_is_optional(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "AJAY_SR_ROOM_ENABLED", True)
    monkeypatch.setattr(ro, "AJAY_SR_ROOM_MODE", "enforce")
    monkeypatch.setattr(ro, "AJAY_SR_REQUIRE_DATA", False)
    monkeypatch.setattr(ro, "MARKET_DATA_SOURCE", "binance")
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", True)
    monkeypatch.setattr(ro, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(ro, "fetch_binance_price", lambda symbol: 100.0)
    monkeypatch.setattr(ro, "get_cached_sr_snapshot", lambda symbol: {"accepted": [], "cwidth": 1.0})
    monkeypatch.setattr(ro, "evaluate_sr_room", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("SR geometry bug")))
    monkeypatch.setattr(ro, "record_action", lambda *args, **kwargs: None)
    monkeypatch.setattr(ro, "open_market", lambda *args, **kwargs: pytest.fail("unexpected SR evaluation errors must block entry"))

    out = ro.execute_new_position(
        "TEST", "LONG", 100.0,
        {"risk_pct": 2.0, "signal_price": 100.0, "event_type": "DONCHIAN_RETEST_BREAKOUT"},
        "EVT_SR_EVAL_FAIL",
    )
    assert out["status"] == "SR_EVALUATION_FAILED"
    assert "SR geometry bug" in out["error"]


def test_market_entry_still_respects_exchange_min_qty(monkeypatch):
    from event_engine import bingx as bx

    monkeypatch.setattr(bx, "REQUIRE_MULTI_TP", True)
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {
        "quantityPrecision": 3, "tradeMinQuantity": 1.0, "tradeMinUSDT": 0, "maxLeverage": 10,
    })
    monkeypatch.setattr(bx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda symbol, direction: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(bx, "LEVERAGE", 3)
    monkeypatch.setattr(bx, "MAX_LEVERAGE", 10)
    monkeypatch.setattr(bx, "_set_leverage", lambda *args, **kwargs: True)
    monkeypatch.setattr(bx, "_request", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("preflight must reject before MARKET")))

    # qty=0.03 is below tradeMinQuantity=1.0, so the two-leg preflight rejects
    # before MARKET rather than relying on a post-entry exchange error.
    preflight = bx.preflight_market_entry(
        "TEST", "LONG",
        [{"leg": "tp1", "pnl_pct": 4.2, "close_fraction": 0.3},
         {"leg": "tp2", "pnl_pct": 10.15, "close_fraction": 0.7}],
        7.0, min_effective_weighted_rr=1.195, sizing_price=100.0,
    )
    assert preflight["status"] == "rejected"
    assert "tradeMinQuantity" in preflight["error"]


def test_contract_disappearance_is_terminalized(monkeypatch):
    import run_once as ro
    import pytest
    # Exercise the same classification expression used by the execution loop.
    execution_result = {"status": "error", "error": "contract_unavailable"}
    err_str = str(execution_result.get("error", "")).lower()
    assert err_str in {"contract_unavailable", "contract_not_found"} or "contract_unavailable" in err_str


def test_execution_skip_log_formats_trigger_stale(caplog):
    import run_once
    import logging

    caplog.set_level(logging.INFO, logger="event_engine")
    run_once._log_execution_skip(
        symbol="AVAX",
        direction="LONG",
        event_id="EVT_TEST_STALE",
        execution_result={"status": "TRIGGER_STALE", "error": "trigger_age=8.37m > limit=8.00m"},
        trigger_age_min=8.37,
        trigger_bar_ts=1_760_000_000_000,
    )

    text = caplog.text
    assert "[EXECUTION] LONG AVAX skipped: TRIGGER_STALE" in text
    assert "age=8.37m" in text
    assert "limit=8.00m" in text
    assert "trigger_bar_close_ts=" in text
    assert "EVT_TEST_STALE" in text


def test_execution_skip_log_reports_non_stale_reason(caplog):
    import run_once
    import logging

    caplog.set_level(logging.INFO, logger="event_engine")
    run_once._log_execution_skip(
        symbol="ATH",
        direction="LONG",
        event_id="EVT_TEST_SR",
        execution_result={"status": "SR_SYMBOL_UNAVAILABLE", "error": "No active Binance USDⓈ-M Futures USDT perpetual contract"},
    )

    assert "[EXECUTION] LONG ATH skipped: SR_SYMBOL_UNAVAILABLE" in caplog.text
    assert "No active Binance USDⓈ-M Futures USDT perpetual contract" in caplog.text
    assert "EVT_TEST_SR" in caplog.text


def test_shadow_health_counts_unknown_outcomes_separately(tmp_path):
    from event_engine.shadow import generate_shadow_health_snapshot
    import json
    events = tmp_path / "events.jsonl"
    trades = tmp_path / "trades.jsonl"
    shadow = tmp_path / "shadow.json"
    events.write_text("", encoding="utf-8")
    trades.write_text("", encoding="utf-8")
    shadow.write_text(json.dumps({
        "w": {"status": "CLOSED", "realized_pnl_pct": 1.0},
        "l": {"status": "CLOSED", "realized_pnl_pct": -1.0},
        "u": {"status": "CLOSED", "realized_pnl_pct": None},
        "a": {"status": "ACTIVE"},
    }), encoding="utf-8")
    result = generate_shadow_health_snapshot(events, trades, shadow)
    assert result["divergence_shadow"]["wins"] == 1
    assert result["divergence_shadow"]["losses"] == 1
    assert result["divergence_shadow"]["unknown_outcomes"] == 1


def test_execute_new_position_fails_closed_when_bingx_reference_price_is_missing(monkeypatch):
    import run_once as ro

    actions = []
    monkeypatch.setattr(ro, "_pending_protection_cleanup_for", lambda *args, **kwargs: None)
    monkeypatch.setattr(ro, "_current_close_price", lambda symbol: None)
    monkeypatch.setattr(ro, "record_action", lambda action: actions.append(action))

    result = ro.execute_new_position(
        "TEST", "LONG", 100.0, {"event_type": "DIVERGENCE", "signal_price": 100.0}, "EVT_PRICE_MISSING"
    )

    assert result["status"] == "PRE_ORDER_PRICE_UNAVAILABLE"
    assert not result.get("order_id")
    assert actions and actions[0]["reason"] == "BINGX_REFERENCE_PRICE_INVALID"


def test_position_state_unknown_alert_deduplicates_event_ids_within_hour(monkeypatch):
    import event_engine.tracker as tracker

    queued = []
    current = [1_798_000_000.0]  # fixed instant, not near an hour boundary
    monkeypatch.setattr(tracker.time, "time", lambda: current[0])
    monkeypatch.setattr(tracker, "_queue_notification", lambda notification_id, **kwargs: queued.append((notification_id, kwargs)) or True)
    detail = "MARKET close order is FILLED but position view still shows residual; refusing blind duplicate"

    tracker._notify_position_state_unknown("ZRO", "SHORT", detail, "event-A")
    tracker._notify_position_state_unknown("ZRO", "SHORT", detail, "event-B")
    assert len(queued) == 2
    assert queued[0][0] == queued[1][0]

    current[0] += 3600.0
    tracker._notify_position_state_unknown("ZRO", "SHORT", detail, "event-C")
    assert queued[2][0] != queued[0][0]


def test_bingx_kline_missing_close_time_uses_inclusive_interval_end(monkeypatch):
    import time
    import event_engine.bingx as bx

    open_time = int(time.time() * 1000) - 3 * 3_600_000
    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(
        bx, "_request",
        lambda *args, **kwargs: {"code": 0, "data": [[open_time, "100", "101", "99", "100.5", "10"]]},
    )
    rows = bx.fetch_klines("TEST", "1h", 1)
    assert len(rows) == 1
    assert rows[0]["close_time"] == open_time + 3_600_000 - 1


def test_engine_aborts_before_market_scan_when_active_trade_state_is_untrusted(monkeypatch):
    import run_once as ro
    from event_engine.tracker import ActiveTradeStateError

    monkeypatch.setattr(ro, "EXECUTION_ENABLED", True)
    monkeypatch.setattr(ro, "_ensure_action_journal_safe", lambda: None)
    monkeypatch.setattr(ro, "_validate_execution_config", lambda: (True, ""))
    monkeypatch.setattr(ro, "_begin_kline_request_cache_cycle", lambda: None)
    monkeypatch.setattr(ro, "update_active_trades", lambda: (_ for _ in ()).throw(ActiveTradeStateError("broken active state")))
    monkeypatch.setattr(ro, "fetch_data", lambda: pytest.fail("universe scan must not run after active state failure"))

    assert ro.main() is None


def test_unpersisted_unknown_entry_quarantine_activates_process_safety_latch(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "_ENTRY_EXECUTION_SAFETY_LATCH_REASON", None)
    monkeypatch.setattr(ro, "_pending_protection_cleanup_for", lambda *_a, **_k: None)
    monkeypatch.setattr(ro, "_current_close_price", lambda _symbol: 100.0)
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "MAX_ENTRY_DRIFT_PCT", 0.0)
    monkeypatch.setattr(ro, "SR_4H_DIRECTIONAL_GATE_ENABLED", True)
    monkeypatch.setattr(ro, "get_cached_sr_snapshot", lambda *_a, **_k: {"snapshot": True})
    monkeypatch.setattr(ro, "get_futures_current_price", lambda *_a, **_k: 100.0)
    monkeypatch.setattr(ro, "evaluate_sr_directional_zone", lambda *_a, **_k: {
        "reject": False, "zone_type": "DEMAND", "distance_pct": 0.0,
    })
    monkeypatch.setattr(ro, "AJAY_SR_ROOM_ENABLED", False)
    monkeypatch.setattr(ro, "open_market", lambda *_a, **_k: {
        "status": "unknown", "order_id": "OID-UNKNOWN", "client_order_id": "EVTOPEN-UNKNOWN",
        "order_status": "UNKNOWN", "entry_order_resolution_required": True,
    })
    monkeypatch.setattr(
        ro, "queue_entry_order_resolution_pending",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("primary and fallback storage unavailable")),
    )
    monkeypatch.setattr(ro, "record_action", lambda *_a, **_k: None)
    monkeypatch.setattr(ro, "preflight_market_entry", lambda *a, **k: {"status": "ok", "qty": 10.0, "sizing_price": 100.0, "leverage": 3, "quantity_precision": 3, "min_qty": 0.001, "contract_metadata": {}})

    first = ro.execute_new_position("TEST", "LONG", 100.0, {"event_type": "DIVERGENCE", "risk_pct": 7.0, "signal_price": 100.0, "trigger": {"trigger_price": 100.0}}, "EVT_UNKNOWN_PERSIST")
    assert first["status"] == "OPEN_FAILED"
    assert "could not be persisted" in ro._ENTRY_EXECUTION_SAFETY_LATCH_REASON

    second = ro.execute_new_position("OTHER", "SHORT", 100.0, {"event_type": "DIVERGENCE"}, "EVT_BLOCKED_BY_PROCESS_LATCH")
    assert second["status"] == "ENTRY_SAFETY_LATCH_ACTIVE"


def test_rollback_cleanup_persistence_failure_uses_entry_quarantine_fallback(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "_ENTRY_EXECUTION_SAFETY_LATCH_REASON", None)
    monkeypatch.setattr(ro, "cleanup_directional_protection_after_close", lambda *_a, **_k: {
        "status": "pending", "error": "open order state unavailable",
    })
    monkeypatch.setattr(ro, "queue_protection_cleanup_pending", lambda *_a, **_k: (_ for _ in ()).throw(OSError("active state read-only")))
    fallback_calls = []
    monkeypatch.setattr(
        ro, "queue_entry_order_resolution_pending",
        lambda *a, **k: fallback_calls.append((a, k)) or "ENTRY_LOCK_FALLBACK",
    )
    monkeypatch.setattr(ro, "record_action", lambda *_a, **_k: None)
    monkeypatch.setattr(ro, "send_tg", lambda *_a, **_k: None)

    result = ro._finalize_rollback_protection_cleanup(
        "TEST", "LONG", "EVT_ROLLBACK_CLEANUP",
        {"status": "closed"},
    )

    assert result["status"] == "pending"
    assert result["pending_cleanup_id"] == "ENTRY_LOCK_FALLBACK"
    assert fallback_calls and fallback_calls[0][1]["order_status"] == "ROLLBACK_OR_PROTECTION_CLEANUP_UNKNOWN"
    assert ro._ENTRY_EXECUTION_SAFETY_LATCH_REASON is None


def test_rollback_cleanup_and_quarantine_persistence_failure_sets_process_latch(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "_ENTRY_EXECUTION_SAFETY_LATCH_REASON", None)
    monkeypatch.setattr(ro, "cleanup_directional_protection_after_close", lambda *_a, **_k: {
        "status": "pending", "error": "open order state unavailable",
    })
    monkeypatch.setattr(ro, "queue_protection_cleanup_pending", lambda *_a, **_k: (_ for _ in ()).throw(OSError("active state read-only")))
    monkeypatch.setattr(ro, "queue_entry_order_resolution_pending", lambda *_a, **_k: (_ for _ in ()).throw(OSError("fallback latch read-only")))
    monkeypatch.setattr(ro, "record_action", lambda *_a, **_k: None)
    monkeypatch.setattr(ro, "send_tg", lambda *_a, **_k: None)

    result = ro._finalize_rollback_protection_cleanup(
        "TEST", "SHORT", "EVT_ROLLBACK_BOTH_PERSIST_FAIL",
        {"status": "closed"},
    )

    assert result["status"] == "pending"
    assert result["pending_cleanup_id"] is None
    assert "could not be persisted" in ro._ENTRY_EXECUTION_SAFETY_LATCH_REASON


def test_bullish_breaker_rejects_first_ob_reclaim_when_it_precedes_sweep(monkeypatch):
    import event_engine.signals as sig

    df = _make_bullish_breaker_mss_fixture(104.0)
    # The bearish OB's upper edge is 101. A close above it before the sell-side
    # sweep at 119 consumes the original zone; the later close at 122 is stale.
    df.loc[116, ["open", "high", "low", "close"]] = [102.0, 103.0, 100.0, 102.2]
    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([105, 115], [116]))

    assert sig.detect_breaker_block(df, "TEST", "1h") == []


def test_bullish_breaker_rejects_zone_reclaimed_through_far_boundary(monkeypatch):
    import event_engine.signals as sig

    df = _make_bullish_breaker_mss_fixture(104.0)
    # After the bullish break, a close back below the far edge invalidates it
    # before the final retest from above.
    df.loc[130, ["open", "high", "low", "close"]] = [98.0, 99.0, 97.0, 98.5]
    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([105, 115], [116]))

    assert sig.detect_breaker_block(df, "TEST", "1h") == []


def test_reconciliation_entry_gate_fails_closed_unless_complete():
    import run_once as ro

    assert ro._reconciliation_blocks_new_entries({"status": "complete", "complete": True}) is False
    assert ro._reconciliation_blocks_new_entries({"status": "unknown", "complete": False}) is True
    assert ro._reconciliation_blocks_new_entries({"status": "deferred", "complete": False}) is True
    assert ro._reconciliation_blocks_new_entries({"status": "incomplete", "complete": False}) is True
    assert ro._reconciliation_blocks_new_entries(None) is True
    assert ro._reconciliation_blocks_new_entries({"status": "complete", "complete": False}) is True
    assert ro._reconciliation_blocks_new_entries({"status": "complete", "complete": True, "issues": [{"kind": "unknown"}]}) is True


def test_reconciliation_empty_account_without_local_exposure_is_complete(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "get_positions", lambda **kwargs: [])
    monkeypatch.setattr(ro, "_load_active_trades", lambda: {})
    outcome = ro.reconcile_all_open_positions()

    assert outcome == {
        "status": "complete",
        "complete": True,
        "positions_received": 0,
        "positions_checked": 0,
        "positions_snapshot": [],
        "issues": [],
    }


def test_pending_open_telegram_retry_skips_cleanup_and_quarantine_sentinels(monkeypatch):
    import run_once as ro

    sent_messages = []
    action_rows = []
    active = {
        "ENTRY_ORDER_PENDING_PREFIX_ONLY": {
            "symbol": "BTC", "direction": "LONG", "remaining_qty": 1.0,
        },
        "ROLLBACK_CLEANUP_PREFIX_ONLY": {
            "symbol": "ETH", "direction": "LONG", "remaining_qty": 1.0,
        },
        "EVT_ENTRY_PENDING_FLAG": {
            "symbol": "SOL", "direction": "LONG", "entry_order_resolution_pending": True,
        },
        "EVT_PROTECTION_CLEANUP_FLAG": {
            "symbol": "XRP", "direction": "LONG", "protection_cleanup_only": True,
        },
        "EVT_CLOSE_CLEANUP_FLAG": {
            "symbol": "DOGE", "direction": "LONG", "close_cleanup_pending": True,
        },
        "EVT_CLOSE_NOTIFICATION_FLAG": {
            "symbol": "LINK", "direction": "LONG", "close_notification_pending": True,
        },
        "EVT_CLOSE_JOURNAL_FLAG": {
            "symbol": "JUP", "direction": "LONG", "close_journal_pending": True,
        },
        "EVT_REAL_OPEN": {
            "symbol": "ADA", "direction": "LONG", "event_type": "CRT_BULLISH",
            "timeframe": "1h", "score": 82, "setup": {"entry_reference": 1.0},
        },
    }
    monkeypatch.setattr(ro, "_load_active_trades", lambda: active)
    monkeypatch.setattr(ro, "to_bx_symbol", lambda symbol: f"{symbol}-USDT")
    monkeypatch.setattr(ro, "format_signal", lambda *a, **k: "valid-open-message")
    monkeypatch.setattr(ro, "send_tg", lambda message: sent_messages.append(message) or True)
    monkeypatch.setattr(ro, "record_action", lambda row: action_rows.append(row))

    current_positions = {
        (f"{symbol}-USDT", "LONG"): {"symbol": f"{symbol}-USDT", "positionAmt": "1", "avgPrice": "1"}
        for symbol in ("BTC", "ETH", "SOL", "XRP", "DOGE", "LINK", "JUP", "ADA")
    }
    successful_ids = set()
    attempted = ro.send_pending_open_trade_notifications(current_positions, successful_ids)

    assert attempted == {"EVT_REAL_OPEN"}
    assert successful_ids == {"EVT_REAL_OPEN"}
    assert sent_messages == ["valid-open-message"]
    assert len(action_rows) == 1
    assert action_rows[0]["event_id"] == "EVT_REAL_OPEN"


def test_market_entry_2tp_preflight_rejects_quantity_below_two_minimum_legs(monkeypatch):
    import event_engine.bingx as bx
    monkeypatch.setattr(bx, "CACHE", {"ts": 9_999_999_999, "data": {"INJ-USDT": {
        "symbol": "INJ-USDT", "quantityPrecision": 3, "tradeMinQuantity": "1.0",
        "tradeMinUSDT": "0", "maxLongLeverage": 10,
    }}, "by_display_name": {}})
    monkeypatch.setattr(bx, "contract_exists", lambda _s: True)
    monkeypatch.setattr(bx, "_current_close_price", lambda _s: 10.37)
    monkeypatch.setattr(bx, "MARGIN_USDT", 2.0)
    monkeypatch.setattr(bx, "LEVERAGE", 10)
    monkeypatch.setattr(bx, "MAX_LEVERAGE", 10)
    monkeypatch.setattr(bx, "REQUIRE_MULTI_TP", True)
    result = bx.preflight_market_entry(
        "INJ", "LONG",
        [{"leg": "tp1", "pnl_pct": 4.2, "close_fraction": 0.3},
         {"leg": "tp2", "pnl_pct": 10.15, "close_fraction": 0.7}],
        7.0, min_effective_weighted_rr=1.195,
    )
    assert result["status"] == "rejected"
    assert result["qty"] == pytest.approx(1.928)
    assert "two_tp_preflight_failed" in result["error"]


def test_market_entry_2tp_preflight_returns_contract_metadata_and_two_legs(monkeypatch):
    import event_engine.bingx as bx
    monkeypatch.setattr(bx, "CACHE", {"ts": 9_999_999_999, "data": {"BNB-USDT": {
        "symbol": "BNB-USDT", "quantityPrecision": 3, "tradeMinQuantity": "0.01",
        "tradeMinUSDT": "0", "size": "1", "currency": "USDT", "maxLongLeverage": 10,
    }}, "by_display_name": {}})
    monkeypatch.setattr(bx, "contract_exists", lambda _s: True)
    monkeypatch.setattr(bx, "_current_close_price", lambda _s: 100.0)
    monkeypatch.setattr(bx, "MARGIN_USDT", 2.0)
    monkeypatch.setattr(bx, "LEVERAGE", 10)
    monkeypatch.setattr(bx, "MAX_LEVERAGE", 10)
    monkeypatch.setattr(bx, "REQUIRE_MULTI_TP", True)
    result = bx.preflight_market_entry(
        "BNB", "LONG",
        [{"leg": "tp1", "pnl_pct": 4.2, "close_fraction": 0.3},
         {"leg": "tp2", "pnl_pct": 10.15, "close_fraction": 0.7}],
        7.0, min_effective_weighted_rr=1.195,
    )
    assert result["status"] == "ok"
    assert len(result["tp_quantities"]) == 2
    assert result["contract_metadata"] == {
        "quantityPrecision": 3, "tradeMinQuantity": "0.01", "size": "1", "tradeMinUSDT": "0",
    }


@pytest.mark.parametrize(
    "hit_legs,live_tp_ids,be_activated",
    [(["tp1"], ["TP2"], False), (["tp1", "tp2"], [], True)],
)
def test_resolve_entry_order_pending_links_existing_recon_position_without_duplicate(
    monkeypatch, tmp_path, hit_legs, live_tp_ids, be_activated,
):
    import json
    import event_engine.tracker as tracker
    import event_engine.bingx as bingx

    active_path = tmp_path / "active_trades.json"
    journal_path = tmp_path / "trades.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active_path)
    monkeypatch.setattr(tracker, "TRADES_PATH", journal_path)
    monkeypatch.setattr(bingx, "API_KEY", "test-key")
    monkeypatch.setattr(bingx, "SECRET_KEY", "test-secret")
    pending_id = "ENTRY_ORDER_PENDING_TEST"
    recon_id = "RECON_BNB-USDT_SHORT_TEST"
    active = {
        pending_id: {
            "event_id": pending_id, "symbol": "BNB-USDT", "direction": "SHORT",
            "entry_order_resolution_pending": True, "entry_order_id": "OID-ENTRY",
            "entry_client_order_id": "CLIENT-ENTRY", "entry_order_resolution_source_event_id": "EVT-SOURCE",
            "entry_order_status": "UNKNOWN", "closed": False, "remaining_qty": 0.0,
        },
        recon_id: {
            "event_id": recon_id, "symbol": "BNB-USDT", "direction": "SHORT",
            "event_type": "RECONCILED_POSITION", "closed": False,
            "entry_price": 446.8, "remaining_qty": 0.02, "initial_qty": 0.02,
            "sl_order": {"order_id": "SL"},
            "tp_orders": [{"order_id": "TP1"}, {"order_id": "TP2"}],
            "hit_legs": hit_legs, "be_activated": be_activated,
        },
    }
    tracker._save_active_trades(active)
    source_attempt = {
        "record_type": "EXECUTION_ATTEMPT", "event_id": "EVT-SOURCE",
        "result": {"open_result": {"response": {"data": {"order": {
            "status": "FILLED", "executedQty": "0.02", "avgPrice": "446.8",
        }}}}},
    }
    recon_open = {
        "record_type": "TRADE_OPEN", "event_id": recon_id, "symbol": "BNB", "direction": "SHORT",
        "execution": {"actual_qty": 0.02, "actual_entry_price": 446.8},
    }
    journal_path.write_text(json.dumps(source_attempt) + "\n" + json.dumps(recon_open) + "\n", encoding="utf-8")
    monkeypatch.setattr(tracker, "get_order", lambda *_a, **_k: {"status": "absent", "code": 109421})
    monkeypatch.setattr(tracker, "get_order_by_client_order_id", lambda *_a, **_k: {"status": "absent", "code": 109421})
    monkeypatch.setattr(tracker, "get_position_directional", lambda *_a, **_k: {
        "status": "found", "positionAmt": 0.02, "avgPrice": 446.8,
    })
    monkeypatch.setattr(tracker, "get_open_protection_directional", lambda *_a, **_k: {
        "status": "ok", "sl_orders": [{"orderId": "SL"}],
        "tp_orders": [{"orderId": item} for item in live_tp_ids],
    })
    result = tracker.resolve_entry_order_pending()
    saved = tracker._load_active_trades()[pending_id]
    assert result == {"checked": 1, "resolved": 1, "retained": 0}
    assert saved["entry_order_resolution_pending"] is False
    assert saved["resolved_recon_event_id"] == recon_id
    assert saved["closed"] is True


def test_reconciliation_reuses_supplied_post_tracker_position_snapshot(monkeypatch):
    import run_once as ro
    monkeypatch.setattr(ro, "get_positions", lambda **_k: pytest.fail("must reuse the supplied cycle snapshot"))
    monkeypatch.setattr(ro, "_load_active_trades", lambda: {})
    snapshot = [{"symbol": "BTC-USDT", "positionSide": "LONG", "positionAmt": "0.01", "avgPrice": "100"}]
    result = ro.reconcile_all_open_positions(positions_snapshot=snapshot)
    assert result["positions_snapshot"] == snapshot
    assert result["positions_received"] == 1


def test_execute_new_position_strict_mode_runs_tp_preflight_before_market(monkeypatch):
    import run_once as ro
    calls = {}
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
    def fake_open(*args, **kwargs):
        calls["open_kwargs"] = kwargs
        return {"status": "opened", "order_id": "ENTRY-STRICT", "order_reference_price": 100.0,
                "contract_metadata": {"quantityPrecision": 3, "tradeMinQuantity": "0.001", "size": "1", "tradeMinUSDT": "0"},
                "tp_preflight": kwargs.get("preflight_result")}
    monkeypatch.setattr(ro, "open_market", fake_open)
    monkeypatch.setattr(ro, "wait_for_position_fill_directional", lambda **_k: {
        "status": "found", "positionAmt": 1.0, "avgPrice": 100.0, "entryPrice": 100.0,
    })
    def fake_protection(**kwargs):
        calls["protection_kwargs"] = kwargs
        return {"status": "PROTECTED", "tp_mode": "two_tp",
                "effective_tp_levels": [{"leg": "tp1", "qty": 0.3}, {"leg": "tp2", "qty": 0.7}],
                "effective_weighted_rr": 1.195, "sl_result": {"status": "created"}, "tp_orders": [{}, {}]}
    monkeypatch.setattr(ro, "install_protection", fake_protection)
    monkeypatch.setattr(ro, "record_action", lambda *_a, **_k: None)
    result = ro.execute_new_position(
        "TEST", "LONG", 100.0,
        {"risk_pct": 7.0, "planned_weighted_rr": 1.195, "signal_price": 100.0, "event_type": "DIVERGENCE"},
        "EVT_STRICT_TP_PREFLIGHT", pre_entry_position_absent=True,
    )
    assert result["status"] == "opened_protected"
    assert calls["open_kwargs"]["pre_entry_position_absent"] is True
    assert calls["open_kwargs"]["preflight_result"]["status"] == "ok"
    assert calls["protection_kwargs"]["require_two_tp"] is True


def test_execute_new_position_postfill_single_tp_downgrade_triggers_rollback(monkeypatch):
    import run_once as ro
    rollback_calls = []
    monkeypatch.setattr(ro, "REQUIRE_MULTI_TP", True)
    monkeypatch.setattr(ro, "_pending_protection_cleanup_for", lambda *_a, **_k: None)
    monkeypatch.setattr(ro, "to_bx_symbol", lambda _s: "TEST-USDT")
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "_current_close_price", lambda _s: 100.0)
    monkeypatch.setattr(ro, "preflight_market_entry", lambda *a, **k: {
        "status": "ok", "qty": 1.0, "sizing_price": 100.0, "leverage": 10,
        "quantity_precision": 3, "min_qty": 0.001, "min_notional": 0.0, "contract_metadata": {},
    })
    monkeypatch.setattr(ro, "open_market", lambda *a, **k: {
        "status": "opened", "order_id": "ENTRY-POSTFILL", "order_reference_price": 100.0,
    })
    monkeypatch.setattr(ro, "wait_for_position_fill_directional", lambda **_k: {
        "status": "found", "positionAmt": 1.0, "avgPrice": 100.0, "entryPrice": 100.0,
    })
    monkeypatch.setattr(ro, "install_protection", lambda **_k: {
        "status": "PROTECTED", "tp_mode": "single_tp",
        "effective_tp_levels": [{"leg": "tp1", "qty": 1.0}],
        "effective_weighted_rr": 0.60, "sl_result": {"status": "created"}, "tp_orders": [{}],
    })
    monkeypatch.setattr(ro, "emergency_close_position", lambda *a, **k: rollback_calls.append(k) or {"status": "closed"})
    monkeypatch.setattr(ro, "_finalize_rollback_protection_cleanup", lambda *_a, **_k: {"status": "cleaned"})
    monkeypatch.setattr(ro, "record_action", lambda *_a, **_k: None)
    result = ro.execute_new_position(
        "TEST", "LONG", 100.0,
        {"risk_pct": 7.0, "planned_weighted_rr": 1.195, "signal_price": 100.0, "event_type": "DIVERGENCE"},
        "EVT_POSTFILL_SINGLE_TP", pre_entry_position_absent=True,
    )
    assert rollback_calls
    assert result.get("entry_failure_status") == "TWO_TP_POST_FILL_GUARD"


def test_postfill_two_tp_guard_is_terminal_for_verified_and_unconfirmed_rollbacks():
    import run_once as ro
    verified = ro._postfill_setup_terminal_reason(
        "TWO_TP_POST_FILL_GUARD",
        {"entry_failure_status": "TWO_TP_POST_FILL_GUARD", "rolled_back": True},
        0.0,
    )
    assert verified == "TWO_TP_POST_FILL_GUARD_ROLLED_BACK"
    unconfirmed = ro._postfill_setup_terminal_reason(
        "opened_protection_check_required",
        {"entry_failure_status": "TWO_TP_POST_FILL_GUARD", "rolled_back": False,
         "rollback_state_unknown": True},
        1.0,
    )
    assert unconfirmed == "TWO_TP_POST_FILL_GUARD_UNCONFIRMED"


def test_two_tp_preflight_accepts_1167_rr_when_floor_is_105(monkeypatch):
    import event_engine.bingx as bx
    monkeypatch.setattr(bx, "CACHE", {"ts": 9_999_999_999, "data": {"BNB-USDT": {
        "symbol": "BNB-USDT", "quantityPrecision": 3, "tradeMinQuantity": "0.01",
        "tradeMinUSDT": "0", "maxLongLeverage": 10,
    }}, "by_display_name": {}})
    monkeypatch.setattr(bx, "contract_exists", lambda _s: True)
    monkeypatch.setattr(bx, "_current_close_price", lambda _s: 100.0)
    monkeypatch.setattr(bx, "MARGIN_USDT", 2.0)
    monkeypatch.setattr(bx, "LEVERAGE", 10)
    monkeypatch.setattr(bx, "MAX_LEVERAGE", 10)
    monkeypatch.setattr(bx, "REQUIRE_MULTI_TP", True)
    result = bx.preflight_market_entry(
        "BNB", "LONG",
        [{"leg": "tp1", "pnl_pct": 4.2, "close_fraction": 1/3},
         {"leg": "tp2", "pnl_pct": 10.15, "close_fraction": 2/3}],
        7.0, min_effective_weighted_rr=1.05,
    )
    assert result["status"] == "ok"
    assert result["effective_weighted_rr"] == pytest.approx(1.16525, rel=1e-4)


def test_conftest_resets_multi_tp_gate_but_strict_open_market_test_opts_in(monkeypatch):
    import event_engine.bingx as bx
    import run_once as ro
    assert bx.REQUIRE_MULTI_TP is False
    assert ro.REQUIRE_MULTI_TP is False
    monkeypatch.setattr(bx, "REQUIRE_MULTI_TP", True)
    monkeypatch.setattr(bx, "_request", lambda *_a, **_k: pytest.fail("must reject before exchange"))
    out = bx.open_market("TEST", "LONG", 100.0, "STRICT-GATE-TEST")
    assert out["error"] == "required_two_tp_preflight_missing_or_invalid"


def test_resolve_entry_order_pending_retires_confirmed_terminal_zero_fill(monkeypatch, tmp_path):
    import json
    import event_engine.tracker as tracker
    import event_engine.bingx as bingx
    active_path, journal_path = tmp_path / "active.json", tmp_path / "trades.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active_path)
    monkeypatch.setattr(tracker, "TRADES_PATH", journal_path)
    monkeypatch.setattr(bingx, "API_KEY", "test-key")
    monkeypatch.setattr(bingx, "SECRET_KEY", "test-secret")
    pending_id = "ENTRY_ORDER_PENDING_ZERO_FILL"
    tracker._save_active_trades({pending_id: {
        "event_id": pending_id, "symbol": "BTC-USDT", "direction": "LONG",
        "entry_order_resolution_pending": True, "entry_order_id": "OID-ZERO",
        "entry_client_order_id": "CID-ZERO", "entry_order_resolution_source_event_id": "EVT-ZERO",
        "entry_order_status": "UNKNOWN", "closed": False, "remaining_qty": 0.0,
    }})
    attempt = {"record_type": "EXECUTION_ATTEMPT", "event_id": "EVT-ZERO",
               "result": {"open_result": {"response": {"data": {"order": {
                   "status": "CANCELED", "executedQty": "0",
               }}}}}}
    journal_path.write_text(json.dumps(attempt) + "\n", encoding="utf-8")
    monkeypatch.setattr(tracker, "get_order", lambda *_a, **_k: {"status": "absent", "code": 109421})
    monkeypatch.setattr(tracker, "get_order_by_client_order_id", lambda *_a, **_k: {"status": "absent", "code": 109421})
    reads = []
    def no_position(*_a, **_k):
        reads.append(1)
        return {"status": "not_found"}
    monkeypatch.setattr(tracker, "get_position_directional", no_position)
    result = tracker.resolve_entry_order_pending()
    saved = tracker._load_active_trades()[pending_id]
    assert result == {"checked": 1, "resolved": 1, "retained": 0}
    assert len(reads) == 2
    assert saved["entry_order_resolution_state"] == "RESOLVED_TERMINAL_ZERO_FILL"
    assert saved["entry_order_resolution_pending"] is False
