from __future__ import annotations

import pytest


def _snapshot(*zones, cwidth=0.5, timeframe="4h"):
    accepted = [
        {"price": float(center), "kind": kind, "points": 3, "countpp": i + 1}
        for i, (center, kind) in enumerate(zones)
    ]
    return {
        "source": "binance_usds_m_futures",
        "timeframe": timeframe,
        "interval_ms": 14_400_000,
        "source_symbol": "TESTUSDT",
        "latest_closed_timestamp": 1_800_000_000_000,
        "latest_closed_age_min": 10.0,
        "cwidth": cwidth,
        "zone_scale": 1.0,
        "accepted": accepted,
    }


def test_demand_zone_allows_long_within_three_point_five_percent_without_touch():
    from event_engine.sr_context import evaluate_sr_directional_zone

    out = evaluate_sr_directional_zone(
        _snapshot((97.0, "L")), current_price=100.0, direction="LONG"
    )
    assert out["reject"] is False
    assert out["zone_type"] == "DEMAND"
    assert out["allowed_direction"] == "LONG"
    assert out["distance_pct"] == pytest.approx(2.5)
    assert out["alignment"] == "LONG_IN_DEMAND"


def test_demand_zone_hard_blocks_short_even_when_price_is_within_three_percent():
    from event_engine.sr_context import evaluate_sr_directional_zone

    out = evaluate_sr_directional_zone(
        _snapshot((97.0, "L")), current_price=100.0, direction="SHORT"
    )
    assert out["reject"] is True
    assert out["reject_reason"] == "DIRECTION_CONTRADICTS_CURRENT_ZONE"
    assert out["allowed_direction"] == "LONG"


def test_supply_zone_allows_short_and_hard_blocks_long():
    from event_engine.sr_context import evaluate_sr_directional_zone

    supply = _snapshot((103.0, "H"))
    short = evaluate_sr_directional_zone(supply, current_price=100.0, direction="SHORT")
    long = evaluate_sr_directional_zone(supply, current_price=100.0, direction="LONG")
    assert short["reject"] is False
    assert short["zone_type"] == "SUPPLY"
    assert short["allowed_direction"] == "SHORT"
    assert short["distance_pct"] == pytest.approx(2.5)
    assert long["reject"] is True
    assert long["reject_reason"] == "DIRECTION_CONTRADICTS_CURRENT_ZONE"


def test_exact_three_point_five_percent_distance_is_allowed_but_more_is_rejected():
    from event_engine.sr_context import evaluate_sr_directional_zone

    boundary = evaluate_sr_directional_zone(
        _snapshot((96.0, "L")), current_price=100.0, direction="LONG"
    )
    too_far = evaluate_sr_directional_zone(
        _snapshot((95.99, "L")), current_price=100.0, direction="LONG"
    )
    assert boundary["reject"] is False
    assert boundary["distance_pct"] == pytest.approx(3.5)
    assert too_far["reject"] is True
    assert too_far["reject_reason"] == "NO_DIRECTIONAL_ZONE_WITHIN_DISTANCE"
    assert too_far["distance_pct"] > 3.5


def test_price_inside_demand_or_supply_zone_has_zero_distance():
    from event_engine.sr_context import evaluate_sr_directional_zone

    demand = evaluate_sr_directional_zone(_snapshot((100.0, "L")), current_price=100.0, direction="LONG")
    supply = evaluate_sr_directional_zone(_snapshot((100.0, "H")), current_price=100.0, direction="SHORT")
    assert demand["reject"] is False and demand["distance_pct"] == 0.0
    assert supply["reject"] is False and supply["distance_pct"] == 0.0


def test_broken_demand_or_supply_zone_is_not_used_as_current_zone():
    from event_engine.sr_context import evaluate_sr_directional_zone

    broken_demand = evaluate_sr_directional_zone(
        _snapshot((95.0, "L")), current_price=93.0, direction="LONG"
    )
    broken_supply = evaluate_sr_directional_zone(
        _snapshot((105.0, "H")), current_price=107.0, direction="SHORT"
    )
    assert broken_demand["reject"] is True
    assert broken_demand["reject_reason"] == "NO_VALID_DEMAND_OR_SUPPLY_ZONE"
    assert broken_supply["reject"] is True
    assert broken_supply["reject_reason"] == "NO_VALID_DEMAND_OR_SUPPLY_ZONE"


def test_nearest_zone_selects_direction_and_mixed_type_tie_fails_closed():
    from event_engine.sr_context import evaluate_sr_directional_zone

    closer_supply = evaluate_sr_directional_zone(
        _snapshot((97.0, "L"), (102.5, "H")), current_price=100.0, direction="SHORT"
    )
    tied = evaluate_sr_directional_zone(
        _snapshot((97.0, "L"), (103.0, "H")), current_price=100.0, direction="LONG"
    )
    assert closer_supply["reject"] is False
    assert closer_supply["zone_type"] == "SUPPLY"
    assert tied["reject"] is True
    assert tied["reject_reason"] == "AMBIGUOUS_NEAREST_DEMAND_SUPPLY_ZONE"


def test_directional_gate_rejects_missing_or_non_4h_snapshot():
    from event_engine.sr_context import evaluate_sr_directional_zone

    no_timeframe = evaluate_sr_directional_zone(
        _snapshot((95.0, "L"), timeframe="1h"), current_price=100.0, direction="LONG"
    )
    assert no_timeframe["reject"] is True
    assert no_timeframe["reject_reason"] == "SR_TIMEFRAME_MISMATCH"



def test_get_futures_current_price_uses_same_perpetual_symbol_without_scaling(monkeypatch):
    import event_engine.sr_context as sr

    captured = {}
    monkeypatch.setattr(sr, "fetch_futures_price", lambda symbol: captured.setdefault("symbol", symbol) or 2.9459)
    # setdefault returns the symbol, so use an explicit deterministic stub.
    monkeypatch.setattr(sr, "fetch_futures_price", lambda symbol: captured.update({"symbol": symbol}) or 2.9459)
    out = sr.get_futures_current_price("PIEVERSE", snapshot={"source_symbol": "PIEVERSEUSDT"})
    assert out == pytest.approx(2.9459)
    assert captured["symbol"] == "PIEVERSEUSDT"


def test_execute_new_position_hard_blocks_direction_conflict_before_bingx_order(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "SR_4H_DIRECTIONAL_GATE_ENABLED", True)
    monkeypatch.setattr(ro, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "get_cached_sr_snapshot", lambda symbol: _snapshot((97.0, "L")))
    monkeypatch.setattr(ro, "get_futures_current_price", lambda symbol, snapshot=None: 100.0)
    monkeypatch.setattr(ro, "record_action", lambda *args, **kwargs: None)
    monkeypatch.setattr(ro, "open_market", lambda *args, **kwargs: pytest.fail("opposing entry must not reach BingX"))
    setup = {"signal_price": 100.0, "event_type": "DONCHIAN_RETEST_BREAKOUT"}

    out = ro.execute_new_position("TEST", "SHORT", 100.0, setup, "EVT_4H_WRONG_SIDE")
    assert out["status"] == "SR_4H_DIRECTIONAL_REJECTED"
    assert out["sr_4h"]["allowed_direction"] == "LONG"


def test_execute_new_position_fails_closed_when_4h_futures_data_unavailable(monkeypatch):
    import run_once as ro

    monkeypatch.setattr(ro, "SR_4H_DIRECTIONAL_GATE_ENABLED", True)
    monkeypatch.setattr(ro, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "get_cached_sr_snapshot", lambda symbol: (_ for _ in ()).throw(RuntimeError("Futures data down")))
    monkeypatch.setattr(ro, "record_action", lambda *args, **kwargs: None)
    monkeypatch.setattr(ro, "open_market", lambda *args, **kwargs: pytest.fail("missing 4H context must fail closed"))
    out = ro.execute_new_position("TEST", "LONG", 100.0, {"signal_price": 100.0}, "EVT_4H_NO_DATA")
    assert out["status"] == "SR_DATA_UNAVAILABLE"


def test_execute_new_position_allows_matching_zone_to_reach_bingx_order(monkeypatch):
    import run_once as ro

    calls = {"open": 0}
    monkeypatch.setattr(ro, "SR_4H_DIRECTIONAL_GATE_ENABLED", True)
    monkeypatch.setattr(ro, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(ro, "CROSS_EXCHANGE_PRICE_GUARD_ENABLED", False)
    monkeypatch.setattr(ro, "get_cached_sr_snapshot", lambda symbol: _snapshot((97.0, "L")))
    monkeypatch.setattr(ro, "get_futures_current_price", lambda symbol, snapshot=None: 100.0)
    monkeypatch.setattr(ro, "record_action", lambda *args, **kwargs: None)
    monkeypatch.setattr(ro, "open_market", lambda *args, **kwargs: calls.__setitem__("open", calls["open"] + 1) or {
        "status": "error", "error": "STOP_AFTER_PROOF_GATE_REACHED",
    })
    out = ro.execute_new_position("TEST", "LONG", 100.0, {"signal_price": 100.0}, "EVT_4H_RIGHT_SIDE")
    assert calls["open"] == 1
    assert out["status"] == "OPEN_FAILED"


def test_native_4h_fetch_rejects_gap(monkeypatch):
    import event_engine.sr_context as sr
    monkeypatch.setattr(sr, "SR_MIN_CANDLES", 2)
    rows = [dict(open_time=i*sr.SR_INTERVAL_MS, open=10, high=11, low=9, close=10, volume=1) for i in (1, 3)]
    monkeypatch.setattr(sr, "fetch_futures_klines", lambda *a, **k: rows)
    with pytest.raises(ValueError, match="Incomplete Futures 4H history"):
        sr._fetch_closed_4h_futures("TEST", resolved={"source_symbol":"TESTUSDT"})
