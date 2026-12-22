from __future__ import annotations

import pandas as pd
import pytest


def test_vwap_resets_at_utc_day_boundary():
    from event_engine.signals import add_vwap

    frame = pd.DataFrame({
        "close_time": [
            1_735_689_600_000, 1_735_693_200_000, 1_735_776_000_000,
            1_735_779_600_000,
        ],
        "high": [10.0, 10.0, 100.0, 100.0],
        "low": [10.0, 10.0, 100.0, 100.0],
        "close": [10.0, 10.0, 100.0, 100.0],
        "volume": [1.0, 3.0, 2.0, 2.0],
    })
    out = add_vwap(frame)
    assert out["vwap"].tolist() == pytest.approx([10.0, 10.0, 100.0, 100.0])


def test_vwap_without_timestamps_uses_bounded_rolling_window():
    from event_engine.signals import add_vwap

    frame = pd.DataFrame({
        "high": [10.0] * 25,
        "low": [10.0] * 25,
        "close": [10.0] * 24 + [100.0],
        "volume": [1.0] * 25,
    })
    out = add_vwap(frame)
    assert out["vwap"].iloc[23] == pytest.approx(10.0)
    assert out["vwap"].iloc[24] == pytest.approx((23 * 10.0 + 40.0) / 24.0)


def test_rsi_divergence_receives_indicator_score_bonus():
    import run_once

    event = {
        "direction": "SHORT",
        "event_type": "REGULAR_BEARISH_RSI",
        "event_fact": {"price_delta_atr": 0.0},
    }
    score = run_once.calculate_setup_score(event, None, pd.DataFrame())
    assert score == pytest.approx(65.0)


def test_mitigation_block_does_not_require_a_second_15m_retest():
    import run_once

    event = {
        "event_fact": {"engine": "MITIGATION_BLOCK", "requires_retest": True},
    }
    assert run_once._event_uses_15m_retest(event) is False


def test_market_snapshot_sr_rejections_remain_retryable():
    import run_once

    for reason in (
        "NO_VALID_DEMAND_OR_SUPPLY_ZONE",
        "AMBIGUOUS_NEAREST_DEMAND_SUPPLY_ZONE",
        "NO_DIRECTIONAL_ZONE_WITHIN_DISTANCE",
        "DIRECTION_CONTRADICTS_CURRENT_ZONE",
    ):
        assert run_once._sr_3h_rejection_is_retryable(reason) is True
    assert run_once._sr_3h_rejection_is_retryable("SR_SYMBOL_UNAVAILABLE") is False


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("qty=0.03 below tradeMinQuantity=1.0", "MIN_QTY_NOT_REACHABLE"),
        ("notional=0.3 below tradeMinUSDT=5", "MIN_NOTIONAL_NOT_REACHABLE"),
        ("contract_unavailable", None),
    ],
)
def test_bingx_preflight_error_text_is_classified(error, expected):
    import run_once

    assert run_once._preflight_minimum_terminal_reason(error) == expected
