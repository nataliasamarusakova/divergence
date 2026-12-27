import pandas as pd
import pytest
import run_once as ro
import event_engine.bingx as bx


def contract(monkeypatch, minimum="0.001"):
    monkeypatch.setattr(bx, "get_contract", lambda s: dict(quantityPrecision=3, tradeMinQuantity=minimum))
    monkeypatch.setattr(bx, "contract_exists", lambda s: True)
    monkeypatch.setattr(bx, "to_bx_symbol", lambda s: "TEST-USDT")
    monkeypatch.setattr(bx, "MARGIN_USDT", 10.)
    monkeypatch.setattr(bx, "LEVERAGE", 10)
    monkeypatch.setattr(bx, "MAX_LEVERAGE", 10)
    monkeypatch.setattr(bx, "REQUIRE_MULTI_TP", True)


@pytest.mark.parametrize("direction,sign", [("LONG", 1), ("SHORT", -1)])
@pytest.mark.parametrize("event", ["REGULAR", "SHORT_SQUEEZE", "LONG_SQUEEZE", "VOLATILITY_SQUEEZE_RELEASE"])
def test_profile(monkeypatch, direction, sign, event):
    contract(monkeypatch)
    df = pd.DataFrame(dict(high=101., low=99., close=100.), index=range(30))
    setup = ro.build_event_setup(dict(direction=direction, event_type=event), df, 100.)
    assert setup["target_price"] == pytest.approx(100 + sign*6)
    assert setup["invalidation_price"] == pytest.approx(100 - sign*7)
    risk, levels = ro.build_tp_levels(setup, direction, event)
    result = bx.preflight_market_entry("TEST", direction, levels, risk, sizing_price=100.)
    assert result["status"] == "ok"
    assert result["tp_quantities"] == pytest.approx([0.3, 0.7])
    assert result["effective_weighted_rr"] == pytest.approx(5.25/7)
    assert result["minimum_effective_weighted_rr"] == pytest.approx(.74)
    assert bx.preflight_market_entry("TEST", direction, levels, risk, sizing_price=100.,
        min_effective_weighted_rr=.85)["status"] == "rejected"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0., -1.])
def test_bad_prices(monkeypatch, bad):
    contract(monkeypatch)
    with pytest.raises(ValueError):
        ro.build_tp_levels(dict(entry_reference=100, invalidation_price=bad), "LONG")
    levels = [dict(pnl_pct=bad, close_fraction=.3), dict(pnl_pct=6., close_fraction=.7)]
    assert bx.preflight_market_entry("TEST", "LONG", levels, 7, sizing_price=100)["status"] == "rejected"


@pytest.mark.parametrize("minimum,price", [("nan",100), ("0.01","invalid"), ("inf",100)])
def test_bad_contract(monkeypatch, minimum, price):
    contract(monkeypatch, minimum)
    levels = [dict(pnl_pct=2., close_fraction=.3), dict(pnl_pct=6., close_fraction=.7)]
    assert bx.preflight_market_entry("TEST", "SHORT", levels, 7, sizing_price=price)["status"] == "rejected"


def test_missing_rr_floor(monkeypatch):
    monkeypatch.setattr(bx, "REQUIRE_MULTI_TP", True)
    result = bx.open_market("TEST", "LONG", 100, "id", preflight_result=dict(
        status="ok", tp_quantities=[.3,.7], effective_weighted_rr=.5))
    assert result["error"] == "effective_weighted_rr_below_preflight_floor"


def test_repair_keeps_original_profile():
    old = [dict(leg="tp2", pnl_pct=8., close_fraction=.7)]
    trade = dict(effective_tp_levels=[], tp_levels=old)
    assert ro._stored_tp_profile(trade) == old
    trade["effective_tp_levels"] = [dict(old[0], qty=.65)]
    assert ro._stored_tp_profile(trade)[0]["qty"] == .65
    assert ro._stored_tp_profile(None) == []
