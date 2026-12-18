from __future__ import annotations

import re
import sys
from types import SimpleNamespace

import pytest


def test_fixed_tp_quantities_snap_only_binary_float_dust():
    from event_engine.bingx import _allocate_tp_quantities

    quantities = _allocate_tp_quantities(
        position_qty=0.7,
        precision=1,
        min_qty=0.1,
        fractions=[0.3, 0.7],
        fixed_quantities=[0.3 - 0.1, 0.7 - 0.2],
    )
    assert quantities == [0.2, 0.5]

    with pytest.raises(ValueError, match="precision"):
        _allocate_tp_quantities(
            position_qty=0.7,
            precision=1,
            min_qty=0.1,
            fractions=[0.3, 0.7],
            fixed_quantities=[0.19, 0.51],
        )


def test_archive_sort_uses_numeric_collision_suffix():
    from pathlib import Path
    from event_engine.journal import _archive_sort_key

    names = [
        "actions-20261218T120000.123456Z-2.jsonl.gz",
        "actions-20261218T120000.123456Z.jsonl.gz",
        "actions-20261218T120000.123456Z-1.jsonl.gz",
    ]
    ordered = sorted((Path(name) for name in names), key=_archive_sort_key)
    assert [path.name for path in ordered] == [
        "actions-20261218T120000.123456Z.jsonl.gz",
        "actions-20261218T120000.123456Z-1.jsonl.gz",
        "actions-20261218T120000.123456Z-2.jsonl.gz",
    ]


def test_incomplete_tp_repair_keeps_prior_and_new_order_ids_for_tracker():
    import run_once

    merged = run_once._merge_tp_tracking_orders(
        [{"leg": "tp1", "order_id": "OLD-TP1", "qty": 0.3}],
        [{"leg": "tp1", "order_id": "NEW-TP1", "qty": 0.2},
         {"leg": "tp2", "order_id": "NEW-TP2", "qty": 0.5}],
    )
    assert [row["order_id"] for row in merged] == ["OLD-TP1", "NEW-TP1", "NEW-TP2"]


def test_market_tp_ids_are_not_required_to_remain_in_open_orders():
    import run_once

    assert run_once._returned_success_tp_ids([
        {"status": "created", "order_id": "MKT-TP1", "order_type": "MARKET", "immediate_market": True},
        {"status": "created", "order_id": "COND-TP2", "order_type": "TAKE_PROFIT_MARKET"},
    ]) == {"COND-TP2"}


def test_open_market_malformed_nested_order_still_resolves_by_client_order_id(monkeypatch):
    from event_engine import bingx as bx

    monkeypatch.setattr(bx, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(bx, "get_contract", lambda symbol: {
        "quantityPrecision": 2, "tradeMinQuantity": 0.01, "tradeMinUSDT": 0,
        "maxLongLeverage": 10, "maxShortLeverage": 10,
    })
    monkeypatch.setattr(bx, "contract_exists", lambda symbol: True)
    monkeypatch.setattr(bx, "has_open_position", lambda symbol, direction: False)
    monkeypatch.setattr(bx, "_current_close_price", lambda symbol: 100.0)
    monkeypatch.setattr(bx, "_set_leverage", lambda *args, **kwargs: True)
    monkeypatch.setattr(bx, "_request", lambda *args, **kwargs: {"code": 0, "data": {"order": "unexpected-shape"}})
    resolved = []

    def fake_resolve(*args, **kwargs):
        resolved.append(kwargs)
        return {
            "resolution": "filled", "executed_qty": 0.2, "avg_price": 100.0,
            "order_id": "RECOVERED-ORDER", "order_status": "FILLED",
        }

    monkeypatch.setattr(bx, "_resolve_submitted_market_entry_order", fake_resolve)
    result = bx.open_market("TEST", "LONG", 100.0, "TRD-MALFORMED")

    assert result["status"] == "opened"
    assert result["order_id"] == "RECOVERED-ORDER"
    assert resolved and resolved[0]["order_id"] is None
    assert resolved[0]["client_order_id"]


def test_shadow_divergence_does_not_displace_live_strategy_in_conflict_resolution(monkeypatch):
    import run_once as ro

    shadow_div = {
        "symbol": "TEST-USDT", "direction": "LONG", "score": 99,
        "event": {"event_type": "REGULAR_BULLISH_RSI", "event_fact": {"engine": "DIVERGENCE"},
                  "timeframe": "1h", "timestamps": {"detected_at_ts": 2}},
    }
    live_short = {
        "symbol": "TEST-USDT", "direction": "SHORT", "score": 75,
        "event": {"event_type": "ORDER_BLOCK_BEARISH", "event_fact": {"engine": "ORDER_BLOCK"},
                  "timeframe": "1h", "timestamps": {"detected_at_ts": 1}},
    }
    monkeypatch.setattr(ro, "DIVERGENCE_SHADOW_ONLY", True)
    kept, rejected = ro._resolve_opportunity_conflicts([shadow_div, live_short])
    assert set(id(item) for item in kept) == {id(shadow_div), id(live_short)}
    assert rejected == []

    monkeypatch.setattr(ro, "DIVERGENCE_SHADOW_ONLY", False)
    kept, rejected = ro._resolve_opportunity_conflicts([shadow_div, live_short])
    assert len(kept) == 1
    assert len(rejected) == 1


def test_mitigation_fixture_rejects_prior_mid_sequence_touch(monkeypatch):
    import pandas as pd
    import event_engine.signals as sig
    from test_signals import _make_mitigation_fixture

    monkeypatch.setattr(sig, "_atr", lambda d, n=14: pd.Series([1.0] * len(d), index=d.index, dtype=float))
    monkeypatch.setattr(sig, "_pivots", lambda d, left=3, right=2: ([100, 110], [105]))
    frame = _make_mitigation_fixture(True)
    frame.loc[120, ["open", "high", "low", "close"]] = [102.3, 102.8, 102.1, 102.5]
    assert sig.detect_mitigation_block(frame, "TEST", "1h") == []


def test_active_tp_mode_keeps_entry_profile_and_tracks_live_mode(monkeypatch):
    from event_engine import tracker

    state = {
        "EVT_TEST": {
            "event_id": "EVT_TEST", "symbol": "TEST", "direction": "LONG", "closed": False,
            "tp_orders": [{"leg": "tp2", "order_id": "TP2"}],
            "tp_mode": "two_tp", "tp_mode_at_entry": "two_tp", "active_tp_mode": "two_tp",
            "tp_filled_qty": {}, "tp_filled_qty_by_order": {}, "tp_fill_ledger_schema_version": 1,
            "setup": {"effective_tp_levels": [{"leg": "tp1", "qty": 0.3}, {"leg": "tp2", "qty": 0.7}]},
            "effective_tp_levels": [{"leg": "tp1", "qty": 0.3}, {"leg": "tp2", "qty": 0.7}],
        }
    }
    monkeypatch.setattr(tracker, "_load_active_trades", lambda: state)
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda symbol: "TEST-USDT")
    monkeypatch.setattr(tracker, "_save_active_trades", lambda trades: None)

    assert tracker.update_active_trade_protection(
        "TEST", "LONG", [{"leg": "tp2", "order_id": "TP2-NEW"}],
        {"status": "already_exists", "order_id": "SL1"}, tp_mode="single_tp",
    )
    trade = state["EVT_TEST"]
    assert trade["tp_mode"] == "two_tp"
    assert trade["tp_mode_at_entry"] == "two_tp"
    assert trade["active_tp_mode"] == "single_tp"


def test_coinalyze_pagination_walks_contiguous_pages_after_sparse_window(monkeypatch):
    import event_engine.coinalyze as cz

    html = """<div class='pagination'>
      <a href='/?page=2'>2</a><a href='/?page=3'>3</a>
      <a href='/?page=4'>4</a><a href='/?page=5'>5</a>
      <span>...</span><a href='/?page=12'>12</a><a aria-label='Next' href='/?page=6'>Next</a>
    </div>"""

    class FakePage:
        current = 1
        def query_selector(self, selector):
            return object() if selector == ".pagination" else None
        def wait_for_selector(self, *args, **kwargs):
            return None
        def wait_for_timeout(self, *args, **kwargs):
            return None
        def content(self):
            return f"page:{self.current}"

    class FakeBrowser:
        def close(self):
            pass

    class FakePlaywrightContext:
        def __enter__(self):
            return object()
        def __exit__(self, *args):
            return False

    page = FakePage()
    browser = FakeBrowser()
    monkeypatch.setitem(sys.modules, "playwright.sync_api", SimpleNamespace(sync_playwright=lambda: FakePlaywrightContext()))
    monkeypatch.setattr(cz, "_setup_browser_context", lambda p: (browser, page))
    monkeypatch.setattr(cz, "COINALYZE_URL", "https://coinalyze.net/")
    monkeypatch.setattr(cz, "MAX_PAGES", 12)

    visited = []
    def fake_load(current_page, url):
        match = re.search(r"page=(\d+)", url)
        current_page.current = int(match.group(1)) if match else 1
        visited.append(current_page.current)
        return html if current_page.current == 1 else f"page:{current_page.current}"

    def fake_parse(text):
        match = re.search(r"page:(\d+)", text)
        page_num = int(match.group(1)) if match else page.current
        return [SimpleNamespace(symbol=f"SYM{page_num}")]

    def fake_next(current_page, current_page_num):
        if current_page_num >= 12:
            return False
        current_page.current = current_page_num + 1
        visited.append(current_page.current)
        return True

    monkeypatch.setattr(cz, "_load_page_with_retry", fake_load)
    monkeypatch.setattr(cz, "parse_table", fake_parse)
    monkeypatch.setattr(cz, "click_next_page", fake_next)

    rows = cz.fetch_data()
    assert {row.symbol for row in rows} == {f"SYM{i}" for i in range(1, 13)}
    assert 6 in visited and 11 in visited
    assert 12 in visited


def test_coinalyze_does_not_click_next_after_direct_page_failure(monkeypatch):
    import event_engine.coinalyze as cz

    html = "<div class='pagination'><a href='/?page=2'>2</a><a href='/?page=3'>3</a></div>"

    class FakePage:
        current = 1
        def query_selector(self, selector):
            return object() if selector == ".pagination" else None

    class FakeBrowser:
        def close(self):
            pass

    class FakePlaywrightContext:
        def __enter__(self):
            return object()
        def __exit__(self, *args):
            return False

    page = FakePage()
    monkeypatch.setitem(sys.modules, "playwright.sync_api", SimpleNamespace(sync_playwright=lambda: FakePlaywrightContext()))
    monkeypatch.setattr(cz, "_setup_browser_context", lambda p: (FakeBrowser(), page))
    monkeypatch.setattr(cz, "COINALYZE_URL", "https://coinalyze.net/")
    monkeypatch.setattr(cz, "MAX_PAGES", 10)
    next_calls = []

    def fake_load(current_page, url):
        if "page=2" in url:
            raise RuntimeError("page 2 failed")
        return html

    monkeypatch.setattr(cz, "_load_page_with_retry", fake_load)
    monkeypatch.setattr(cz, "parse_table", lambda text: [SimpleNamespace(symbol="SYM1")])
    monkeypatch.setattr(cz, "click_next_page", lambda *args: next_calls.append(args) or True)

    with pytest.raises(cz.CoinalyzeIncompleteDataError):
        cz.fetch_data()
    assert next_calls == []


def test_tracker_decimal_quantity_helper_snaps_binary_float_artifacts():
    from decimal import Decimal
    from event_engine.tracker import _quantity_decimal

    assert _quantity_decimal(0.3 - 0.1, precision=1) == Decimal("0.2")
    assert _quantity_decimal(0.7 - 0.2, precision=1) == Decimal("0.5")


def test_register_active_trade_persists_confirmed_rollback_market_order_id(monkeypatch):
    from event_engine import tracker

    state = {}
    monkeypatch.setattr(tracker, "_load_active_trades", lambda: state)
    monkeypatch.setattr(tracker, "_save_active_trades", lambda trades: state.update(trades))
    monkeypatch.setattr(tracker, "to_bx_symbol", lambda symbol: "TEST-USDT")

    tracker.register_active_trade(
        event_id="EVT_ROLLBACK", symbol="TEST", name="TEST", direction="LONG",
        entry_price=100.0, qty=0.25, tp_orders=[], sl_result={},
        event_type="RECONCILED_POSITION", manual_exit_order_id="CLOSE-123",
    )
    assert state["EVT_ROLLBACK"]["manual_exit_order_id"] == "CLOSE-123"
