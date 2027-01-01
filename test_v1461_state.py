"""v14.61 fail-closed regression: missing ownership file is not a blank account."""
import json
from pathlib import Path

import pytest
from event_engine import tracker


def _paths(tmp_path, monkeypatch):
    active = tmp_path / "active_trades.json"
    marker = tmp_path / "runtime_state_initialized.json"
    journal = tmp_path / "trades.jsonl"
    monkeypatch.setattr(tracker, "ACTIVE_TRADES_PATH", active)
    monkeypatch.setattr(tracker, "TRADES_PATH", journal)
    return active, marker, journal


def test_missing_initialized_active_state_is_not_empty(tmp_path, monkeypatch):
    active, marker, journal = _paths(tmp_path, monkeypatch)
    content = json.dumps({"version": 1, "initialized": True}) + "\n"
    marker.write_text(content, encoding="utf-8")
    with pytest.raises(tracker.ActiveTradeStateError, match="missing after runtime initialization"):
        tracker._load_active_trades()
    assert marker.read_text(encoding="utf-8") == content
    assert not active.exists() and not journal.exists()


def test_missing_active_with_nonempty_trade_history_blocks(tmp_path, monkeypatch):
    active, marker, journal = _paths(tmp_path, monkeypatch)
    content = '{"record_type":"TRADE_OPEN","trade_id":"TR_1"}\n'
    journal.write_text(content, encoding="utf-8")
    with pytest.raises(tracker.ActiveTradeStateError, match="durable trade history"):
        tracker._load_active_trades()
    assert journal.read_text(encoding="utf-8") == content
    assert not active.exists() and not marker.exists()


def test_clean_first_run_has_no_runtime_evidence(tmp_path, monkeypatch):
    active, marker, journal = _paths(tmp_path, monkeypatch)
    assert tracker._load_active_trades() == {}
    assert not active.exists() and not marker.exists() and not journal.exists()


def test_empty_journal_alone_is_not_trade_history(tmp_path, monkeypatch):
    active, marker, journal = _paths(tmp_path, monkeypatch)
    journal.write_text("", encoding="utf-8")
    assert tracker._load_active_trades() == {}
    assert journal.read_text(encoding="utf-8") == ""
    assert not active.exists() and not marker.exists()


def test_malformed_marker_still_evidence_of_state_loss(tmp_path, monkeypatch):
    active, marker, journal = _paths(tmp_path, monkeypatch)
    marker.write_text("not-json", encoding="utf-8")
    with pytest.raises(tracker.ActiveTradeStateError):
        tracker._load_active_trades()
    assert marker.read_text(encoding="utf-8") == "not-json"
    assert not active.exists()


def test_initialized_valid_empty_active_state_is_preserved(tmp_path, monkeypatch):
    active, marker, journal = _paths(tmp_path, monkeypatch)
    active.write_text("{}\n", encoding="utf-8")
    marker.write_text('{"version":1,"initialized":true}', encoding="utf-8")
    journal.write_text('{"record_type":"TRADE_CLOSE"}\n', encoding="utf-8")
    assert tracker._load_active_trades() == {}
    assert active.read_text(encoding="utf-8") == "{}\n"


def test_broken_active_symlink_is_not_clean_first_run(tmp_path, monkeypatch):
    active, marker, journal = _paths(tmp_path, monkeypatch)
    active.symlink_to(tmp_path / "lost-active-state.json")
    with pytest.raises(tracker.ActiveTradeStateError, match="broken symlink"):
        tracker._load_active_trades()
    assert active.is_symlink()
