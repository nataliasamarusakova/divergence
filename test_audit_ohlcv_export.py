import json
from pathlib import Path

import pytest

from scripts import export_audit_ohlcv as exporter


class FakeClient:
    def __init__(self, pages):
        self.pages = list(pages)
        self.calls = []

    def resolve_symbol(self, symbol):
        return symbol.upper() + "USDT"

    def _request_json(self, path, params):
        self.calls.append((path, dict(params)))
        return self.pages.pop(0)


def _row(open_time, close_time):
    return [open_time, "1", "2", "0.5", "1.5", "10", close_time, "15", 5, "4", "6", "0"]


def test_fetch_window_paginates_and_keeps_only_closed_rows():
    step = exporter.INTERVAL_MS["15m"]
    start = 1_700_000_000_000
    end = start + step * 1501
    first_page = [_row(start + step * i, start + step * (i + 1) - 1) for i in range(1500)]
    second_page = [_row(start + step * 1500, start + step * 1501 - 1)]
    client = FakeClient([first_page, second_page])
    rows = exporter.fetch_window(client, "BTC", "15m", start, end)
    assert len(rows) == 1501
    assert rows[0]["open_time"] == start
    assert rows[-1]["open_time"] == start + step * 1500
    assert len(client.calls) == 2
    assert client.calls[0][1]["startTime"] == start
    assert client.calls[1][1]["startTime"] == start + step * 1500
    assert client.calls[0][1]["endTime"] == end - 1


def test_fetch_window_rejects_non_progressing_pagination():
    step = exporter.INTERVAL_MS["15m"]
    start = 1_700_000_000_000
    end = start + step * 2
    # 1500 duplicate rows make the API page appear full but do not advance cursor.
    page = [_row(start, start + step - 1)] * 1500
    client = FakeClient([page, page])
    with pytest.raises(RuntimeError, match="Pagination made no progress"):
        exporter.fetch_window(client, "BTC", "15m", start, end)


def test_discover_symbols_uses_trade_actions_and_active_data(tmp_path):
    (tmp_path / "trades.jsonl").write_text(
        json.dumps({"record_type": "TRADE_OPEN", "symbol": "BTC"}) + "\n"
        + json.dumps({"record_type": "EVENT_TERMINAL", "symbol": "NOPE", "reason": "OTHER"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "actions.jsonl").write_text(
        json.dumps({"symbol": "ETH", "reason": "SR_3H_DIRECTIONAL_REJECTED"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "active_trades.json").write_text(
        json.dumps({"x": {"symbol": "SOL"}}), encoding="utf-8"
    )
    symbols, counts = exporter.discover_symbols(tmp_path)
    assert symbols == ["BTC", "ETH", "SOL"]
    assert counts["trade_symbol_count"] == 1
    assert counts["sr_reject_record_count"] == 1
    assert counts["sr_reject_symbol_count"] == 1
    assert counts["active_symbol_count"] == 1
    assert counts["archive_shard_count"] == 0


def test_exporter_requires_vpn_mode_before_live_export(monkeypatch):
    monkeypatch.delenv("BINANCE_VPN_ENABLED", raising=False)
    monkeypatch.setattr("sys.argv", ["export_audit_ohlcv.py"])
    with pytest.raises(SystemExit, match="BINANCE_VPN_ENABLED=true"):
        exporter.main()


def test_export_workflow_is_manual_read_only_and_uploads_archive():
    workflow = Path(".github/workflows/export-audit-ohlcv.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in workflow
    assert "contents: read" in workflow
    assert "contents: write" not in workflow
    assert "actions/checkout@v4" in workflow
    assert "scripts/start_wireproxy_failover.sh" in workflow
    assert "scripts/export_audit_ohlcv.py" in workflow
    assert "actions/upload-artifact@v4" in workflow
    assert "audit_ohlcv.tar.gz" in workflow
    assert 'BINANCE_VPN_ENABLED: "true"' in workflow


def test_wireproxy_same_slot_does_not_rewrite_vpn_state(tmp_path):
    import os
    import subprocess

    home = tmp_path / "home"
    bin_dir = tmp_path / "bin"
    wireproxy_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    wireproxy_dir.mkdir(parents=True)
    wireproxy = wireproxy_dir / "wireproxy"
    wireproxy.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    wireproxy.chmod(0o755)
    curl = bin_dir / "curl"
    curl.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib,sys\n"
        "a=sys.argv[1:]\n"
        "u=a[-1]\n"
        "if '-o' in a: pathlib.Path(a[a.index('-o')+1]).write_text('{\\\"country\\\":\\\"NL\\\"}')\n"
        "print('200')\n",
        encoding="utf-8",
    )
    curl.chmod(0o755)
    ip = bin_dir / "ip"
    ip.write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
    ip.chmod(0o755)

    state = tmp_path / "vpn_state.json"
    original = json.dumps({
        "active_slot": "WIREGUARD_CONF",
        "last_switch_at": "2026-01-01T00:00:00+00:00",
        "last_success_at": "2026-12-10T00:00:00+00:00",
        "switch_count": 4,
    }, indent=2) + "\n"
    state.write_text(original, encoding="utf-8")
    github_env = tmp_path / "github_env"
    env = os.environ.copy()
    env.update({
        "HOME": str(home),
        "PATH": str(bin_dir) + os.pathsep + env.get("PATH", ""),
        "WIREGUARD_CONF": "test-wireguard-config",
        "VPN_EXPECTED_COUNTRY": "NL",
        "VPN_STATE_PATH": str(state),
        "GITHUB_ENV": str(github_env),
    })
    result = subprocess.run(
        ["bash", "scripts/start_wireproxy_failover.sh"],
        cwd=Path.cwd(), env=env, text=True, capture_output=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "slot unchanged" in result.stdout
    assert state.read_text(encoding="utf-8") == original


def test_discover_symbols_reads_compressed_archive_shards(tmp_path):
    import gzip

    (tmp_path / "trades.jsonl").write_text(
        json.dumps({"record_type": "TRADE_OPEN", "symbol": "BTC"}) + "\n",
        encoding="utf-8",
    )
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    shard = archive_dir / "actions-001.jsonl.gz"
    with gzip.open(shard, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"record_type": "CANDIDATE_FILTER_DECISION", "symbol": "SOL", "reason": "SR_3H_DIRECTIONAL_REJECTED"}) + "\n")
    symbols, counts = exporter.discover_symbols(tmp_path)
    assert symbols == ["BTC", "SOL"]
    assert counts["archive_shard_count"] == 1
    assert counts["sr_reject_symbol_count"] == 1


def test_export_archive_writes_compact_tar_with_manifest(tmp_path):
    import tarfile

    data = tmp_path / "data"
    data.mkdir()
    (data / "trades.jsonl").write_text(
        json.dumps({"record_type": "TRADE_OPEN", "symbol": "BTC"}) + "\n",
        encoding="utf-8",
    )

    class OneCandleClient:
        def resolve_symbol(self, symbol):
            return symbol + "USDT"

        def _request_json(self, path, params):
            step = exporter.INTERVAL_MS[params["interval"]]
            opened = params["startTime"]
            return [_row(opened, opened + step - 1)]

    output = tmp_path / "audit_ohlcv.tar.gz"
    manifest = exporter.export_archive(
        data,
        output,
        client=OneCandleClient(),
        windows={
            "15m": ("2026-11-23T00:00:00Z", "2026-11-23T00:15:00Z"),
            "1h": ("2026-10-15T00:00:00Z", "2026-10-15T01:00:00Z"),
            "4h": ("2026-09-20T00:00:00Z", "2026-09-20T04:00:00Z"),
        },
    )
    assert output.exists() and output.stat().st_size > 0
    assert manifest["symbol_count"] == 1
    assert all(item["rows"] == 1 for item in manifest["intervals"].values())
    with tarfile.open(output, "r:gz") as archive:
        assert set(archive.getnames()) == {
            "candles_15m.csv", "candles_1h.csv", "candles_4h.csv", "manifest.json"
        }
        exported = json.load(archive.extractfile("manifest.json"))
        assert exported["read_only"] is True
