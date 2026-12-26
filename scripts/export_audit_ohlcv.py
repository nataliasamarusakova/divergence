#!/usr/bin/env python3
"""Read-only export of Binance USD-M Futures OHLCV for the strategy audit.

Uses the repository's BinanceMarketClient transport. With BINANCE_VPN_ENABLED=true,
that client requires the explicit WireProxy URL and refuses direct fallback.
No exchange credentials, account endpoints, or trading methods are used.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import json
import logging
import os
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from event_engine.binance import (  # noqa: E402
    BinanceHTTPError,
    BinanceMarketClient,
    BinanceSymbolUnavailableError,
    KLINE_PATH,
)

UTC = dt.timezone.utc
WINDOWS = {
    "15m": ("2026-11-23T00:00:00Z", "2026-12-11T00:00:00Z"),
    "1h": ("2026-10-15T00:00:00Z", "2026-12-11T00:00:00Z"),
    "4h": ("2026-09-20T00:00:00Z", "2026-12-11T00:00:00Z"),
}
INTERVAL_MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
CSV_FIELDS = (
    "symbol", "interval", "open_time", "open", "high", "low", "close",
    "volume", "close_time", "quote_volume", "trade_count",
    "taker_buy_base", "taker_buy_quote",
)


def _utc_ms(value: str) -> int:
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return int(parsed.timestamp() * 1000)


def _walk_strings(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_strings(child)
    elif value is not None:
        yield str(value)


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                item = json.loads(line)
            except (json.JSONDecodeError, TypeError):
                logging.warning("Skipping malformed JSONL %s:%d", path, line_no)
                continue
            if isinstance(item, dict):
                yield item


def discover_symbols(data_dir: Path) -> tuple[list[str], dict[str, int]]:
    symbols: set[str] = set()
    trade_symbols: set[str] = set()
    sr_symbols: set[str] = set()
    sr_reject_records = 0
    active_symbols: set[str] = set()

    # The 131 actual entries are TRADE_OPEN rows, not every candidate/terminal
    # event in trades.jsonl.
    for record in _read_jsonl(data_dir / "trades.jsonl"):
        if record.get("record_type") != "TRADE_OPEN":
            continue
        symbol = str(record.get("symbol") or "").strip().upper()
        if symbol:
            trade_symbols.add(symbol)

    # Rejected SR candidates may be present in actions/events and in archived
    # JSONL shards. Scan only those rows for the extra symbol set.
    sources = [data_dir / "actions.jsonl", data_dir / "events.jsonl"]
    archive_dir = data_dir / "archive"
    archive_files = sorted(archive_dir.glob("*.jsonl.gz")) if archive_dir.exists() else []
    for source in sources:
        for record in _read_jsonl(source):
            if any(token in " ".join(_walk_strings(record)) for token in ("SR_3H_DIRECTIONAL_REJECTED", "SR_4H_DIRECTIONAL_REJECTED")):
                symbol = str(record.get("symbol") or "").strip().upper()
                if symbol:
                    sr_symbols.add(symbol)
                    sr_reject_records += 1
    for source in archive_files:
        try:
            with gzip.open(source, "rt", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, 1):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        logging.warning("Skipping malformed JSONL %s:%d", source, line_no)
                        continue
                    if isinstance(record, dict) and any(token in " ".join(_walk_strings(record)) for token in ("SR_3H_DIRECTIONAL_REJECTED", "SR_4H_DIRECTIONAL_REJECTED")):
                        symbol = str(record.get("symbol") or "").strip().upper()
                        if symbol:
                            sr_symbols.add(symbol)
                            sr_reject_records += 1
        except OSError as exc:
            logging.warning("Unable to read archive shard %s: %s", source, exc)

    active_path = data_dir / "active_trades.json"
    if active_path.exists():
        try:
            active = json.loads(active_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            active = {}
        if isinstance(active, dict):
            for record in active.values():
                if isinstance(record, dict):
                    symbol = str(record.get("symbol") or "").strip().upper()
                    if symbol:
                        active_symbols.add(symbol)

    symbols.update(trade_symbols)
    symbols.update(sr_symbols)
    symbols.update(active_symbols)
    counts = {
        "trade_symbol_count": len(trade_symbols),
        "sr_reject_record_count": sr_reject_records,
        "sr_reject_symbol_count": len(sr_symbols),
        "active_symbol_count": len(active_symbols),
        "archive_shard_count": len(archive_files),
    }
    return sorted(symbols), counts


def fetch_window(
    client: BinanceMarketClient,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> list[dict[str, Any]]:
    """Fetch [start_ms, end_ms) in causal, non-overlapping pages."""
    resolved = client.resolve_symbol(symbol)
    if not resolved:
        raise BinanceSymbolUnavailableError(
            f"No active Binance USD-M perpetual contract for {symbol}", symbol=symbol
        )
    step = INTERVAL_MS[interval]
    cursor = start_ms
    rows_by_open: dict[int, dict[str, Any]] = {}
    while cursor < end_ms:
        raw_rows = client._request_json(
            KLINE_PATH,
            {
                "symbol": resolved,
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms - 1,
                "limit": 1500,
            },
        )
        if not isinstance(raw_rows, list):
            raise BinanceHTTPError(f"Invalid klines payload for {resolved}/{interval}")
        if not raw_rows:
            break
        last_open = None
        for row in raw_rows:
            if not isinstance(row, (list, tuple)) or len(row) < 11:
                continue
            try:
                open_time = int(row[0])
                close_time = int(row[6])
                if not (start_ms <= open_time < end_ms and close_time < end_ms):
                    continue
                if close_time < open_time or close_time >= open_time + step:
                    continue
                item = {
                    "symbol": resolved,
                    "interval": interval,
                    "open_time": open_time,
                    "open": row[1], "high": row[2], "low": row[3], "close": row[4],
                    "volume": row[5], "close_time": close_time,
                    "quote_volume": row[7], "trade_count": row[8],
                    "taker_buy_base": row[9], "taker_buy_quote": row[10],
                }
            except (TypeError, ValueError, IndexError, OverflowError):
                continue
            rows_by_open[open_time] = item
            last_open = open_time if last_open is None else max(last_open, open_time)
        if last_open is None:
            break
        next_cursor = last_open + step
        if next_cursor <= cursor:
            raise RuntimeError(f"Pagination made no progress for {resolved}/{interval} at {cursor}")
        cursor = next_cursor
        if len(raw_rows) < 1500:
            break
    return [rows_by_open[key] for key in sorted(rows_by_open)]


def export_archive(
    data_dir: Path,
    output_path: Path,
    client: BinanceMarketClient | None = None,
    windows: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    symbols, discovery_counts = discover_symbols(data_dir)
    if not symbols:
        raise RuntimeError(f"No audit symbols found in {data_dir}")
    if client is None:
        client = BinanceMarketClient()
    windows = windows or WINDOWS
    completeness_warnings = []
    if discovery_counts.get("archive_shard_count", 0) == 0:
        completeness_warnings.append(
            "data/archive/*.jsonl.gz is absent; the exported universe cannot be assumed to cover the full historical SR-rejection cohort."
        )
    if discovery_counts.get("sr_reject_record_count", 0) < 757:
        completeness_warnings.append(
            f"Only {discovery_counts.get('sr_reject_record_count', 0)} SR directional rejected rows were found in available logs; 757 aligned rejects were expected for the requested audit."
        )
    manifest: dict[str, Any] = {
        "format": "csv-in-tar.gz",
        "source": "Binance USD-M Futures public /fapi/v1/klines",
        "read_only": True,
        "symbols_requested": symbols,
        "symbol_count": len(symbols),
        "discovery_counts": discovery_counts,
        "source_completeness": "INCOMPLETE" if completeness_warnings else "ARCHIVE_SHARDS_PRESENT",
        "completeness_warnings": completeness_warnings,
        "windows_utc": windows,
        "intervals": {},
        "missing_contracts": [],
        "exported_at_utc": dt.datetime.now(UTC).isoformat(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="audit-ohlcv-") as temp_dir:
        temp = Path(temp_dir)
        csv_paths: list[Path] = []
        for interval, (start_text, end_text) in windows.items():
            start_ms, end_ms = _utc_ms(start_text), _utc_ms(end_text)
            csv_path = temp / f"candles_{interval}.csv"
            row_count = 0
            symbols_ok: list[str] = []
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
                writer.writeheader()
                for index, symbol in enumerate(symbols, 1):
                    try:
                        candles = fetch_window(client, symbol, interval, start_ms, end_ms)
                    except BinanceSymbolUnavailableError:
                        manifest["missing_contracts"].append({"symbol": symbol, "interval": interval})
                        continue
                    writer.writerows(candles)
                    row_count += len(candles)
                    if candles:
                        symbols_ok.append(symbol)
                    logging.info("[%s] %d/%d %s: %d closed candles", interval, index, len(symbols), symbol, len(candles))
            csv_paths.append(csv_path)
            manifest["intervals"][interval] = {
                "start_ms": start_ms, "end_ms_exclusive": end_ms,
                "rows": row_count, "symbols_with_data": symbols_ok,
                "symbols_with_data_count": len(symbols_ok),
            }
        manifest_path = temp / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with tarfile.open(output_path, "w:gz", compresslevel=6) as archive:
            for path in [*csv_paths, manifest_path]:
                archive.add(path, arcname=path.name)
    manifest["archive_bytes"] = output_path.stat().st_size
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=Path("audit_ohlcv.tar.gz"))
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(asctime)s %(levelname)s %(message)s")
    if os.getenv("BINANCE_VPN_ENABLED", "").lower() not in {"1", "true", "yes", "on"}:
        raise SystemExit("Refusing export: set BINANCE_VPN_ENABLED=true so Binance requests use WireProxy")
    manifest = export_archive(args.data_dir, args.output)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"ARCHIVE={args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
