# Read-only Binance Futures OHLCV export

The temporary workflow is `.github/workflows/export-audit-ohlcv.yml`.

1. Push this branch/release to GitHub.
2. Open **Actions → Export read-only Binance Futures OHLCV for quant audit → Run workflow**.
3. Wait for `audit-ohlcv-binance-futures` and download `audit_ohlcv.tar.gz`.
4. Provide that artifact for the sequential SL/TP/ATR/time-stop and rejected-signal replay.

The exporter uses only public Binance USD-M Futures `/fapi/v1/klines` through
`event_engine.binance.BinanceMarketClient`. It refuses to run unless
`BINANCE_VPN_ENABLED=true` and the explicit WireProxy URL is configured. It does
not call BingX, account, order, position, or trading endpoints and does not
write repository state.

Default UTC windows:

- 15m: 2026-11-23 00:00 through (exclusive) 2026-12-11 00:00
- 1h: 2026-10-15 00:00 through (exclusive) 2026-12-11 00:00
- 4h: 2026-09-20 00:00 through (exclusive) 2026-12-11 00:00

The archive contains three CSV files and `manifest.json`. Pagination uses
Binance's 1,500-candle page limit, deduplicates by candle open time, and stores
only complete candles inside the requested window.

**Source completeness matters.** The supplied `divergence-v14.35-vpn-fix-clean.zip`
contains no `data/archive/*.jsonl.gz`. With that exact source, the exporter finds
only the currently included TRADE_OPEN, active-trade and SR-rejection symbols;
the manifest will explicitly mark the source incomplete and report the shortfall
against the expected 757 aligned SR rejects. Add the missing archive shards to
`data/archive/` and rerun the workflow before treating the artifact as the full
141-symbol / 757-rejection OHLC set.
