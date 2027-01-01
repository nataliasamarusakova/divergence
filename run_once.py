from __future__ import annotations

import json
import gzip
import hashlib
import html
import math
import logging
import os
import time
from decimal import Decimal, InvalidOperation
from dataclasses import fields as dataclass_fields, is_dataclass
from pathlib import Path
from typing import Any, List, Tuple

from event_engine.version import APP_VERSION
from event_engine.signal_classifier import classify_signal, prioritize_vst
from event_engine.admission import evaluate_entry, finite_number
from event_engine.paths import DATA_DIR

import pandas as pd
import requests

from event_engine.coinalyze import CoinalyzeIncompleteDataError, fetch_data
from event_engine.journal import (
    DEFAULT_ACTION_JOURNAL_ROTATE_BYTES,
    _active_is_latest_archive,
    iter_gzip_jsonl_dicts,
    iter_jsonl_dicts,
    rotate_jsonl_gzip,
)
from event_engine.binance import (
    BinanceRateLimitError,
    BinanceSymbolUnavailableError,
    contract_exists as binance_contract_exists,
    fetch_klines as fetch_binance_klines,
    fetch_price as fetch_binance_price,
)
from event_engine.bingx import (
    entry_guard,
    API_KEY,
    SECRET_KEY,
    BASE_URL,
    refresh_contracts,
    get_contract,
    contract_exists as bingx_contract_exists,
    to_bx_symbol,
    fetch_klines,
    BingXRateLimitError,
    open_market,
    wait_for_position_fill_directional,
    get_positions,
    get_position_mode,
    get_open_protection_directional,
    get_open_orders_snapshot,
    protection_order_evidence_error,
    ensure_directional_protection,
    cleanup_directional_protection_after_close,
    has_open_position,
    emergency_close_position,
    get_position_directional,
    get_order,
    _current_close_price,
    preflight_market_entry,
    REQUIRE_MULTI_TP,
    MIN_EFFECTIVE_WEIGHTED_RR,
    _audit_exact_single_sl,
    _first_nonnegative_order_value,
    canonical_contract_symbol,
)
from event_engine import zone_entries as ze
from event_engine.signals import (
    add_cvd,
    detect_divergences,
    detect_volume_profile_divergence,
    detect_harmonic_patterns,
    detect_squeeze_release,
    detect_liquidation_squeeze,
    attach_oi_series,
    attach_funding_series,
    build_15m_trigger,
    diagnose_15m_trigger,
    check_btc_regime,
    detect_macd_4h,
    detect_ma_compression_breakout,
    detect_breakout_momentum,
    detect_donchian_retest,
    detect_liquidity_sweep_reclaim,
    detect_ema_pullback_continuation,
    detect_order_block,
    detect_breaker_block,
    detect_mitigation_block,
    detect_sfp,
    detect_liquidation_cascade_fvg,
    detect_crt,
    diagnose_15m_retest_trigger,
    validate_divergence_context,
    validate_strategy_htf_context,
    _atr as canonical_atr,
)
from event_engine.sr_context import (
    get_cached_sr_snapshot,
    get_futures_current_price,
    evaluate_sr_directional_zone,
    evaluate_sr_room,
    SR_DIRECTIONAL_MAX_DISTANCE_PCT,
    SR_INTERVAL_MS,
    SR_MAX_DATA_AGE_MIN,
    SRSymbolUnavailableError,
)
from event_engine.telegram import send as send_tg, format_signal
from event_engine.formatting import format_number, format_price, format_rr, tp_price_from_pnl
from event_engine.shadow import append_shadow_health, update_divergence_shadow_state, record_divergence_shadow_open
from event_engine.trend_filter import evaluate_trend_filter
from event_engine.tracker import (
    update_active_trades,
    register_active_trade,
    update_active_trade_protection,
    queue_protection_cleanup_pending,
    queue_entry_order_resolution_pending,
    _load_active_trades,
    ActiveTradeStateError,
    _load_entry_order_quarantine_latches,
    _legacy_tp_order_fill_baseline,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
log = logging.getLogger("event_engine")


def _decimal_quantity(value: Any) -> Decimal:
    """Parse a finite quantity without introducing another binary-float operation."""
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"invalid quantity value: {value!r}")
    if not result.is_finite():
        raise ValueError(f"non-finite quantity value: {value!r}")
    return result


def _order_decimal_quantity(order: dict, normalized_key: str, raw_key: str) -> Decimal:
    """Read quantity using BingX alias precedence without letting raw zero mask fills."""
    raw_order = order.get("raw_order") if isinstance(order.get("raw_order"), dict) else {}
    if normalized_key == "executed_qty":
        aliases = (
            "executedQty", "cumQty", "stopExecutedQty",
            "executedQuantity", "cumulatedQuantity",
        )
    elif normalized_key == "orig_qty":
        aliases = ("origQty", "quantity", "qty")
    else:
        aliases = (raw_key,)

    raw_value = _first_nonnegative_order_value(raw_order, aliases)
    raw_alias_present = any(
        key in raw_order and raw_order.get(key) not in (None, "")
        for key in aliases
    )
    normalized_value = order.get(normalized_key)
    try:
        normalized_decimal = (
            _decimal_quantity(normalized_value)
            if normalized_value not in (None, "") else None
        )
    except ValueError:
        normalized_decimal = None

    if raw_value is not None and raw_value > 0:
        return raw_value
    if normalized_decimal is not None and normalized_decimal > 0:
        return normalized_decimal
    if raw_value == 0:
        return Decimal("0")
    if raw_alias_present:
        raise ValueError(f"malformed raw quantity aliases for {normalized_key}")
    if normalized_decimal is not None:
        return normalized_decimal
    raise ValueError(f"missing quantity value for {normalized_key}")
_ENTRY_EXECUTION_SAFETY_LATCH_REASON: str | None = None

def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        x = float(value)
        return x if pd.notna(x) and abs(x) != float("inf") else default
    except (TypeError, ValueError, OverflowError):
        return default


def _format_execution_ts(ts_ms: float | int | None) -> str:
    """Render an execution/trigger timestamp compactly in UTC logs."""
    ts = _safe_float(ts_ms, 0.0)
    if ts <= 0:
        return "n/a"
    try:
        return pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return "n/a"


def _log_execution_skip(
    *,
    symbol: str,
    direction: str,
    event_id: str,
    execution_result: dict[str, Any],
    trigger_age_min: float | None = None,
    trigger_bar_ts: float = 0.0,
) -> None:
    """Emit one explicit, machine-searchable reason for a non-opened candidate."""
    if not isinstance(execution_result, dict):
        return
    status = str(execution_result.get("status", "")).strip()
    if not status or status in {
        "opened_protected",
        "opened",
        "opened_protection_check_required",
        "opened_protection_failed",
        "ALREADY_EXECUTED_WITH_POSITION",
        "DIVERGENCE_SHADOW",
    }:
        return

    error = str(execution_result.get("error", "")).strip()
    if status == "TRIGGER_STALE":
        age_text = f"{trigger_age_min:.2f}m" if trigger_age_min is not None else "n/a"
        log.info(
            "[EXECUTION] %s %s skipped: TRIGGER_STALE age=%s limit=%.2fm trigger_bar_close_ts=%s event=%s.",
            direction,
            symbol,
            age_text,
            MAX_TRIGGER_TO_ORDER_DELAY_MIN,
            _format_execution_ts(trigger_bar_ts),
            event_id,
        )
        return

    reason = error if error else status
    log.info(
        "[EXECUTION] %s %s skipped: %s reason=%s event=%s.",
        direction,
        symbol,
        status,
        reason,
        event_id,
    )


def _coinalyze_rows_for_new_entries(rows: list[Any], complete: bool) -> list[Any]:
    """Expose only a reconciled/complete derivatives universe to entry logic."""
    return list(rows) if complete else []

DATA = DATA_DIR
DATA.mkdir(parents=True, exist_ok=True)

EVENTS = DATA / "events.jsonl"
TRADES = DATA / "trades.jsonl"
ACTIONS = DATA / "actions.jsonl"
ACTION_INDEX = DATA / "action_journal_index.json"
ACTION_JOURNAL_ROTATE_BYTES = DEFAULT_ACTION_JOURNAL_ROTATE_BYTES
HEALTH = DATA / "health.jsonl"
TIMEFRAME_STATE = DATA / "timeframe_scan_state.json"
EVENT_CACHE = DATA / "recent_event_cache.json"
KLINE_RATE_LIMIT_STATE = DATA / "bingx_kline_rate_limit.json"
BINANCE_RATE_LIMIT_STATE = DATA / "binance_market_rate_limit.json"


class EventJournalPersistenceError(RuntimeError):
    """Raised when a newly detected event cannot be durably journaled."""
_KLINE_RATE_LIMIT_CACHE: dict[str, Any] = {"path": "", "cooldown_until_ms": 0, "loaded_ts": 0.0}
_BINANCE_RATE_LIMIT_CACHE: dict[str, Any] = {"path": "", "cooldown_until_ms": 0, "loaded_ts": 0.0}
# Process-local candle cache. It is explicitly enabled/cleared for one main() cycle,
# keyed by source, normalized symbol, timeframe, requested limit, and candle period.
_KLINE_REQUEST_CACHE: dict[tuple[str, str, str, int, int], list[dict[str, Any]]] = {}
_KLINE_CACHE_ACTIVE = False
_KLINE_CACHE_HITS = 0
_KLINE_CACHE_MISSES = 0
_KLINE_CACHE_MAX_ENTRIES = 512
MARKET_DATA_SOURCE = os.environ.get("MARKET_DATA_SOURCE", "binance").strip().lower()
# Binance is the signal/market-data venue; BingX remains the execution venue.
# Coinalyze remains an independent context/derivatives source.
BAR_CLOSE_GRACE_MIN = float(os.environ.get("BAR_CLOSE_GRACE_MIN", "2"))
# On first sight of a symbol/timeframe, replay only a bounded recent window.
# This recovers fresh events that formed before the symbol entered the liquidity
# universe, without turning first-seen symbols into unrestricted historical replays.
NEW_SYMBOL_BACKFILL_MIN = float(os.environ.get("NEW_SYMBOL_BACKFILL_MIN", "120"))
MIN_SCAN_HISTORY_BARS = 60

MAX_CANDIDATES = int(os.environ.get("MAX_CANDIDATES", "0"))
MIN_VOL = float(os.environ.get("MIN_VOLUME_24H", "20000000"))

# Minimum Open Interest for the eligible futures universe.
MIN_OI = float(os.environ.get("MIN_OPEN_INTEREST", "10000000"))

EXECUTION_ENABLED = os.environ.get("EXECUTION_ENABLED", "false").lower() == "true"
REQUIRE_CVD = os.environ.get("REQUIRE_CVD_CONFIRMATION", "false").lower() == "true"
ENABLE_VOLUME_PROFILE_DIVERGENCE_ENGINE = os.environ.get("ENABLE_VOLUME_PROFILE_DIVERGENCE_ENGINE", "true").lower() == "true"
ENABLE_HARMONIC_PATTERN_ENGINE = os.environ.get("ENABLE_HARMONIC_PATTERN_ENGINE", "true").lower() == "true"
CVD_MIN_CONFIRMATION = float(os.environ.get("MIN_CVD24_CONFIRMATION", "55"))
REQUIRE_TRIGGER = os.environ.get("REQUIRE_15M_TRIGGER", "true").lower() == "true"
MAX_AGE = int(os.environ.get("MAX_EVENT_AGE_MIN", "60"))
MAX_TRIGGER_DELAY = float(os.environ.get("MAX_TRIGGER_DELAY_MIN", "30"))
MAX_ENTRY_DRIFT_PCT = float(os.environ.get("MAX_ENTRY_DRIFT_PCT", "2.00"))
MAX_SQUEEZE_ENTRY_DRIFT_PCT = float(os.environ.get("MAX_SQUEEZE_ENTRY_DRIFT_PCT", "2.00"))
MIN_SCORE = float(os.environ.get("MIN_SETUP_SCORE", "60"))
MIN_SHORT_SCORE = float(os.environ.get("MIN_SHORT_SETUP_SCORE", "70"))

# Full trend classification is optional. The independent 4H guard remains available.
TREND_FILTER_ENABLED = os.environ.get("TREND_FILTER_ENABLED", "false").lower() == "true"
TREND_FILTER_MODE = os.environ.get("TREND_FILTER_MODE", "off").strip().lower()
TREND_FILTER_4H_MISMATCH_BLOCK = os.environ.get("TREND_FILTER_4H_MISMATCH_BLOCK", "false").strip().lower() == "true"
if TREND_FILTER_MODE not in {"off", "shadow", "enforce"}:
    TREND_FILTER_MODE = "off"
TREND_FILTER_MIN_1H_BARS = max(200, int(os.environ.get("TREND_FILTER_MIN_1H_BARS", "400")))
TREND_FILTER_MIN_4H_BARS = max(200, int(os.environ.get("TREND_FILTER_MIN_4H_BARS", "400")))
TREND_FILTER_PERSISTENCE_LOOKBACK_1H = max(1, int(os.environ.get("TREND_FILTER_PERSISTENCE_LOOKBACK_1H", "6")))
TREND_FILTER_PERSISTENCE_LOOKBACK_4H = max(1, int(os.environ.get("TREND_FILTER_PERSISTENCE_LOOKBACK_4H", "3")))
TREND_FILTER_SLOPE_LOOKBACK_4H = max(1, int(os.environ.get("TREND_FILTER_SLOPE_LOOKBACK_4H", "6")))
TREND_FILTER_HISTORY_BUFFER_BARS = max(1, int(os.environ.get("TREND_FILTER_HISTORY_BUFFER_BARS", "12")))
TREND_FILTER_REQUIRE_PERSISTENCE = os.environ.get("TREND_FILTER_REQUIRE_PERSISTENCE", "false").lower() == "true"

# Entry-quality policy is intentionally separate from the legacy diagnostic score.
# It can be rolled back via environment variables without changing event detectors
# or the research portfolio-cap policy.
ENTRY_QUALITY_GATE_ENABLED = os.environ.get("ENTRY_QUALITY_GATE_ENABLED", "false").lower() == "true"
ENTRY_QUALITY_MODE = os.environ.get("ENTRY_QUALITY_MODE", "off").strip().lower()
if ENTRY_QUALITY_MODE not in {"off", "shadow", "enforce"}:
    ENTRY_QUALITY_MODE = "off"
ENTRY_WEAK_ENGINE_BLOCK_ENABLED = os.environ.get("ENTRY_WEAK_ENGINE_BLOCK_ENABLED", "false").lower() == "true"
# Explicit hard denylist, separate from the experimental/shadow Entry Quality gate.
# V10.4.5 preserves the research-window event policy and hardens protection failure handling.
DISABLED_EVENT_TYPES = {
    x.strip().upper()
    for x in os.environ.get(
        "DISABLED_EVENT_TYPES", ""
    ).split(",")
    if x.strip()
}


def _event_type_is_disabled(event_type: Any) -> bool:
    return str(event_type or "").strip().upper() in DISABLED_EVENT_TYPES


ENTRY_BLOCKED_EVENT_TYPES = {
    x.strip().upper()
    for x in os.environ.get(
        "ENTRY_BLOCKED_EVENT_TYPES",
        "CRT_BULLISH,MA_COMPRESSION_BREAKOUT,EMA_PULLBACK_CONTINUATION,LIQUIDITY_SWEEP_RECLAIM,VOLUME_PROFILE_DISTRIBUTION",
    ).split(",")
    if x.strip()
}
SHORT_OI_VETO_ENABLED = os.environ.get("SHORT_OI_VETO_ENABLED", "false").lower() == "true"
SHORT_OI_VETO_PCT = float(os.environ.get("SHORT_OI_VETO_PCT", "-5.0"))
# Targeted risk gates from the approved research plan. These do not enable the
# global trend filter: BTC regime veto affects LONG entries only.
LONG_LS_GATE_ENABLED = os.environ.get("LONG_LS_GATE_ENABLED", "false").strip().lower() == "true"
LONG_LS_MAX = float(os.environ.get("LONG_LS_MAX", "1.36"))
LONG_OI_CHG4H_MAX = float(os.environ.get("LONG_OI_CHG4H_MAX", "3.0"))
LONG_FR_BAND_MIN = float(os.environ.get("LONG_FR_BAND_MIN", "0.0009"))
LONG_FR_BAND_MAX = float(os.environ.get("LONG_FR_BAND_MAX", "0.00665"))
LONG_BTC_VETO_ENABLED = os.environ.get("LONG_BTC_VETO_ENABLED", "false").strip().lower() == "true"
COMPOUND_CVD_LIQ_VETO_ENABLED = os.environ.get("COMPOUND_CVD_LIQ_VETO_ENABLED", "false").lower() == "true"
COMPOUND_CVD_MAX = float(os.environ.get("COMPOUND_CVD_MAX", "25"))
COMPOUND_LIQ_LONG_MIN = float(os.environ.get("COMPOUND_LIQ_LONG_MIN", "150000"))
SYMBOL_LOSS_COOLDOWN_MIN = float(os.environ.get("SYMBOL_LOSS_COOLDOWN_MIN", "0"))
FIXED_STOP_LOSS_PCT = float(os.environ.get("FIXED_STOP_LOSS_PCT", "7.0"))
if not (0.0 < FIXED_STOP_LOSS_PCT < 100.0):
    FIXED_STOP_LOSS_PCT = 7.0
# Kept as compatibility/telemetry knobs; new entries use the fixed stop above.
REJECT_ATR_RISK_CLIP = os.environ.get("REJECT_ATR_RISK_CLIP", "false").lower() == "true"
MAX_ENTRY_RISK_PCT = float(os.environ.get("MAX_ENTRY_RISK_PCT", str(FIXED_STOP_LOSS_PCT)))
MAX_HOT_OI_CHG24_PCT = float(os.environ.get("MAX_HOT_OI_CHG24_PCT", "50"))
HOT_OI_SCORE_PENALTY = float(os.environ.get("HOT_OI_SCORE_PENALTY", "15"))
SYMBOL_MAX_CONSECUTIVE_LOSSES = int(os.environ.get("SYMBOL_MAX_CONSECUTIVE_LOSSES", "3"))
SYMBOL_QUARANTINE_MIN = float(os.environ.get("SYMBOL_QUARANTINE_MIN", "360"))

# New normal positions use the configured two-leg TP ladder. Historical
# persisted TP profiles remain unchanged during reconciliation.
ZONE_ENTRIES_ENABLED = os.getenv("ZONE_ENTRIES_ENABLED", "false").strip().lower() == "true"
NORMAL_TP_RR = (3.5 / FIXED_STOP_LOSS_PCT, 6.0 / FIXED_STOP_LOSS_PCT)
NORMAL_TP_FRACTIONS = (0.30, 0.70)
NORMAL_PLANNED_WEIGHTED_RR = sum(r * f for r, f in zip(NORMAL_TP_RR, NORMAL_TP_FRACTIONS))
# Apply the same execution ladder to squeeze entries; event classification does
# not silently change the user's requested profit-taking policy.
SQUEEZE_TP_RR = NORMAL_TP_RR
SQUEEZE_TP_FRACTIONS = NORMAL_TP_FRACTIONS
SQUEEZE_PLANNED_WEIGHTED_RR = NORMAL_PLANNED_WEIGHTED_RR

# Legacy 4H directional-zone veto. Production disables this in favor of the
# TP1-room check below, which judges whether an opposing zone obstructs TP1.
SR_4H_DIRECTIONAL_GATE_ENABLED = os.environ.get("SR_4H_DIRECTIONAL_GATE_ENABLED", "true").strip().lower() == "true"

# Opposing-zone/TP1-room check, sourced from the same 4H Futures snapshot.
AJAY_SR_ROOM_ENABLED = os.environ.get("AJAY_SR_ROOM_ENABLED", "false").lower() == "true"
AJAY_SR_ROOM_MODE = os.environ.get("AJAY_SR_ROOM_MODE", "shadow").strip().lower()
if AJAY_SR_ROOM_MODE not in {"off", "shadow", "enforce"}:
    AJAY_SR_ROOM_MODE = "shadow"
AJAY_SR_REQUIRE_DATA = os.environ.get("AJAY_SR_REQUIRE_DATA", "false").lower() == "true"

# v14.45 uses bounded VST execution by default.
_EXECUTION_MODE_HINT = os.environ.get("EXECUTION_MODE", os.environ.get("BINGX_ENV", "vst")).strip().lower()
_RESEARCH_UNLIMITED_ENTRY_MODES = {"vst", "test", "demo", "simulated"}
# Explicit operator policy wins over the sandbox default. When unlimited mode is
# selected, the downstream normalization below still guarantees that caps stay off.
RESEARCH_UNLIMITED_ENTRIES = os.environ.get(
    "RESEARCH_UNLIMITED_ENTRIES",
    "false",
).strip().lower() == "true"
PORTFOLIO_CAP_ENABLED = os.environ.get(
    "PORTFOLIO_CAP_ENABLED",
    "false" if RESEARCH_UNLIMITED_ENTRIES else "true",
).strip().lower() == "true"
MAX_TRADES = int(os.environ.get("MAX_TRADES_PER_CYCLE", "0" if RESEARCH_UNLIMITED_ENTRIES else "3"))
# Explicit research-unlimited mode overrides conflicting cap variables.
if RESEARCH_UNLIMITED_ENTRIES:
    PORTFOLIO_CAP_ENABLED = False
    MAX_TRADES = 0
# Symbol cooldowns are opt-in restrictions, disabled by default for research runs.
SYMBOL_ENTRY_COOLDOWN_MIN = float(os.environ.get("SYMBOL_ENTRY_COOLDOWN_MIN", "0" if RESEARCH_UNLIMITED_ENTRIES else "15"))
SQUEEZE_SYMBOL_ENTRY_COOLDOWN_MIN = float(os.environ.get("SQUEEZE_SYMBOL_ENTRY_COOLDOWN_MIN", "0" if RESEARCH_UNLIMITED_ENTRIES else "45"))
# Research-unlimited means no hidden time- or loss-based re-entry throttles either.
# Strategy vetoes and exchange-state safety checks remain in force.
if RESEARCH_UNLIMITED_ENTRIES:
    SYMBOL_ENTRY_COOLDOWN_MIN = 0.0
    SQUEEZE_SYMBOL_ENTRY_COOLDOWN_MIN = 0.0
    SYMBOL_LOSS_COOLDOWN_MIN = 0.0
    SYMBOL_MAX_CONSECUTIVE_LOSSES = 0
    SYMBOL_QUARANTINE_MIN = 0.0
# Funding values are in percentage points as parsed from Coinalyze
# (e.g. 0.05 == +0.05%, -0.05 == -0.05%).
MAX_SHORT_SQUEEZE_ADVERSE_FUNDING = float(os.environ.get("MAX_SHORT_SQUEEZE_ADVERSE_FUNDING", "-0.10"))
MAX_LONG_SQUEEZE_ADVERSE_FUNDING = float(os.environ.get("MAX_LONG_SQUEEZE_ADVERSE_FUNDING", "0.10"))
EXTREME_SHORT_FUNDING = float(os.environ.get("EXTREME_SHORT_FUNDING", "-0.50"))
EXTREME_LONG_FUNDING = float(os.environ.get("EXTREME_LONG_FUNDING", "0.50"))
FUNDING_REQUIRED = os.environ.get("FUNDING_REQUIRED", "false").strip().lower() == "true"
MAX_TRIGGER_TO_ORDER_DELAY_MIN = float(os.environ.get("MAX_TRIGGER_TO_ORDER_DELAY_MIN", "8"))
DIVERGENCE_POST_CONFIRM_MAX_AGE_MIN = float(os.environ.get("MAX_DIVERGENCE_POST_CONFIRM_AGE_MIN", os.environ.get("MAX_DIVERGENCE_FORMATION_AGE_MIN", "45")))
MA_COMPRESSION_RETEST_MAX_DELAY_MIN = float(os.environ.get("MA_COMPRESSION_RETEST_MAX_DELAY_MIN", "120"))
BREAKOUT_MOMENTUM_RETEST_MAX_DELAY_MIN = float(os.environ.get("BREAKOUT_MOMENTUM_RETEST_MAX_DELAY_MIN", "90"))
VOLATILITY_SQUEEZE_RETEST_MAX_DELAY_MIN = float(os.environ.get("VOLATILITY_SQUEEZE_RETEST_MAX_DELAY_MIN", "60"))
ORDER_BLOCK_RETEST_MAX_DELAY_MIN = float(os.environ.get("ORDER_BLOCK_RETEST_MAX_DELAY_MIN", "120"))
BREAKER_BLOCK_RETEST_MAX_DELAY_MIN = float(os.environ.get("BREAKER_BLOCK_RETEST_MAX_DELAY_MIN", "120"))
MITIGATION_BLOCK_RETEST_MAX_DELAY_MIN = float(os.environ.get("MITIGATION_BLOCK_RETEST_MAX_DELAY_MIN", "120"))
SFP_RETEST_MAX_DELAY_MIN = float(os.environ.get("SFP_RETEST_MAX_DELAY_MIN", "60"))
# LIQUIDITY_SWEEP emits requires_retest=True but had no window entry, so it fell
# back to MAX_TRIGGER_DELAY (30 min) -- two 15m candidate bars against the 4-8
# every other retest engine gets. 60 min matches its nearest sibling, SFP.
LIQUIDITY_SWEEP_RETEST_MAX_DELAY_MIN = float(os.environ.get("LIQUIDITY_SWEEP_RETEST_MAX_DELAY_MIN", "60"))
LIQUIDATION_CASCADE_FVG_RETEST_MAX_DELAY_MIN = float(os.environ.get("LIQUIDATION_CASCADE_FVG_RETEST_MAX_DELAY_MIN", "90"))
CRT_RETEST_MAX_DELAY_MIN = float(os.environ.get("CRT_RETEST_MAX_DELAY_MIN", "60"))
REQUIRE_4H_CONTEXT_FOR_1H = os.environ.get("REQUIRE_4H_CONTEXT_FOR_1H", "true").lower() == "true"
ENABLE_DIVERGENCE_ENGINE = os.environ.get("ENABLE_DIVERGENCE_ENGINE", "true").lower() == "true"
DIVERGENCE_SHADOW_ONLY = os.environ.get("DIVERGENCE_SHADOW_ONLY", "false").lower() == "true"
DIVERGENCE_SHADOW_STATE = DATA / "divergence_shadow_trades.json"
MAX_PRE_ORDER_DRIFT_REJECTIONS = max(1, int(os.environ.get("MAX_PRE_ORDER_DRIFT_REJECTIONS", "3")))
MAX_CROSS_EXCHANGE_DRIFT_REJECTIONS = max(1, int(os.environ.get("MAX_CROSS_EXCHANGE_DRIFT_REJECTIONS", "3")))
MAX_SR_DATA_REJECTIONS = max(1, int(os.environ.get("MAX_SR_DATA_REJECTIONS", "3")))
CROSS_EXCHANGE_PRICE_GUARD_ENABLED = os.environ.get("CROSS_EXCHANGE_PRICE_GUARD_ENABLED", "true").lower() == "true"
MAX_CROSS_EXCHANGE_DRIFT_PCT = float(os.environ.get("MAX_CROSS_EXCHANGE_DRIFT_PCT", "1.00"))
ENABLE_MACD_4H_ENGINE = os.environ.get("ENABLE_MACD_4H_ENGINE", "true").lower() == "true"
ENABLE_MA_COMPRESSION_ENGINE = os.environ.get("ENABLE_MA_COMPRESSION_ENGINE", "true").lower() == "true"
ENABLE_BREAKOUT_MOMENTUM_ENGINE = os.environ.get("ENABLE_BREAKOUT_MOMENTUM_ENGINE", "true").lower() == "true"
ENABLE_DONCHIAN_RETEST_ENGINE = os.environ.get("ENABLE_DONCHIAN_RETEST_ENGINE", "true").lower() == "true"
ENABLE_LIQUIDITY_SWEEP_ENGINE = os.environ.get("ENABLE_LIQUIDITY_SWEEP_ENGINE", "true").lower() == "true"
ENABLE_EMA_PULLBACK_ENGINE = os.environ.get("ENABLE_EMA_PULLBACK_ENGINE", "true").lower() == "true"
ENABLE_ORDER_BLOCK_ENGINE = os.environ.get("ENABLE_ORDER_BLOCK_ENGINE", "true").lower() == "true"
ENABLE_BREAKER_BLOCK_ENGINE = os.environ.get("ENABLE_BREAKER_BLOCK_ENGINE", "true").lower() == "true"
ENABLE_MITIGATION_BLOCK_ENGINE = os.environ.get("ENABLE_MITIGATION_BLOCK_ENGINE", "true").lower() == "true"
ENABLE_MITIGATION_BLOCK_BULLISH_ENGINE = os.environ.get("ENABLE_MITIGATION_BLOCK_BULLISH_ENGINE", "true").lower() == "true"
ENABLE_SFP_ENGINE = os.environ.get("ENABLE_SFP_ENGINE", "true").lower() == "true"
ENABLE_LIQUIDATION_CASCADE_FVG_ENGINE = os.environ.get("ENABLE_LIQUIDATION_CASCADE_FVG_ENGINE", "true").lower() == "true"
ENABLE_CRT_ENGINE = os.environ.get("ENABLE_CRT_ENGINE", "true").lower() == "true"
ENABLE_LIQUIDATION_SQUEEZE_ENGINE = os.environ.get("LIQ_SQUEEZE_ENGINE_ENABLED", "true").lower() == "true"
# Volatility squeeze release is a separate event family from liquidation squeeze.
# Keep existing behavior by default while exposing an explicit per-engine switch.
ENABLE_VOLATILITY_SQUEEZE_ENGINE = os.environ.get("ENABLE_VOLATILITY_SQUEEZE_ENGINE", "true").strip().lower() == "true"
MAX_ACTIVE_TRADES = int(os.environ.get("MAX_ACTIVE_TRADES", "62"))
MAX_ACTIVE_LONGS = int(os.environ.get("MAX_ACTIVE_LONGS", "31"))
MAX_ACTIVE_SHORTS = int(os.environ.get("MAX_ACTIVE_SHORTS", "31"))
# Do not merely disable the cap flag: normalise the numeric caps too so telemetry,
# future refactors, and deployment overrides cannot re-introduce caps in research.
if RESEARCH_UNLIMITED_ENTRIES:
    MAX_ACTIVE_TRADES = 0
    MAX_ACTIVE_LONGS = 0
    MAX_ACTIVE_SHORTS = 0
EXECUTION_MODE = _EXECUTION_MODE_HINT
POSITION_MODE = os.environ.get("BINGX_POSITION_MODE", "HEDGE").strip().upper()

EXPECTED_EVENT_ENGINES = {
    "DIVERGENCE", "VOLATILITY_SQUEEZE", "MACD_4H", "MA_COMPRESSION",
    "BREAKOUT_MOMENTUM", "DONCHIAN_RETEST", "LIQUIDITY_SWEEP", "EMA_PULLBACK",
    "ORDER_BLOCK", "BREAKER_BLOCK", "MITIGATION_BLOCK", "SFP",
    "LIQUIDATION_CASCADE_FVG", "CRT", "VOLUME_PROFILE_DIVERGENCE", "HARMONIC_PATTERN",
}


VALID_EXECUTION_MODES = {
    "vst", "test", "demo", "simulated",
    "live", "prod", "production", "prod-live",
}
VST_EXECUTION_MODES = {"vst", "test", "demo", "simulated"}
LIVE_EXECUTION_MODES = {"live", "prod", "production", "prod-live"}
BINGX_VST_BASE_URL = "https://open-api-vst.bingx.com"
BINGX_LIVE_BASE_URL = "https://open-api.bingx.com"


def _validate_execution_config() -> tuple[bool, str]:
    if not EXECUTION_ENABLED:
        return True, "EXECUTION_DISABLED"
    if not API_KEY or not SECRET_KEY:
        return False, "BINGX credentials are missing while EXECUTION_ENABLED=true"

    mode = str(EXECUTION_MODE or "vst").strip().lower()
    base = str(BASE_URL or "").strip().lower().rstrip("/")

    if mode not in VALID_EXECUTION_MODES:
        return False, f"Unsupported EXECUTION_MODE={mode!r}"

    if mode in VST_EXECUTION_MODES and base != BINGX_VST_BASE_URL:
        return False, (
            f"EXECUTION_MODE={mode} requires BingX VST base URL "
            f"{BINGX_VST_BASE_URL}, got {BASE_URL!r}"
        )

    if mode in LIVE_EXECUTION_MODES:
        if base != BINGX_LIVE_BASE_URL:
            return False, (
                f"EXECUTION_MODE={mode} requires BingX live base URL "
                f"{BINGX_LIVE_BASE_URL}, got {BASE_URL!r}"
            )
        if os.environ.get("ALLOW_LIVE_TRADING", "false").strip().lower() != "true":
            return False, "Live execution requires explicit ALLOW_LIVE_TRADING=true"

    if POSITION_MODE != "HEDGE":
        return False, f"This engine requires BINGX_POSITION_MODE=HEDGE, got {POSITION_MODE!r}"

    exchange_mode = get_position_mode()
    if exchange_mode.get("status") != "ok":
        return False, f"Cannot verify BingX position mode: {exchange_mode.get('error', 'unknown error')}"
    if exchange_mode.get("mode") != "HEDGE":
        return False, f"This engine requires BingX Hedge Mode; exchange reports {exchange_mode.get('mode')!r}"

    return True, "OK"


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _save_json_atomic(path: Path, obj: Any) -> None:
    """Durably replace a JSON state file.

    Scheduler state and the event cache are recovery state.  Write the complete
    temporary file, flush it to disk, atomically replace the destination, then
    fsync the parent directory so the rename itself is durable as well.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    safe_obj = _journal_safe(obj)
    payload = json.dumps(safe_obj, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            # Directory fsync is an additional durability barrier.  The atomic
            # rename above remains the portability baseline on systems where
            # opening/fsyncing the directory is unavailable.
            pass
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _completed_bucket(interval_ms: int, now_ms: int, grace_min: float) -> int:
    adjusted = max(0, int(now_ms - grace_min * 60_000))
    return (adjusted // interval_ms) - 1


def _load_recent_successful_entries(path: Path, now_ms: int, cooldown_min: float) -> dict[str, int]:
    """Return the latest confirmed open or close timestamp per symbol.

    Only real opened states count; OPEN_FAILED / protection failures without a
    confirmed position are deliberately ignored. A confirmed close also starts
    the configured re-entry cooldown, matching the runtime policy.
    """
    if cooldown_min <= 0 or not path.exists():
        return {}
    cutoff = now_ms - int(cooldown_min * 60_000)
    latest: dict[str, int] = {}
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("record_type") == "TRADE_CLOSE":
                    symbol = str(obj.get("symbol") or "").strip().upper()
                    if not symbol:
                        continue
                    closed_ts = int(_safe_float(obj.get("closed_ts"), 0.0))
                    if closed_ts >= cutoff and closed_ts <= now_ms:
                        latest[symbol] = max(latest.get(symbol, 0), closed_ts)
                    continue

                if obj.get("record_type") != "TRADE_OPEN":
                    continue
                result = obj.get("result") if isinstance(obj.get("result"), dict) else {}
                execution = obj.get("execution") if isinstance(obj.get("execution"), dict) else {}
                status = str(execution.get("status") or result.get("status") or "").lower()
                position = result.get("position") if isinstance(result.get("position"), dict) else {}
                qty = abs(_safe_float(position.get("positionAmt"), 0.0))
                if status not in {
                    "opened_protected", "opened_protection_check_required", "opened_protection_failed",
                    "reconciled_adopted",
                } or qty <= 0:
                    continue
                symbol = str(obj.get("symbol") or "").strip().upper()
                if not symbol:
                    continue
                ts = int(_safe_float(obj.get("ts"), 0.0))
                if ts >= cutoff and ts <= now_ms:
                    latest[symbol] = max(latest.get(symbol, 0), ts)
    except OSError as exc:
        log.warning("[EXECUTION] Failed to inspect recent entries: %s", exc)
    return latest


def _symbol_on_cooldown(symbol: str, latest_entries: dict[str, int], now_ms: int, cooldown_min: float) -> bool:
    if cooldown_min <= 0 or not isinstance(latest_entries, dict):
        return False
    wanted = canonical_contract_symbol(symbol)
    if not wanted:
        return False
    # Journals can contain either a display/legacy alias (e.g. LIT) or the
    # canonical exchange symbol (LIGHTER-USDT). Compare canonical identities
    # rather than raw ticker strings so an adopted orphan cannot bypass cooldown.
    timestamps = [
        _safe_float(ts, 0.0)
        for recorded_symbol, ts in latest_entries.items()
        if canonical_contract_symbol(recorded_symbol) == wanted
    ]
    ts = max(timestamps, default=0.0)
    if ts <= 0:
        return False
    return now_ms - int(ts) < int(cooldown_min * 60_000)


def _mark_local_position_state(
    current_open_positions: dict[tuple[str, str], bool],
    current_positions: dict[tuple[str, str], dict],
    position: dict | None,
    symbol: str,
    direction: str,
) -> None:
    """Immediately update the in-cycle position snapshot after a successful fill."""
    if isinstance(position, dict):
        bx_symbol = str(position.get("symbol") or to_bx_symbol(symbol) or "").upper()
        qty = _safe_float(position.get("positionAmt"), 0.0)
        if bx_symbol and qty > 0:
            key = (bx_symbol, str(direction).upper())
            current_open_positions[key] = True
            current_positions[key] = dict(position)


def _btc_regime_snapshot(btc_1h_df) -> dict[str, Any]:
    """BTC state at decision time, so regime can be analysed instead of guessed.

    check_btc_regime consumed this and threw it away; btc_corr7d is a 7-day
    correlation, not a regime, and must not be substituted for it.
    """
    out: dict[str, Any] = {"btc_chg_1h_pct": None, "btc_chg_4h_pct": None,
                           "btc_close": None, "btc_available": False}
    try:
        if btc_1h_df is None or len(btc_1h_df) < 5 or "close" not in btc_1h_df.columns:
            return out
        close = pd.to_numeric(btc_1h_df["close"], errors="coerce")
        last, prev_1h, prev_4h = float(close.iloc[-1]), float(close.iloc[-2]), float(close.iloc[-5])
        if (
            not all(math.isfinite(value) for value in (last, prev_1h, prev_4h))
            or last <= 0
            or prev_1h <= 0
            or prev_4h <= 0
        ):
            return out
        out.update({
            "btc_close": last,
            "btc_chg_1h_pct": (last - prev_1h) / prev_1h * 100.0,
            "btc_chg_4h_pct": (last - prev_4h) / prev_4h * 100.0,
            "btc_available": True,
        })
    except Exception:
        return out
    return out


def _journal_safe(value: Any, *, _depth: int = 0) -> Any:
    """Convert market/event telemetry to bounded JSON-safe values."""
    if _depth > 8:
        return "<max-depth>"
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _journal_safe(item, _depth=_depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_journal_safe(item, _depth=_depth + 1) for item in value]
    # CoinalyzeRow and other market telemetry models are dataclasses. Convert
    # them before the string fallback so every field (including nested `raw`)
    # remains queryable in JSONL. Do not use str(value)[:500] for structured data.
    if is_dataclass(value) and not isinstance(value, type):
        try:
            return {
                field.name: _journal_safe(getattr(value, field.name), _depth=_depth + 1)
                for field in dataclass_fields(value)
            }
        except Exception:
            pass
    if hasattr(value, "_asdict"):
        try:
            return _journal_safe(value._asdict(), _depth=_depth + 1)
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return _journal_safe(value.item(), _depth=_depth + 1)
        except Exception:
            pass
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)[:500]


def _candidate_identifier(
    event_id: Any, symbol: str, event_type: str, direction: str,
    detected_at: Any, cycle_ts: int,
) -> str:
    """Stable for one candidate evaluation, but distinct across scanner cycles."""
    identity = str(event_id or "") or "|".join((str(symbol), str(event_type), str(direction), str(detected_at or "")))
    digest = hashlib.sha256(f"{identity}|{int(cycle_ts)}".encode("utf-8")).hexdigest()[:24].upper()
    return f"CAND_{digest}"


def _record_candidate_decision(
    *, candidate_id: str, event_id: Any, symbol: str, direction: str,
    event_type: str, timeframe: str, stage: str, decision: str,
    reason: str | None = None, evaluation_ts: int | None = None, **details: Any,
) -> None:
    """Write one append-only candidate decision; telemetry failures never gate trading."""
    payload = {
        "record_type": "CANDIDATE_FILTER_DECISION",
        "app_version": APP_VERSION,
        "candidate_id": candidate_id,
        "event_id": event_id,
        "symbol": symbol,
        "direction": direction or None,
        "event_type": event_type or None,
        "timeframe": timeframe or None,
        "stage": stage,
        "decision": decision,
        "reason": reason,
        "evaluation_ts": int(evaluation_ts or time.time() * 1000),
        **details,
    }
    try:
        record_action(_journal_safe(payload))
    except Exception as exc:
        log.warning("[CANDIDATE_JOURNAL] write failed candidate_id=%s stage=%s decision=%s: %s", candidate_id, stage, decision, exc)


def _entry_context(row: Any, ev: dict, btc_regime: dict[str, Any]) -> dict[str, Any]:
    """Freeze every regime input that the filters used but never journaled."""
    fact = ev.get("event_fact") if isinstance(ev.get("event_fact"), dict) else {}
    def _num(name):
        return finite_number(getattr(row, name, None))
    return {
        **btc_regime,
        "fr_oiw": _num("fr_oiw"),
        "pfr_oiw": _num("pfr_oiw"),
        "oi": _num("oi"),
        "oi_chg24_pct": _num("oi_chg24_pct"),
        "oi_chg24_status": "KNOWN" if _num("oi_chg24_pct") is not None else "UNKNOWN",
        "oi_chg4h_pct": _num("oi_chg4h_pct"),
        "price_chg24": _num("price_chg24"),
        "previous_funding_time_ms": _num("previous_funding_time_ms"),
        "next_funding_time_ms": _num("next_funding_time_ms"),
        "volume24": _num("volume24"),
        "cvd24": _num("cvd24"),
        "ls_accounts": _num("ls_accounts"),
        "liq_long24": _num("liq_long24"),
        "liq_short24": _num("liq_short24"),
        "btc_corr7d": _num("btc_corr7d"),
        "htf_trend": fact.get("htf_trend"),
        "htf_trend_ok": fact.get("htf_trend_ok"),
        "context_source": fact.get("context_source"),
    }


def _is_divergence_event(ev: dict) -> bool:
    """Engine identity is authoritative; event_type carries the indicator subtype.

    Divergence events are emitted as REGULAR_/HIDDEN_<INDICATOR> (e.g.
    REGULAR_BULLISH_RSI), never as the literal string "DIVERGENCE". Comparing
    event_type to "DIVERGENCE" matched nothing, which silently disabled
    DIVERGENCE_SHADOW_ONLY and ENABLE_DIVERGENCE_ENGINE.
    """
    fact = ev.get("event_fact") if isinstance(ev.get("event_fact"), dict) else {}
    if str(fact.get("engine") or "").upper() == "DIVERGENCE":
        return True
    return str(ev.get("event_type") or "").upper().startswith(("REGULAR_", "HIDDEN_"))


def _is_liquidation_squeeze_event(event_type: str) -> bool:
    return str(event_type or "").upper() in {"SHORT_SQUEEZE", "LONG_SQUEEZE"}


def _is_volatility_squeeze_event(event_type: str) -> bool:
    return str(event_type or "").upper() == "VOLATILITY_SQUEEZE_RELEASE"


def _is_squeeze_event(event_type: str) -> bool:
    return _is_liquidation_squeeze_event(event_type) or _is_volatility_squeeze_event(event_type)


def _event_trigger_max_delay_min(ev: dict) -> float:
    fact = ev.get("event_fact") if isinstance(ev.get("event_fact"), dict) else {}
    engine = str(fact.get("engine") or "").upper()
    event_type = str(ev.get("event_type") or "").upper()
    if engine == "MA_COMPRESSION":
        return MA_COMPRESSION_RETEST_MAX_DELAY_MIN
    if engine == "BREAKOUT_MOMENTUM":
        return BREAKOUT_MOMENTUM_RETEST_MAX_DELAY_MIN
    if engine == "DONCHIAN_RETEST":
        return float(os.environ.get("DONCHIAN_RETEST_MAX_DELAY_MIN", "120"))
    if engine == "EMA_PULLBACK":
        return float(os.environ.get("EMA_PULLBACK_RETEST_MAX_DELAY_MIN", "120"))
    if engine == "ORDER_BLOCK":
        return ORDER_BLOCK_RETEST_MAX_DELAY_MIN
    if engine == "BREAKER_BLOCK":
        return BREAKER_BLOCK_RETEST_MAX_DELAY_MIN
    if engine == "MITIGATION_BLOCK":
        return MITIGATION_BLOCK_RETEST_MAX_DELAY_MIN
    if engine == "SFP":
        return SFP_RETEST_MAX_DELAY_MIN
    if engine == "LIQUIDITY_SWEEP":
        return LIQUIDITY_SWEEP_RETEST_MAX_DELAY_MIN
    if engine == "LIQUIDATION_CASCADE_FVG":
        return LIQUIDATION_CASCADE_FVG_RETEST_MAX_DELAY_MIN
    if engine == "CRT":
        return CRT_RETEST_MAX_DELAY_MIN
    if event_type == "VOLATILITY_SQUEEZE_RELEASE":
        return VOLATILITY_SQUEEZE_RETEST_MAX_DELAY_MIN
    return MAX_TRIGGER_DELAY


def _needs_signal_revision(event_type):
    kind = str(event_type or "").upper()
    return (kind.startswith(("MITIGATION_BLOCK_", "ORDER_BLOCK_", "BREAKER_BLOCK_",
                             "LIQUIDATION_CASCADE_FVG_", "MACD_4H_"))
            or kind.endswith("_BINGX_CVD")
            or kind in {"LONG_SQUEEZE", "SHORT_SQUEEZE"})


def _event_max_age_min(ev: dict) -> float:
    if ev.get("event_type") in ze.SIDES:
        return min(15, MAX_TRIGGER_TO_ORDER_DELAY_MIN)
    fact = ev.get("event_fact") if isinstance(ev.get("event_fact"), dict) else {}
    if _event_uses_15m_retest(ev):
        # Keep the source event alive through the full retest window AND the
        # configured period in which the final eligible 15m close can still be
        # evaluated/traded.  Retest diagnostics use inclusive close-time
        # boundaries (delay <= max_delay), while the last candle is only
        # available after its close.  Without this buffer, an event whose last
        # eligible candle closes exactly at max_delay expires before that
        # candle can be read.  The separate trigger-freshness check below still
        # rejects a candle once it is older than MAX_TRIGGER_TO_ORDER_DELAY_MIN.
        retest_window_min = _event_trigger_max_delay_min(ev)
        trigger_freshness_buffer_min = max(0.0, float(MAX_TRIGGER_TO_ORDER_DELAY_MIN))
        return max(float(MAX_AGE), retest_window_min + trigger_freshness_buffer_min)
    event_type = str(ev.get("event_type") or "").upper()
    if "REGULAR_" in event_type or "HIDDEN_" in event_type:
        return max(float(MAX_AGE), DIVERGENCE_POST_CONFIRM_MAX_AGE_MIN)
    return float(MAX_AGE)


def _event_is_fresh(ev: dict, now_ms: int, max_age_min: int) -> bool:
    try:
        ts = int(ev.get("timestamps", {}).get("detected_at_ts", 0) or 0)
    except (TypeError, ValueError):
        return False
    age_min = (now_ms - ts) / 60_000.0
    return 0 <= age_min <= max_age_min


def _divergence_post_confirmation_age(ev: dict, now_ms: int) -> tuple[bool, float, float, float]:
    """Return timing validity plus confirmation lag, formation age and post-confirm age."""
    try:
        pivot2_ts = int(ev.get("timestamps", {}).get("pivot_2_ts", 0) or 0)
        confirm_ts = int(ev.get("timestamps", {}).get("detected_at_ts", 0) or 0)
    except (TypeError, ValueError):
        return False, float("inf"), float("inf"), float("inf")
    if pivot2_ts <= 0 or confirm_ts <= 0:
        return False, float("inf"), float("inf"), float("inf")
    confirmation_lag = (confirm_ts - pivot2_ts) / 60_000.0
    formation_age = (now_ms - pivot2_ts) / 60_000.0
    post_confirmation_age = (now_ms - confirm_ts) / 60_000.0
    valid = confirmation_lag >= 0 and post_confirmation_age >= 0
    return valid, formation_age, post_confirmation_age, confirmation_lag


def _ensure_action_journal_safe() -> Path | None:
    """Rotate an oversized action journal before any exchange-side work."""
    return rotate_jsonl_gzip(
        ACTIONS,
        threshold_bytes=ACTION_JOURNAL_ROTATE_BYTES,
    )


def _iter_action_records() -> Any:
    """Yield valid action rows from compressed history and the active JSONL.

    Archive history plus the active journal is the logical actions stream. The
    only suppressed overlap is an exact archive/active duplicate caused by a
    process stopping after installing a verified archive but before clearing the
    active file.
    """
    archive_dir = ACTIONS.parent / "archive"
    archive_paths = sorted(archive_dir.glob("actions-*.jsonl.gz")) if archive_dir.exists() else []
    for archive_path in archive_paths:
        for obj in iter_gzip_jsonl_dicts(archive_path):
            yield obj

    if ACTIONS.exists():
        if archive_paths and _active_is_latest_archive(ACTIONS, archive_dir):
            log.warning("[ACTION_JOURNAL] Active journal exactly matches latest archive; skipping duplicate copy")
            return
        for obj in iter_jsonl_dicts(ACTIONS):
            yield obj


def _action_index_add_row(row: dict, successful_telegram_ids: set[str], journaled_cache_candidate_ids: set[str]) -> None:
    event_id = row.get("event_id")
    if event_id and bool(row.get("telegram_sent")):
        successful_telegram_ids.add(str(event_id))
    if row.get("record_type") == "CANDIDATE_FILTER_DECISION" and row.get("stage") == "EVENT_CACHE_RECONCILIATION":
        candidate_id = row.get("candidate_id")
        if candidate_id:
            journaled_cache_candidate_ids.add(str(candidate_id))


def _consume_action_jsonl_bytes(payload: bytes, successful_telegram_ids: set[str], journaled_cache_candidate_ids: set[str]) -> None:
    """Index complete JSONL records; malformed rows match journal-reader behavior."""
    for raw_line in payload.splitlines():
        if not raw_line.strip():
            continue
        try:
            row = json.loads(raw_line.decode("utf-8", errors="replace"))
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(row, dict):
            _action_index_add_row(row, successful_telegram_ids, journaled_cache_candidate_ids)


def _load_action_journal_index() -> tuple[set[str], set[str]]:
    """Load action-derived indexes incrementally, decompressing each archive once.

    GZIP archives are immutable. Their names, sizes and mtimes are checkpointed
    after a complete CRC-checked read. The active JSONL is consumed only from its
    previous complete-line byte offset. If the index is missing/corrupt, an
    archive changes/disappears, or the active prefix no longer matches, the index
    is rebuilt from source-of-truth journals. A failed source read is not
    checkpointed, so the next run retries rather than silently losing history.
    """
    archive_dir = ACTIONS.parent / "archive"
    archive_paths = sorted(archive_dir.glob("actions-*.jsonl.gz")) if archive_dir.exists() else []
    current_archive_meta = {
        path.name: {"size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in archive_paths
    }

    raw_state = _load_json(ACTION_INDEX, None)
    state_valid = (
        isinstance(raw_state, dict)
        and raw_state.get("version") == 1
        and isinstance(raw_state.get("archives"), dict)
        and isinstance(raw_state.get("successful_telegram_ids"), list)
        and isinstance(raw_state.get("journaled_cache_candidate_ids"), list)
        and isinstance(raw_state.get("active_offset"), int)
        and raw_state.get("active_offset", -1) >= 0
        and isinstance(raw_state.get("active_prefix_sha256"), str)
    )

    rebuild = not state_valid
    if state_valid:
        old_meta = raw_state["archives"]
        # Missing or mutated immutable archive means the compact index is stale.
        if set(old_meta) - set(current_archive_meta):
            rebuild = True
        else:
            for name, meta in old_meta.items():
                if not isinstance(meta, dict) or meta != current_archive_meta.get(name):
                    rebuild = True
                    break
        # A newly-installed archive is the durable replacement for the previous
        # active journal during rotation. Reset only the active offset; its prior
        # rows will be re-read from that new archive. Without a new archive, a
        # changed active prefix means unexplained truncation/rewrite and requires
        # a complete rebuild to discard stale active-only IDs.
        if not rebuild and ACTIONS.exists():
            old_offset = int(raw_state["active_offset"])
            new_archive_exists = any(name not in old_meta for name in current_archive_meta)
            active_size = ACTIONS.stat().st_size
            active_prefix_changed = old_offset > active_size
            if not active_prefix_changed and old_offset > 0:
                with ACTIONS.open("rb") as stream:
                    stream.seek(max(0, old_offset - 128))
                    prefix = stream.read(min(128, old_offset))
                active_prefix_changed = hashlib.sha256(prefix).hexdigest() != raw_state["active_prefix_sha256"]
            if active_prefix_changed:
                if new_archive_exists:
                    raw_state = dict(raw_state)
                    raw_state["active_offset"] = 0
                    raw_state["active_prefix_sha256"] = ""
                else:
                    rebuild = True

    if rebuild:
        successful_telegram_ids: set[str] = set()
        journaled_cache_candidate_ids: set[str] = set()
        indexed_archives: dict[str, dict[str, int]] = {}
        active_offset = 0
        active_prefix_sha256 = ""
        archives_to_read = archive_paths
        log.info("[ACTION_JOURNAL] Rebuilding incremental action index from source journals")
    else:
        successful_telegram_ids = {str(x) for x in raw_state["successful_telegram_ids"] if x}
        journaled_cache_candidate_ids = {str(x) for x in raw_state["journaled_cache_candidate_ids"] if x}
        indexed_archives = dict(raw_state["archives"])
        active_offset = int(raw_state["active_offset"])
        active_prefix_sha256 = raw_state["active_prefix_sha256"]
        archives_to_read = [p for p in archive_paths if p.name not in indexed_archives]

    # Read only newly-created archives. gzip.open is consumed to EOF so CRC/trailer
    # validation completes before the archive is marked as indexed.
    for archive_path in archives_to_read:
        before = archive_path.stat()
        try:
            with gzip.open(archive_path, "rt", encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    if isinstance(row, dict):
                        _action_index_add_row(row, successful_telegram_ids, journaled_cache_candidate_ids)
        except (OSError, EOFError, gzip.BadGzipFile) as exc:
            raise OSError(f"cannot build action index from archive {archive_path.name}: {exc}") from exc
        after = archive_path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OSError(f"action archive changed while indexing: {archive_path.name}")
        indexed_archives[archive_path.name] = {
            "size": after.st_size,
            "mtime_ns": after.st_mtime_ns,
        }

    # Recover active-file rotation/truncation by validating the byte immediately
    # before the saved offset. Only complete newline-terminated records are indexed.
    if ACTIONS.exists():
        active_stat = ACTIONS.stat()
        active_size = active_stat.st_size
        if active_offset > active_size:
            active_offset = 0
            active_prefix_sha256 = ""
        elif active_offset > 0:
            with ACTIONS.open("rb") as stream:
                stream.seek(max(0, active_offset - 128))
                prefix = stream.read(min(128, active_offset))
            if hashlib.sha256(prefix).hexdigest() != active_prefix_sha256:
                active_offset = 0
                active_prefix_sha256 = ""

        with ACTIONS.open("rb") as stream:
            stream.seek(active_offset)
            appended = stream.read()
        last_newline = appended.rfind(b"\n")
        complete_payload = appended[: last_newline + 1] if last_newline >= 0 else b""
        _consume_action_jsonl_bytes(
            complete_payload, successful_telegram_ids, journaled_cache_candidate_ids,
        )
        new_offset = active_offset + len(complete_payload)
        with ACTIONS.open("rb") as stream:
            stream.seek(max(0, new_offset - 128))
            prefix = stream.read(min(128, new_offset))
        active_prefix_sha256 = hashlib.sha256(prefix).hexdigest() if new_offset else ""
        after_active = ACTIONS.stat()
        if (active_stat.st_size, active_stat.st_mtime_ns) != (after_active.st_size, after_active.st_mtime_ns):
            raise OSError("active action journal changed while building incremental index")
        active_offset = new_offset
    else:
        active_offset = 0
        active_prefix_sha256 = ""

    checkpoint = {
        "version": 1,
        "archives": indexed_archives,
        "active_offset": active_offset,
        "active_prefix_sha256": active_prefix_sha256,
        "successful_telegram_ids": sorted(successful_telegram_ids),
        "journaled_cache_candidate_ids": sorted(journaled_cache_candidate_ids),
        "updated_ts_ms": int(time.time() * 1000),
    }
    _save_json_atomic(ACTION_INDEX, checkpoint)
    return successful_telegram_ids, journaled_cache_candidate_ids


def _load_cached_events(
    now_ms: int | None = None,
    terminal_ids: set[str] | None = None,
    *,
    journaled_candidate_ids: set[str] | None = None,
) -> list[dict]:
    """Load live event cache and reconcile it from the durable event journal.

    The journal is the source of truth; the JSON cache is only a derived working
    set.  Reconciliation makes a crash after journal append but before cache save
    recoverable on the next run.
    """
    data = _load_json(EVENT_CACHE, {})
    cached = data.get("events", []) if isinstance(data, dict) else []
    if now_ms is None:
        now_ms = int(time.time() * 1000)
    terminal_ids = {str(x) for x in (terminal_ids or set()) if x}
    # Apply terminal filtering to the persisted cache too, not only to events
    # recovered from EVENTS. Otherwise a cached terminal event survives until
    # expiry and needlessly re-enters the candidate loop each workflow cycle.
    events = [
        e for e in cached
        if isinstance(e, dict) and e.get("event_id") and str(e.get("event_id")) not in terminal_ids
    ]

    recovered: list[dict] = []
    if journaled_candidate_ids is None:
        already_journaled: set[str] = set()
        for action in _iter_action_records():
            if action.get("record_type") == "CANDIDATE_FILTER_DECISION" and action.get("stage") == "EVENT_CACHE_RECONCILIATION":
                already_journaled.add(str(action.get("candidate_id") or ""))
    else:
        already_journaled = {str(x) for x in journaled_candidate_ids if x}
    if EVENTS.exists():
        try:
            with EVENTS.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    eid = ev.get("event_id")
                    if not eid:
                        continue
                    if str(eid) in terminal_ids:
                        stale_reason = "EVENT_ALREADY_TERMINAL"
                    elif not _event_is_fresh(ev, now_ms, _event_max_age_min(ev)):
                        stale_reason = "EVENT_EXPIRED_BEFORE_EVALUATION"
                    else:
                        recovered.append(ev)
                        continue
                    timestamps = ev.get("timestamps") if isinstance(ev.get("timestamps"), dict) else {}
                    cache_candidate_id = _candidate_identifier(
                        eid, str(ev.get("symbol") or "<unknown>"), str(ev.get("event_type") or ""),
                        str(ev.get("direction") or ""), timestamps.get("detected_at_ts"), 0,
                    )
                    if cache_candidate_id not in already_journaled:
                        _record_candidate_decision(
                            candidate_id=cache_candidate_id, event_id=eid,
                            symbol=str(ev.get("symbol") or "<unknown>"),
                            direction=str(ev.get("direction") or ""),
                            event_type=str(ev.get("event_type") or ""),
                            timeframe=str(ev.get("timeframe") or ""),
                            stage="EVENT_CACHE_RECONCILIATION", decision="REJECTED",
                            reason=stale_reason, evaluation_ts=now_ms,
                            detected_at_ts=timestamps.get("detected_at_ts"),
                            raw_event=_journal_safe(ev),
                            max_age_min=_event_max_age_min(ev),
                        )
                        already_journaled.add(cache_candidate_id)
        except OSError as exc:
            log.warning("[EVENT_CACHE] Journal reconciliation read failed: %s", exc)

    return _merge_event_cache(events, recovered)


def _load_timeframe_scan_state() -> dict:
    """Load per-symbol/per-timeframe scan state with explicit failure telemetry.

    A missing or malformed state file is fail-safe for trading, but it must never
    be silent: returning ``symbols={}`` causes a full universe rescan. The caller
    therefore gets a structured empty state plus a log explaining why the state
    was not reusable.
    """
    if not TIMEFRAME_STATE.exists():
        log.warning("[SCAN_STATE] missing file path=%s; starting with empty state", TIMEFRAME_STATE)
        return {"version": 2, "symbols": {}}

    try:
        raw = json.loads(TIMEFRAME_STATE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        log.error("[SCAN_STATE] invalid JSON path=%s line=%d col=%d; starting empty state",
                  TIMEFRAME_STATE, exc.lineno, exc.colno)
        return {"version": 2, "symbols": {}}
    except OSError as exc:
        log.error("[SCAN_STATE] read failed path=%s error=%s; starting empty state",
                  TIMEFRAME_STATE, exc)
        return {"version": 2, "symbols": {}}

    if not isinstance(raw, dict):
        log.error("[SCAN_STATE] invalid root type=%s path=%s; starting empty state",
                  type(raw).__name__, TIMEFRAME_STATE)
        return {"version": 2, "symbols": {}}

    if raw.get("version") != 2:
        log.warning("[SCAN_STATE] unsupported version=%r path=%s; rebuilding per-symbol state",
                    raw.get("version"), TIMEFRAME_STATE)
        return {"version": 2, "symbols": {}}

    symbols = raw.get("symbols")
    if isinstance(symbols, dict):
        # Copy only the fields the scheduler owns; malformed per-symbol records
        # are handled individually by _symbol_scan_due and never suppress a scan.
        return {"version": 2, "symbols": symbols}

    # Legacy format used one bucket for the whole universe. Do not copy it to
    # symbols: doing so would hide newly discovered symbols. Start them from
    # scratch once, then persist their own last-scanned closed bar.
    log.warning("[SCAN_STATE] unsupported/legacy schema path=%s keys=%s; rebuilding per-symbol state",
                TIMEFRAME_STATE, sorted(str(k) for k in raw.keys())[:20])
    return {"version": 2, "symbols": {}}


def _save_timeframe_scan_state(state: dict) -> None:
    _save_json_atomic(TIMEFRAME_STATE, state)


def _symbol_scan_due(state: dict, symbol: str, timeframe: str, completed_bucket: int) -> bool:
    symbols = state.setdefault("symbols", {})
    rec = symbols.get(symbol)
    if not isinstance(rec, dict):
        return True
    last = rec.get(timeframe)
    try:
        return int(last) < completed_bucket
    except (TypeError, ValueError):
        return True


def _mark_symbol_scanned(state: dict, symbol: str, timeframe: str, completed_bucket: int) -> None:
    symbols = state.setdefault("symbols", {})
    rec = symbols.setdefault(symbol, {})
    rec[timeframe] = int(completed_bucket)
    rec["updated_ts"] = int(time.time() * 1000)


def _merge_event_cache(
    existing: list[dict], new_events: list[dict], *, preserve_existing: bool = False,
) -> list[dict]:
    """Merge by event_id while preserving events independent of current universe.

    By default, later records win. ``preserve_existing=True`` is used when the
    existing list has already been reconciled against the durable event journal:
    a same-ID re-detection must not replace that canonical event payload with
    numerically different recalculated fields.
    """
    by_id: dict[str, dict] = {}
    for ev in existing + new_events:
        if not isinstance(ev, dict):
            continue
        eid = ev.get("event_id")
        if not eid:
            continue
        key = str(eid)
        if preserve_existing and key in by_id:
            continue
        by_id[key] = ev
    return list(by_id.values())


def _filter_terminal_cached_events(events: list[dict], terminal_ids: set[str]) -> list[dict]:
    """Return only cache entries not retired by durable EVENT_TERMINAL records."""
    retired = {str(event_id) for event_id in terminal_ids if event_id}
    return [
        event for event in events
        if isinstance(event, dict)
        and event.get("event_id")
        and str(event.get("event_id")) not in retired
    ]


def _persist_terminal_filtered_event_cache(events: list[dict], terminal_ids: set[str]) -> list[dict]:
    """Commit a clean end-of-cycle cache when this cycle retired any cached event."""
    active_events = _filter_terminal_cached_events(events, terminal_ids)
    if len(active_events) != len(events):
        _save_json_atomic(
            EVENT_CACHE,
            {"updated_ts": int(time.time() * 1000), "events": active_events},
        )
    return active_events


OI_HISTORY = DATA / "oi_history.json"
FUNDING_HISTORY = DATA / "funding_history.json"
_OI_HIST_CACHE: dict[str, Any] = {"ts": 0.0, "data": {}, "path": "", "error": None}
_OI_HIST_CACHE_TTL = 30.0
_OI_HIST_MAX_BUCKETS = 500
_FUNDING_HIST_CACHE: dict[str, Any] = {"ts": 0.0, "data": {}, "path": "", "error": None}
_FUNDING_HIST_CACHE_TTL = 30.0
_FUNDING_HIST_MAX_BUCKETS = 500


def _read_bucket_history(
    path: Path, *, label: str, positive_values: bool,
) -> tuple[dict[str, dict[str, float]], str | None]:
    """Read a complete, schema-valid numeric history without hiding corruption.

    An unreadable history is returned as unavailable, never as an empty book that
    a later snapshot could overwrite. The caller keeps the source file untouched.
    """
    if not path.exists():
        return {}, None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {}, f"{type(exc).__name__}:{exc}"
    if not isinstance(raw, dict):
        return {}, f"invalid_root_type:{type(raw).__name__}"

    validated: dict[str, dict[str, float]] = {}
    for symbol, buckets in raw.items():
        if not isinstance(symbol, str) or not symbol or not isinstance(buckets, dict):
            return {}, f"invalid_symbol_record:{symbol!r}"
        normalized: dict[str, float] = {}
        for bucket, value in buckets.items():
            try:
                bucket_int = int(bucket)
                numeric = float(value)
            except (TypeError, ValueError, OverflowError):
                return {}, f"invalid_bucket_value:{symbol}:{bucket!r}:{value!r}"
            if bucket_int <= 0 or str(bucket_int) != str(bucket):
                return {}, f"invalid_bucket_key:{symbol}:{bucket!r}"
            if not math.isfinite(numeric) or (positive_values and numeric <= 0):
                return {}, f"invalid_numeric_history_value:{symbol}:{bucket}:{value!r}"
            normalized[str(bucket_int)] = numeric
        validated[symbol] = normalized
    return validated, None


def _load_oi_history() -> dict[str, dict[str, float]]:
    """Cached view of accumulated OI history; corruption disables OI history safely."""
    now = time.monotonic()
    cache_path = str(OI_HISTORY.resolve())
    if (
        _OI_HIST_CACHE.get("path") == cache_path
        and now - float(_OI_HIST_CACHE.get("ts", 0.0)) < _OI_HIST_CACHE_TTL
        and "data" in _OI_HIST_CACHE
    ):
        return _OI_HIST_CACHE["data"]
    data, error = _read_bucket_history(OI_HISTORY, label="OI", positive_values=True)
    if error:
        log.error("[OI_HISTORY] Persisted history is unreadable; preserving source and disabling OI-history features: %s", error)
    _OI_HIST_CACHE.update(ts=now, path=cache_path, data=data, error=error)
    return data


def _record_oi_snapshots(rows: list[Any], now_ms: int) -> int:
    """Persist per-symbol OI snapshots without replacing an untrusted history."""
    if not rows:
        return 0
    history, error = _read_bucket_history(OI_HISTORY, label="OI", positive_values=True)
    if error:
        log.error("[OI_HISTORY] Snapshot write skipped; corrupt history preserved: %s", error)
        _OI_HIST_CACHE.update(ts=time.monotonic(), path=str(OI_HISTORY.resolve()), data={}, error=error)
        return 0
    bucket = str(int(now_ms // 3_600_000))
    updated = 0
    for r in rows:
        try:
            symbol = str(getattr(r, "symbol", "") or "").upper()
            oi = getattr(r, "oi", None)
            if not symbol or oi is None:
                continue
            oi = float(oi)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(oi) or oi <= 0:
            continue
        rec = history.setdefault(symbol, {})
        rec[bucket] = oi
        if len(rec) > _OI_HIST_MAX_BUCKETS:
            for key in sorted(rec, key=int)[: len(rec) - _OI_HIST_MAX_BUCKETS]:
                del rec[key]
        updated += 1

    if updated:
        _save_json_atomic(OI_HISTORY, history)
        _OI_HIST_CACHE.update(ts=time.monotonic(), path=str(OI_HISTORY.resolve()), data=history, error=None)
    else:
        _OI_HIST_CACHE.update(path=str(OI_HISTORY.resolve()), error=None)
    return updated


def _load_funding_history() -> dict[str, dict[str, float]]:
    """Cached view of funding history; corruption disables funding history safely."""
    now = time.monotonic()
    cache_path = str(FUNDING_HISTORY.resolve())
    if (
        _FUNDING_HIST_CACHE.get("path") == cache_path
        and now - float(_FUNDING_HIST_CACHE.get("ts", 0.0)) < _FUNDING_HIST_CACHE_TTL
        and "data" in _FUNDING_HIST_CACHE
    ):
        return _FUNDING_HIST_CACHE["data"]
    data, error = _read_bucket_history(FUNDING_HISTORY, label="FUNDING", positive_values=False)
    if error:
        log.error("[FUNDING_HISTORY] Persisted history is unreadable; preserving source and disabling funding-history features: %s", error)
    _FUNDING_HIST_CACHE.update(ts=now, path=cache_path, data=data, error=error)
    return data


def _record_funding_snapshots(rows: list[Any], now_ms: int) -> int:
    """Persist the latest OI-weighted funding rate without replacing corrupt history."""
    if not rows:
        return 0
    history, error = _read_bucket_history(FUNDING_HISTORY, label="FUNDING", positive_values=False)
    if error:
        log.error("[FUNDING_HISTORY] Snapshot write skipped; corrupt history preserved: %s", error)
        _FUNDING_HIST_CACHE.update(ts=time.monotonic(), path=str(FUNDING_HISTORY.resolve()), data={}, error=error)
        return 0
    bucket = str(int(now_ms // 3_600_000))
    updated = 0
    for row in rows:
        symbol = str(getattr(row, "symbol", "") or "").upper()
        raw_fr = getattr(row, "fr_oiw", None)
        if not symbol or raw_fr is None:
            continue
        try:
            fr = float(raw_fr)
        except (TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(fr):
            continue
        rec = history.setdefault(symbol, {})
        rec[bucket] = fr
        if len(rec) > _FUNDING_HIST_MAX_BUCKETS:
            for key in sorted(rec, key=int)[: len(rec) - _FUNDING_HIST_MAX_BUCKETS]:
                del rec[key]
        updated += 1
    if updated:
        _save_json_atomic(FUNDING_HISTORY, history)
        _FUNDING_HIST_CACHE.update(ts=time.monotonic(), path=str(FUNDING_HISTORY.resolve()), data=history, error=None)
    else:
        _FUNDING_HIST_CACHE.update(path=str(FUNDING_HISTORY.resolve()), error=None)
    return updated

def _acquire_scan_slot(min_interval: float) -> None:
    """Process-local pacing for BingX kline scans.

    GitHub-hosted runners are ephemeral and may execute on different VMs.
    Persisting time.monotonic() across runs is invalid because monotonic clocks
    are only comparable within the same boot/environment. Keep the pacing
    timestamp in process memory only.
    """
    min_interval = max(0.0, float(min_interval))
    now = time.monotonic()
    last = getattr(_acquire_scan_slot, "_last_call", None)
    if last is not None:
        wait = min_interval - (now - last)
        if wait > 0:
            time.sleep(wait)
    _acquire_scan_slot._last_call = time.monotonic()

def _load_persisted_rate_limit_state(path: Path, *, label: str, fallback_sec: float) -> dict[str, Any]:
    """Load a cooldown; quarantine corrupt state and fail closed for a fallback window."""
    if not path.exists():
        return {"cooldown_until_ms": 0, "code": None, "reason": ""}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"invalid_root_type:{type(raw).__name__}")
        if "cooldown_until_ms" not in raw:
            raise ValueError("missing_cooldown_until_ms")
        raw_until = raw.get("cooldown_until_ms", 0)
        if isinstance(raw_until, bool):
            raise ValueError("invalid_cooldown_timestamp:boolean")
        until = int(raw_until or 0)
        if until < 0 or (raw_until not in (None, "", 0, "0") and str(until) != str(raw_until)):
            raise ValueError(f"invalid_cooldown_timestamp:{raw_until!r}")
        return {"cooldown_until_ms": until, "code": raw.get("code"), "reason": str(raw.get("reason") or "")}
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, OverflowError) as exc:
        now_ms = int(time.time() * 1000)
        deadline = now_ms + int(max(60.0, fallback_sec) * 1000)
        backup = path.with_name(f"{path.name}.corrupt.{time.time_ns()}")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, backup)
            quarantined = True
        except OSError as quarantine_exc:
            quarantined = False
            log.critical("[%s] Corrupt cooldown could not be quarantined; using in-memory fail-closed window: %s", label, quarantine_exc)
        state = {
            "cooldown_until_ms": deadline,
            "saved_at_ms": now_ms,
            "code": "CORRUPT_PERSISTED_STATE",
            "reason": f"corrupt cooldown fallback applied: {type(exc).__name__}: {exc}",
        }
        if quarantined:
            try:
                _save_json_atomic(path, state)
            except OSError as persist_exc:
                log.critical("[%s] Could not persist fail-closed cooldown; this process will still block until %d: %s", label, deadline, persist_exc)
                try:
                    os.replace(backup, path)
                except OSError as restore_exc:
                    log.critical("[%s] Could not restore corrupt cooldown after failed persistence; backup remains at %s: %s", label, backup, restore_exc)
            else:
                log.error("[%s] Corrupt cooldown quarantined at %s; conservative cooldown active until %d", label, backup, deadline)
        return state


def _load_kline_rate_limit_state() -> dict[str, Any]:
    """Load the persisted BingX Kline cooldown shared across workflow runs."""
    cache_path = str(KLINE_RATE_LIMIT_STATE.resolve())
    now = time.monotonic()
    if _KLINE_RATE_LIMIT_CACHE.get("path") == cache_path and now - float(_KLINE_RATE_LIMIT_CACHE.get("loaded_ts", 0.0)) < 5.0:
        return dict(_KLINE_RATE_LIMIT_CACHE)
    try:
        fallback_sec = float(os.environ.get("BINGX_KLINE_RATE_LIMIT_FALLBACK_SEC", "900"))
    except (TypeError, ValueError):
        fallback_sec = 900.0
    state = _load_persisted_rate_limit_state(KLINE_RATE_LIMIT_STATE, label="BINGX_KLINE", fallback_sec=fallback_sec)
    _KLINE_RATE_LIMIT_CACHE.update(path=cache_path, cooldown_until_ms=max(0, int(state["cooldown_until_ms"])), code=state.get("code"), reason=state.get("reason", ""), loaded_ts=now)
    return dict(_KLINE_RATE_LIMIT_CACHE)


def _set_kline_rate_limit_cooldown(exc: BingXRateLimitError) -> int:
    """Persist a server-directed Kline cooldown and return its absolute timestamp."""
    now_ms = int(time.time() * 1000)
    retry_after_ms = int(exc.retry_after_ms or 0)
    try:
        fallback_sec = float(os.environ.get("BINGX_KLINE_RATE_LIMIT_FALLBACK_SEC", "900"))
    except (TypeError, ValueError):
        fallback_sec = 900.0
    fallback_ms = now_ms + int(max(60.0, fallback_sec) * 1000)
    previous = _load_kline_rate_limit_state()
    cooldown_until_ms = retry_after_ms if retry_after_ms > now_ms + 1000 else fallback_ms
    cooldown_until_ms = max(cooldown_until_ms, int(previous.get("cooldown_until_ms", 0) or 0))
    state = {
        "cooldown_until_ms": cooldown_until_ms,
        "saved_at_ms": now_ms,
        "code": exc.code,
        "reason": str(exc),
    }
    _save_json_atomic(KLINE_RATE_LIMIT_STATE, state)
    _KLINE_RATE_LIMIT_CACHE.update(path=str(KLINE_RATE_LIMIT_STATE.resolve()), cooldown_until_ms=cooldown_until_ms, loaded_ts=time.monotonic())
    remaining = max(0, cooldown_until_ms - now_ms)
    log.error("[BINGX_KLINE] RATE_LIMIT cooldown=%.1fs; no further Kline requests will be attempted until %d", remaining / 1000.0, cooldown_until_ms)
    return cooldown_until_ms


def _raise_if_kline_rate_limited(symbol: str, timeframe: str) -> None:
    state = _load_kline_rate_limit_state()
    cooldown_until_ms = int(state.get("cooldown_until_ms", 0) or 0)
    now_ms = int(time.time() * 1000)
    if cooldown_until_ms > now_ms:
        remaining = cooldown_until_ms - now_ms
        raise BingXRateLimitError(
            f"[BINGX] Kline endpoint cooldown active for {symbol}/{timeframe}; retry after {cooldown_until_ms} ({remaining / 1000.0:.1f}s remaining)",
            code=state.get("code"), retry_after_ms=cooldown_until_ms,
        )


def _load_binance_rate_limit_state() -> dict[str, Any]:
    """Load persisted Binance market-data cooldown shared across workflow runs."""
    cache_path = str(BINANCE_RATE_LIMIT_STATE.resolve())
    now = time.monotonic()
    if _BINANCE_RATE_LIMIT_CACHE.get("path") == cache_path and now - float(_BINANCE_RATE_LIMIT_CACHE.get("loaded_ts", 0.0)) < 5.0:
        return dict(_BINANCE_RATE_LIMIT_CACHE)
    state = _load_persisted_rate_limit_state(BINANCE_RATE_LIMIT_STATE, label="BINANCE_MARKET", fallback_sec=60.0)
    _BINANCE_RATE_LIMIT_CACHE.update(path=cache_path, cooldown_until_ms=max(0, int(state["cooldown_until_ms"])), code=state.get("code"), reason=state.get("reason", ""), loaded_ts=now)
    return dict(_BINANCE_RATE_LIMIT_CACHE)


def _set_binance_rate_limit_cooldown(exc: BinanceRateLimitError) -> int:
    now_ms = int(time.time() * 1000)
    retry_after_ms = int(exc.retry_after_ms or 0)
    fallback_ms = now_ms + int(60_000)
    previous = _load_binance_rate_limit_state()
    cooldown_until_ms = retry_after_ms if retry_after_ms > now_ms + 1000 else fallback_ms
    cooldown_until_ms = max(cooldown_until_ms, int(previous.get("cooldown_until_ms", 0) or 0))
    state = {
        "cooldown_until_ms": cooldown_until_ms,
        "saved_at_ms": now_ms,
        "code": exc.code,
        "reason": str(exc),
    }
    _save_json_atomic(BINANCE_RATE_LIMIT_STATE, state)
    _BINANCE_RATE_LIMIT_CACHE.update(
        path=str(BINANCE_RATE_LIMIT_STATE.resolve()),
        cooldown_until_ms=cooldown_until_ms,
        loaded_ts=time.monotonic(),
    )
    remaining = max(0, cooldown_until_ms - now_ms)
    log.error(
        "[BINANCE_KLINE] RATE_LIMIT cooldown=%.1fs; no further market-data requests until %d",
        remaining / 1000.0, cooldown_until_ms,
    )
    return cooldown_until_ms


def _raise_if_binance_rate_limited(symbol: str, timeframe: str) -> None:
    state = _load_binance_rate_limit_state()
    cooldown_until_ms = int(state.get("cooldown_until_ms", 0) or 0)
    now_ms = int(time.time() * 1000)
    if cooldown_until_ms > now_ms:
        remaining = cooldown_until_ms - now_ms
        raise BinanceRateLimitError(
            f"[BINANCE] market-data cooldown active for {symbol}/{timeframe}; retry after {cooldown_until_ms} ({remaining / 1000.0:.1f}s remaining)",
            code=state.get("code"),
            retry_after_ms=cooldown_until_ms,
        )


def _kline_request_cache_key(
    source: str, symbol: str, timeframe: str, limit: int,
) -> tuple[str, str, str, int, int] | None:
    """Build a cache key that expires logically at each new candle boundary.

    Including the current candle bucket prevents a request made just before a bar
    closes from being reused after that bar becomes available. Unknown timeframes
    deliberately bypass this cache rather than guessing an interval.
    """
    interval_ms = {
        "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
        "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000,
        "4h": 14_400_000, "6h": 21_600_000, "12h": 43_200_000,
        "1d": 86_400_000,
    }.get(str(timeframe or "").strip().lower())
    if interval_ms is None:
        return None
    normalized_symbol = str(symbol or "").strip().upper().replace("/", "").replace("-", "")
    return (
        str(source).lower(), normalized_symbol, str(timeframe).strip().lower(),
        int(limit), int(time.time() * 1000) // interval_ms,
    )


def _begin_kline_request_cache_cycle() -> None:
    global _KLINE_CACHE_ACTIVE, _KLINE_CACHE_HITS, _KLINE_CACHE_MISSES
    _KLINE_REQUEST_CACHE.clear()
    _KLINE_CACHE_HITS = 0
    _KLINE_CACHE_MISSES = 0
    _KLINE_CACHE_ACTIVE = True


def _finish_kline_request_cache_cycle() -> None:
    global _KLINE_CACHE_ACTIVE
    if _KLINE_CACHE_ACTIVE:
        log.info(
            "[KLINE_CACHE] Cycle summary hits=%d misses=%d entries=%d",
            _KLINE_CACHE_HITS, _KLINE_CACHE_MISSES, len(_KLINE_REQUEST_CACHE),
        )
    _KLINE_CACHE_ACTIVE = False
    _KLINE_REQUEST_CACHE.clear()


def _fetch_market_klines_scan(symbol: str, timeframe: str, limit: int) -> list[dict]:
    """Fetch signal-side candles, reusing only identical in-cycle requests.

    The cache is not persisted across runs, does not cache errors, distinguishes
    request limits, and rotates logically at each candle boundary. Existing
    exchange rate-limit circuit breakers remain active before cache lookup.
    """
    global _KLINE_CACHE_HITS, _KLINE_CACHE_MISSES
    source = MARKET_DATA_SOURCE
    if source not in {"binance", "bingx"}:
        raise RuntimeError(f"Unsupported MARKET_DATA_SOURCE={source!r}; expected 'binance' or 'bingx'")

    cache_key = _kline_request_cache_key(source, symbol, timeframe, limit) if _KLINE_CACHE_ACTIVE else None
    if _KLINE_CACHE_ACTIVE:
        if source == "bingx":
            _raise_if_kline_rate_limited(symbol, timeframe)
        else:
            _raise_if_binance_rate_limited(symbol, timeframe)
        if cache_key is not None and cache_key in _KLINE_REQUEST_CACHE:
            _KLINE_CACHE_HITS += 1
            cached = _KLINE_REQUEST_CACHE[cache_key]
            log.debug(
                "[KLINE_CACHE] HIT source=%s symbol=%s timeframe=%s limit=%d rows=%d",
                source, symbol, timeframe, int(limit), len(cached),
            )
            # Copy row dictionaries so a caller cannot mutate the cached snapshot.
            return [dict(row) if isinstance(row, dict) else row for row in cached]
        if cache_key is not None:
            _KLINE_CACHE_MISSES += 1

    if source == "bingx":
        result = _fetch_klines_scan(symbol, timeframe, limit)
    else:
        _raise_if_binance_rate_limited(symbol, timeframe)
        try:
            result = fetch_binance_klines(symbol, timeframe, limit)
            log.info("[BINANCE_KLINE] END %s/%s rows=%d.", symbol, timeframe, len(result or []))
        except BinanceRateLimitError as exc:
            _set_binance_rate_limit_cooldown(exc)
            raise

    if _KLINE_CACHE_ACTIVE and cache_key is not None and isinstance(result, list):
        _KLINE_REQUEST_CACHE[cache_key] = list(result)
        while len(_KLINE_REQUEST_CACHE) > _KLINE_CACHE_MAX_ENTRIES:
            _KLINE_REQUEST_CACHE.pop(next(iter(_KLINE_REQUEST_CACHE)))
        # Keep cached row dictionaries isolated from mutations by the first caller too.
        return [dict(row) if isinstance(row, dict) else row for row in result]
    return result


def _latest_btc_close():
    return int(time.time() * 1000) // 3_600_000 * 3_600_000 - 1


def _fresh_btc_rows():
    """Retry a stale BTC snapshot once, bypassing only its own in-cycle cache."""
    for attempt in range(2):
        key = _kline_request_cache_key(MARKET_DATA_SOURCE, "BTCUSDT", "1h", 10)
        rows = _fetch_market_klines_scan("BTCUSDT", "1h", limit=10)
        expected = _latest_btc_close()
        last = finite_number(rows[-1].get("close_time")) if rows and isinstance(rows[-1], dict) else None
        if last == expected:
            return rows
        if key is not None:
            _KLINE_REQUEST_CACHE.pop(key, None)
        log.warning("[BTC_FRESHNESS] expected=%s received=%s attempt=%s", expected, last, attempt+1)
        if not attempt:
            time.sleep(0.35)
    raise ValueError(f"BTC_1H_CLOSE_MISMATCH expected={expected} actual={last}")


def _btc_entry_check(frame, direction):
    if frame is not None and not frame.empty and "close_time" in frame:
        if finite_number(frame["close_time"].iloc[-1]) != _latest_btc_close():
            return False, "BTC_1H_CLOSE_MISMATCH"
    return check_btc_regime(frame, direction)


def _latest_15m_close():
    return int(time.time() * 1000) // 900_000 * 900_000 - 1


def _fresh_trigger_rows(symbol, limit):
    """Retry a lagging feed once without reusing the same cached snapshot."""
    for attempt in range(2):
        key = _kline_request_cache_key(MARKET_DATA_SOURCE, symbol, "15m", limit)
        rows = _fetch_market_klines_scan(symbol, "15m", limit)
        expected = _latest_15m_close()
        last = finite_number(rows[-1].get("close_time")) if rows and isinstance(rows[-1], dict) else None
        if last == expected:
            return rows
        if key is not None:
            _KLINE_REQUEST_CACHE.pop(key, None)
        log.warning("[15M_FRESHNESS] %s expected=%s actual=%s attempt=%s", symbol, expected, last, attempt+1)
        if not attempt:
            time.sleep(0.35)
    raise ValueError(f"15M_CLOSE_MISMATCH expected={expected} actual={last}")


def _is_btc_symbol(symbol: str) -> bool:
    """Recognize BTC consistently across engine and exchange symbol forms."""
    normalized = str(symbol or "").strip().upper().replace("/", "").replace("-", "")
    if normalized.endswith("USDT"):
        normalized = normalized[:-4]
    return normalized == "BTC"


def _fetch_market_price(symbol: str) -> float:
    if MARKET_DATA_SOURCE == "bingx":
        return _current_close_price(symbol)
    if MARKET_DATA_SOURCE != "binance":
        raise RuntimeError(f"Unsupported MARKET_DATA_SOURCE={MARKET_DATA_SOURCE!r}")
    _raise_if_binance_rate_limited(symbol, "ticker")
    try:
        return fetch_binance_price(symbol)
    except BinanceRateLimitError as exc:
        _set_binance_rate_limit_cooldown(exc)
        raise


def _file_lock_pace(lock_dir: Path, min_interval: float) -> float:
    """Backward-compatible name; pacing is intentionally process-local.

    The old implementation persisted time.monotonic() in a file. That is
    invalid across ephemeral GitHub Actions runners because monotonic clocks
    are not comparable between different VMs. The lock_dir argument is retained
    only for API/test compatibility and is intentionally unused. Global
    serialization for the production GitHub workflow is provided by the
    workflow-level ``concurrency.group``; this helper must not be mistaken for
    a cross-process or cross-runner rate limiter.
    """
    _ = lock_dir
    _acquire_scan_slot(min_interval)
    return time.monotonic()


def _fetch_klines_scan(symbol: str, timeframe: str, limit: int) -> list[dict]:
    """Fetch Klines with pacing and bounded transient-error retry.

    BingX rate-limit responses are a hard circuit-breaker condition: they are
    persisted with the server-provided retry timestamp and never retried blindly.
    Ordinary network/transient failures retain the bounded retry path.
    """
    _raise_if_kline_rate_limited(symbol, timeframe)
    min_interval = float(os.environ.get("BINGX_KLINE_SCAN_MIN_INTERVAL_SEC", "1.25"))

    max_attempts = int(os.environ.get("BINGX_KLINE_RETRY_ATTEMPTS", "3"))
    max_attempts = max(1, min(max_attempts, 5))
    backoff_base = float(os.environ.get("BINGX_KLINE_RETRY_BACKOFF_SEC", "1.0"))

    last_error: Exception | None = None
    for attempt in range(max_attempts):
        log.info(
            "[BINGX_KLINE] START %s/%s attempt %d/%d (rate interval=%.2fs)...",
            symbol, timeframe, attempt + 1, max_attempts, min_interval
        )
        slot_started = time.monotonic()
        log.info("[BINGX_KLINE] WAIT_SLOT %s/%s attempt %d/%d...", symbol, timeframe, attempt + 1, max_attempts)
        _acquire_scan_slot(min_interval)
        log.info(
            "[BINGX_KLINE] slot acquired %s/%s after %.2fs; requesting...",
            symbol, timeframe, time.monotonic() - slot_started
        )
        request_started = time.monotonic()
        try:
            # Scan requests are intentionally fail-fast: the outer loop already
            # provides bounded retries/backoff, so urllib3 must not add another
            # hidden retry chain here.
            result = fetch_klines(
                symbol, timeframe, limit,
                timeout_sec=float(os.environ.get("BINGX_KLINE_HTTP_TIMEOUT_SEC", "5")),
                retryable=False,
            )
            log.info(
                "[BINGX_KLINE] END %s/%s attempt %d/%d in %.2fs; rows=%d.",
                symbol, timeframe, attempt + 1, max_attempts,
                time.monotonic() - request_started, len(result or [])
            )
            return result
        except BingXRateLimitError as exc:
            _set_kline_rate_limit_cooldown(exc)
            raise
        except (RuntimeError, requests.RequestException, TimeoutError) as exc:
            last_error = exc
            if attempt + 1 >= max_attempts:
                break
            delay = max(0.0, backoff_base) * (2 ** attempt)
            log.warning("[BINGX] Kline retry %d/%d for %s/%s after error: %s; sleeping %.1fs", attempt + 1, max_attempts - 1, symbol, timeframe, exc, delay)
            if delay:
                time.sleep(delay)
    raise RuntimeError(f"Kline fetch failed for {symbol}/{timeframe} after {max_attempts} attempts: {last_error}") from last_error


def _record_trigger_failure(stats: dict, tf_stats: dict, reason: str) -> None:
    """Classify a 15m trigger rejection without treating a missing window as bad data."""
    stats["rejected_trigger"] += 1
    if reason in {"no_trigger_window", "no_retest_window"}:
        stats["trigger_no_window"] += 1
        tf_stats["trigger_no_window"] += 1
    elif reason in {"retest_invalidated", "retest_not_confirmed"}:
        for counters in (stats, tf_stats):
            counters[reason] = counters.get(reason, 0) + 1
    elif reason == "breakout_failed":
        stats["trigger_breakout_failed"] += 1
        tf_stats["trigger_breakout_failed"] += 1
    elif reason == "volume_failed":
        stats["trigger_volume_failed"] += 1
        tf_stats["trigger_volume_failed"] += 1
    else:
        stats["trigger_data_failed"] += 1
        tf_stats["trigger_data_failed"] += 1


def _record_scan_error(stats: dict, stage: str, tf_stats: dict | None = None) -> None:
    """Record a cycle scan error and preserve its stage for forensic summaries."""
    stats["scan_errors"] += 1
    by_stage = stats.setdefault("scan_errors_by_stage", {})
    by_stage[stage] = int(by_stage.get(stage, 0) or 0) + 1
    if tf_stats is not None:
        tf_stats["scan_errors"] += 1


def _tf_stats(stats: dict, timeframe: str) -> dict:
    by_tf = stats.setdefault("by_timeframe", {})
    tf = str(timeframe).lower()
    rec = by_tf.setdefault(tf, {
        "scanned": 0,
        "divergence_events": 0,
        "squeeze_events": 0,
        "scan_errors": 0,
        "fresh_events": 0,
        "fresh_divergence": 0,
        "fresh_squeeze": 0,
        "trigger_passed": 0,
        "trigger_no_window": 0,
        "trigger_breakout_failed": 0,
        "trigger_volume_failed": 0,
        "trigger_data_failed": 0,
        "trigger_direction_failed": 0,
        "rejected_disabled_event_type": 0,
        "rejected_btc": 0,
        "rejected_funding": 0,
        "rejected_cvd": 0,
        "rejected_score": 0,
        "rejected_entry_quality": 0,
        "rejected_weak_engine": 0,
        "rejected_short_oi": 0,
        "rejected_cvd_liq": 0,
        "rejected_recent_loss": 0,
        "rejected_risk_too_wide": 0,
        "rejected_single_tp": 0,
        "entry_quality_shadow_flags": 0,
        "rejected_entry_drift": 0,
        "rejected_trigger_stale": 0,
        "rejected_portfolio_cap": 0,
        "rejected_hot_oi": 0,
        "rejected_symbol_quarantine": 0,
        "valid_signals": 0,
    })
    return rec


def _timeframe_interval_ms(timeframe: str) -> int:
    value = str(timeframe or "").lower().strip()
    intervals = {"1h": 3_600_000, "4h": 14_400_000}
    try:
        return intervals[value]
    except KeyError as exc:
        raise ValueError(f"Unsupported scan timeframe: {timeframe!r}") from exc


def _contiguous_bucket_segment_bounds(
    available_buckets: set[int], bucket: int,
) -> tuple[int, int, int]:
    """Return the closed contiguous segment containing ``bucket``."""
    if bucket not in available_buckets:
        return 0, 0, 0
    first = last = bucket
    while first - 1 in available_buckets:
        first -= 1
    while last + 1 in available_buckets:
        last += 1
    return first, last, last - first + 1


def _latest_contiguous_bucket_segment(available_buckets: set[int]) -> tuple[int, int, int]:
    """Return (first, last, count) for the newest contiguous available segment."""
    if not available_buckets:
        return 0, 0, 0
    return _contiguous_bucket_segment_bounds(available_buckets, max(available_buckets))


def _bounded_recent_segment_targets(
    eligible: set[int], timeframe: str,
) -> list[int]:
    """Choose a bounded tail of the latest segment after a detector warm-up."""
    segment_first, segment_last, segment_count = _latest_contiguous_bucket_segment(eligible)
    if segment_count < MIN_SCAN_HISTORY_BARS:
        return []
    max_buckets = max(
        1,
        int(math.ceil(
            NEW_SYMBOL_BACKFILL_MIN / (_timeframe_interval_ms(timeframe) / 60_000.0)
        )),
    )
    first_processable = segment_first + MIN_SCAN_HISTORY_BARS - 1
    first_target = max(first_processable, segment_last - max_buckets + 1)
    return list(range(first_target, segment_last + 1))


def _scan_buckets_to_process(
    scan_state: dict,
    symbol: str,
    timeframe: str,
    completed_bucket: int,
    available_buckets: set[int],
) -> list[int]:
    """Return closed buckets from one contiguous, sufficiently-warmed segment.

    New symbols and aged-out watermarks replay a bounded tail of the newest
    contiguous segment. An internal hole is skipped only when newer closed bars
    exist and the newest segment has a full detector warm-up. A missing bucket at
    the right edge still waits for exchange data. Every returned bucket belongs
    to a single segment; the caller must use that segment as the history floor so
    detectors never treat bars across a missing bucket as adjacent observations.
    """
    symbols = scan_state.get("symbols", {}) if isinstance(scan_state, dict) else {}
    rec = symbols.get(symbol) if isinstance(symbols, dict) else None
    eligible = {int(bucket) for bucket in available_buckets if int(bucket) <= completed_bucket}
    if not eligible:
        return []

    if not isinstance(rec, dict) or rec.get(timeframe) in (None, ""):
        return _bounded_recent_segment_targets(eligible, timeframe)

    try:
        last_bucket = int(rec.get(timeframe))
    except (TypeError, ValueError):
        # Corrupt watermark: recover from the newest contiguous segment rather
        # than repeatedly pinning the scanner to an invalid persisted value.
        return _bounded_recent_segment_targets(eligible, timeframe)

    if last_bucket >= completed_bucket:
        return []

    expected_bucket = last_bucket + 1
    oldest_available = min(eligible)
    newest_available = max(eligible)

    if expected_bucket < oldest_available:
        # The watermark has aged out of fetched history. The unavailable interval
        # cannot be replayed, so recover from the newest contiguous retained tail.
        return _bounded_recent_segment_targets(eligible, timeframe)

    if expected_bucket not in eligible:
        if newest_available <= expected_bucket:
            # The missing candle is at the live edge: wait for the data provider.
            return []
        # An internal historical gap is followed by newer completed bars. Rebase
        # to the newest contiguous segment after its 60-bar detector warm-up.
        return _bounded_recent_segment_targets(eligible, timeframe)

    # Expected bucket exists. Continue only inside its own contiguous segment.
    # If this segment began after a gap, skip its initial warm-up bars rather
    # than calculating patterns with pre-gap candles or stalling on <60 rows.
    segment_first, segment_last, segment_count = _contiguous_bucket_segment_bounds(
        eligible, expected_bucket,
    )
    if segment_count < MIN_SCAN_HISTORY_BARS:
        return []
    first_processable = segment_first + MIN_SCAN_HISTORY_BARS - 1
    first_target = max(expected_bucket, first_processable)
    if first_target > segment_last:
        return []
    return list(range(first_target, segment_last + 1))


def _frame_through_bucket(klines: list[dict], timeframe: str, bucket: int) -> list[dict]:
    """Keep only closed candles through one exact timeframe bucket."""
    interval_ms = _timeframe_interval_ms(timeframe)
    out: list[dict] = []
    for row in klines:
        try:
            close_ts = int(row.get("close_time"))
        except (TypeError, ValueError, AttributeError):
            continue
        if close_ts // interval_ms <= bucket:
            out.append(row)
    return out


def _frame_through_event_ts(df: pd.DataFrame | None, event_ts: int) -> pd.DataFrame:
    """Return only HTF candles that had closed by the event timestamp."""
    if not isinstance(df, pd.DataFrame) or not event_ts or "close_time" not in df.columns:
        return pd.DataFrame()
    out = df.copy()
    close_ts = pd.to_numeric(out["close_time"], errors="coerce")
    out = out.loc[close_ts <= int(event_ts)].copy()
    return out.sort_values("close_time").reset_index(drop=True)


def _htf_close_at_event(tf, event_ms):
    width = {"4h": 14_400_000, "1d": 86_400_000}[tf]
    return (int(event_ms) + 1) // width * width - 1


def _trend_history_causal_count(df: pd.DataFrame | None, decision_ts: int) -> int:
    """Count usable bars that were closed by the exact trend decision timestamp."""
    if not isinstance(df, pd.DataFrame) or df.empty or "close_time" not in df.columns:
        return 0
    close_ts = pd.to_numeric(df["close_time"], errors="coerce")
    close = pd.to_numeric(df.get("close"), errors="coerce") if "close" in df.columns else None
    mask = close_ts.notna() & (close_ts <= int(decision_ts))
    if close is not None:
        mask &= close.notna() & (close > 0)
    return int(mask.sum())


def _trend_decision_timestamp(trigger_diag: Any, detected_at: Any, now_ms: int) -> int:
    """Use the closed trigger time, or the event timestamp when 15m trigger is disabled.

    A zero timestamp causes the causal trend filter to reject every candidate and
    repeatedly fetch history with no eligible bars, so a valid event time is required.
    """
    diag = trigger_diag if isinstance(trigger_diag, dict) else {}
    trigger_ts = int(_safe_float(diag.get("trigger_bar_close_ts"), 0.0))
    if trigger_ts > 0:
        return trigger_ts
    detected_ts = int(_safe_float(detected_at, 0.0))
    return detected_ts if detected_ts > 0 else int(now_ms)


def _trend_tail_current(frame, timeframe, decision_ts):
    """At least one closed bar in (decision - interval, decision]. Never use future bars."""
    if not isinstance(frame, pd.DataFrame) or frame.empty or "close_time" not in frame:
        return False
    width = {"1h": 3_600_000, "4h": 14_400_000}[timeframe]
    times = pd.to_numeric(frame["close_time"], errors="coerce")
    return bool(((times <= decision_ts) & (times > decision_ts - width)).any())


def _ensure_trend_history(
    *,
    symbol: str,
    timeframe: str,
    frame: pd.DataFrame,
    decision_ts: int,
    min_bars: int,
) -> tuple[pd.DataFrame, bool]:
    """Top up only the Trend Filter history when causal bars fall below its warmup.

    The normal scanner keeps exactly the configured detector history. Trend Filter
    needs a small causal margin because the latest 15M trigger can occur before the
    latest closed 1H/4H candle. We therefore fetch an expanded frame only when the
    already-cached scan frame cannot supply the required number of bars by the
    trigger timestamp. Detector inputs and their fetch limits remain unchanged.
    """
    if (_trend_history_causal_count(frame, decision_ts) >= int(min_bars)
            and _trend_tail_current(frame, timeframe, decision_ts)):
        return frame, False
    base_limit = max(int(min_bars), int(os.environ.get(f"KLINE_LIMIT_{timeframe.upper()}", str(min_bars))))
    expanded_limit = base_limit + TREND_FILTER_HISTORY_BUFFER_BARS
    refreshed = _fetch_market_klines_scan(symbol, timeframe, expanded_limit)
    if isinstance(refreshed, pd.DataFrame):
        refreshed_df = refreshed.copy()
    else:
        refreshed_df = pd.DataFrame(refreshed if refreshed is not None else [])
    if not _trend_tail_current(refreshed_df, timeframe, decision_ts):
        raise ValueError(f"STALE_TREND_HISTORY symbol={symbol} timeframe={timeframe} decision={decision_ts}")
    return refreshed_df, True


def _refresh_timeframe_events(
    candidates,
    timeframe: str,
    limit: int,
    now_ms: int,
    seen_ids: set[str],
    stats: dict,
    scan_state: dict,
    completed_bucket: int,
    scan_klines_cache: dict[tuple[str, str], list[dict]] | None = None,
) -> list[dict]:
    """Scan each symbol's newly completed buckets without changing detector math."""
    fresh: list[dict] = []
    interval_ms = _timeframe_interval_ms(timeframe)
    for r in candidates:
        symbol = str(r.symbol).upper()
        if not _symbol_scan_due(scan_state, symbol, timeframe, completed_bucket):
            continue
        tf_stats = _tf_stats(stats, timeframe)
        try:
            klines = _fetch_market_klines_scan(symbol, timeframe, limit)
            if scan_klines_cache is not None:
                scan_klines_cache[(symbol, timeframe.lower())] = list(klines or [])
            if len(klines) < 60:
                log.warning("[SIGNALS] %s %s returned only %d candles; watermark deferred.", timeframe.upper(), symbol, len(klines))
                continue

            valid_close_ts: list[int] = []
            for row in klines:
                try:
                    close_ts = int(row.get("close_time"))
                except (TypeError, ValueError, AttributeError):
                    continue
                if close_ts > now_ms:
                    continue
                valid_close_ts.append(close_ts)
            available_buckets = {ts // interval_ms for ts in valid_close_ts}
            targets = _scan_buckets_to_process(
                scan_state, symbol, timeframe, completed_bucket, available_buckets,
            )
            if not targets:
                if _symbol_scan_due(scan_state, symbol, timeframe, completed_bucket):
                    rec = (scan_state.get("symbols", {}) or {}).get(symbol, {}) if isinstance(scan_state, dict) else {}
                    try:
                        expected_bucket = int(rec.get(timeframe)) + 1 if isinstance(rec, dict) and rec.get(timeframe) not in (None, "") else None
                    except (TypeError, ValueError):
                        expected_bucket = None
                    oldest_available = min(available_buckets, default=0)
                    newest_available = max(available_buckets, default=-1)
                    if (
                        expected_bucket is not None
                        and expected_bucket >= oldest_available
                        and expected_bucket not in available_buckets
                        and newest_available > expected_bucket
                    ):
                        segment_first, segment_last, segment_count = _latest_contiguous_bucket_segment(available_buckets)
                        log.warning(
                            "[SCAN_STATE] %s %s internal gap after watermark: expected_bucket=%d; newest_contiguous_segment=%d..%d (%d bars), waiting for %d-bar warm-up.",
                            symbol, timeframe.upper(), expected_bucket, segment_first, segment_last, segment_count, MIN_SCAN_HISTORY_BARS,
                        )
                    elif expected_bucket is not None and expected_bucket in available_buckets:
                        segment_first, segment_last, segment_count = _contiguous_bucket_segment_bounds(available_buckets, expected_bucket)
                        log.warning(
                            "[SCAN_STATE] %s %s contiguous segment %d..%d has %d bars; waiting for %d-bar warm-up before bucket %d.",
                            symbol, timeframe.upper(), segment_first, segment_last, segment_count, MIN_SCAN_HISTORY_BARS, expected_bucket,
                        )
                    elif expected_bucket is not None and expected_bucket < oldest_available:
                        segment_first, segment_last, segment_count = _latest_contiguous_bucket_segment(available_buckets)
                        log.warning(
                            "[SCAN_STATE] %s %s watermark aged out; newest segment %d..%d has %d bars, waiting for %d-bar warm-up.",
                            symbol, timeframe.upper(), segment_first, segment_last, segment_count, MIN_SCAN_HISTORY_BARS,
                        )
                    else:
                        log.warning(
                            "[SCAN_STATE] %s %s has no contiguous closed bucket available through %d; watermark deferred.",
                            symbol, timeframe.upper(), completed_bucket,
                        )
                continue

            # Resolve the one contiguous segment containing the returned targets.
            # All detectors use only that segment, including first-seen symbols
            # and rebased/aged-out watermarks; no pattern may bridge a missing bar.
            history_floor_bucket, history_last_bucket, _ = _contiguous_bucket_segment_bounds(
                available_buckets, targets[0],
            )
            saved_rec = (scan_state.get("symbols", {}) or {}).get(symbol, {}) if isinstance(scan_state, dict) else {}
            try:
                expected_bucket = int(saved_rec.get(timeframe)) + 1 if isinstance(saved_rec, dict) and saved_rec.get(timeframe) not in (None, "") else None
            except (TypeError, ValueError):
                expected_bucket = None
            if (
                expected_bucket is not None
                and expected_bucket >= min(available_buckets, default=expected_bucket)
                and expected_bucket not in available_buckets
                and max(available_buckets, default=-1) > expected_bucket
            ):
                log.warning(
                    "[SCAN_STATE] %s %s rebasing after internal gap at bucket %d; history segment=%d..%d, scan targets=%d..%d.",
                    symbol, timeframe.upper(), expected_bucket, history_floor_bucket,
                    history_last_bucket, targets[0], targets[-1],
                )
            elif expected_bucket is not None and expected_bucket < min(available_buckets, default=expected_bucket):
                log.warning(
                    "[SCAN_STATE] %s %s watermark aged out; rebasing to history segment=%d..%d, scan targets=%d..%d.",
                    symbol, timeframe.upper(), history_floor_bucket,
                    history_last_bucket, targets[0], targets[-1],
                )

            symbol_scanned_any = False
            for bucket in targets:
                frame_rows = _frame_through_bucket(klines, timeframe, bucket)
                frame_rows = [
                    row for row in frame_rows
                    if int(row.get("close_time", 0)) // interval_ms >= history_floor_bucket
                ]
                if len(frame_rows) < MIN_SCAN_HISTORY_BARS:
                    log.warning(
                        "[SIGNALS] %s %s bucket=%d has only %d historical candles; watermark deferred at prior bucket.",
                        timeframe.upper(), symbol, bucket, len(frame_rows),
                    )
                    break

                d = add_cvd(pd.DataFrame(frame_rows))
                # Audit fix B2: attach the accumulated OI snapshot history so
                # detect_divergences can emit Price-vs-OI divergence when coverage
                # is sufficient (no events until enough buckets are recorded).
                d = attach_oi_series(d, _load_oi_history().get(symbol))
                d = attach_funding_series(d, _load_funding_history().get(symbol))
                divs = detect_divergences(d, symbol, timeframe) if ENABLE_DIVERGENCE_ENGINE else []
                vp_events = detect_volume_profile_divergence(d, symbol, timeframe) if ENABLE_VOLUME_PROFILE_DIVERGENCE_ENGINE else []
                harmonic_events = detect_harmonic_patterns(d, symbol, timeframe) if ENABLE_HARMONIC_PATTERN_ENGINE else []
                sqs = detect_squeeze_release(
                    d, symbol, timeframe,
                    min_squeeze_bars=3,
                    release_lookback_bars=int(os.environ.get("SQUEEZE_RELEASE_LOOKBACK_BARS", "4")),
                ) if ENABLE_VOLATILITY_SQUEEZE_ENGINE else []
                # Liquidation squeeze is enabled as a research detector using Coinalyze's
                # aggregated 24h liquidation context; missing data yields no event.
                liqs = detect_liquidation_squeeze(r, d, symbol, timeframe) if ENABLE_LIQUIDATION_SQUEEZE_ENGINE else []
                strategy_events: list[dict] = []
                if timeframe.lower() == "4h" and ENABLE_MACD_4H_ENGINE:
                    strategy_events.extend(detect_macd_4h(d, symbol, timeframe))
                if timeframe.lower() == "1h" and ENABLE_MA_COMPRESSION_ENGINE:
                    strategy_events.extend(detect_ma_compression_breakout(d, symbol, timeframe))
                if ENABLE_BREAKOUT_MOMENTUM_ENGINE:
                    strategy_events.extend(detect_breakout_momentum(d, symbol, timeframe))
                if ENABLE_DONCHIAN_RETEST_ENGINE:
                    strategy_events.extend(detect_donchian_retest(d, symbol, timeframe))
                if ENABLE_LIQUIDITY_SWEEP_ENGINE:
                    strategy_events.extend(detect_liquidity_sweep_reclaim(d, symbol, timeframe))
                if ENABLE_EMA_PULLBACK_ENGINE:
                    strategy_events.extend(detect_ema_pullback_continuation(d, symbol, timeframe))
                if ENABLE_ORDER_BLOCK_ENGINE:
                    strategy_events.extend(detect_order_block(d, symbol, timeframe))
                if ENABLE_BREAKER_BLOCK_ENGINE:
                    strategy_events.extend(detect_breaker_block(d, symbol, timeframe))
                if ENABLE_MITIGATION_BLOCK_ENGINE:
                    mitigation_events = detect_mitigation_block(d, symbol, timeframe)
                    if not ENABLE_MITIGATION_BLOCK_BULLISH_ENGINE:
                        mitigation_events = [
                            ev for ev in mitigation_events
                            if str(ev.get("event_type", "")).upper() != "MITIGATION_BLOCK_BULLISH"
                        ]
                    strategy_events.extend(mitigation_events)
                if ENABLE_SFP_ENGINE:
                    strategy_events.extend(detect_sfp(d, symbol, timeframe))
                if ENABLE_LIQUIDATION_CASCADE_FVG_ENGINE:
                    strategy_events.extend(detect_liquidation_cascade_fvg(r, d, symbol, timeframe))
                if ENABLE_CRT_ENGINE:
                    strategy_events.extend(detect_crt(d, symbol, timeframe))

                symbol_scanned_any = True
                tf_stats["scanned_buckets"] = int(tf_stats.get("scanned_buckets", 0)) + 1
                all_events = divs + vp_events + harmonic_events + sqs + liqs + strategy_events
                stats["events_total"] += len(all_events)
                stats["divergence_events"] += len(divs)
                stats["squeeze_events"] += len(sqs) + len(liqs)
                tf_stats["divergence_events"] += len(divs)
                tf_stats["squeeze_events"] += len(sqs) + len(liqs)

                for ev in all_events:
                    ev.setdefault("event_fact", {})["market_data_source"] = MARKET_DATA_SOURCE
                    ev["event_fact"]["execution_exchange"] = "BingX"
                    if _needs_signal_revision(ev.get("event_type")):
                        ev["event_fact"]["signal_revision"] = 1459
                    eid = ev.get("event_id")
                    if eid and eid not in seen_ids:
                        if not emit_event(ev):
                            raise EventJournalPersistenceError(
                                f"event journal write failed for {symbol}/{timeframe} bucket={bucket} event_id={eid}"
                            )
                        seen_ids.add(str(eid))
                    elif not eid:
                        log.warning(
                            "[EVENT_JOURNAL] detector emitted event without event_id symbol=%s timeframe=%s bucket=%s; not persisted",
                            symbol, timeframe.upper(), bucket,
                        )

                    # Only live/fresh events are eligible for the entry pipeline.
                    # Older recovered events remain in events.jsonl for audit but do
                    # not get promoted back into the trade cache after their expiry.
                    if _event_is_fresh(ev, now_ms, _event_max_age_min(ev)):
                        fresh.append(ev)

                # The checkpoint advances only after this bucket's detector run AND
                # every newly detected event has been durably appended to the journal.
                _mark_symbol_scanned(scan_state, symbol, timeframe, bucket)
                _save_timeframe_scan_state(scan_state)

            if symbol_scanned_any:
                tf_stats["scanned"] += 1
        except EventJournalPersistenceError as exc:
            _record_scan_error(stats, f"timeframe_{timeframe.lower()}_event_persistence", tf_stats)
            log.error("[SIGNALS] %s %s persistence failure; watermark remains before failed bucket: %s", timeframe.upper(), symbol, exc)
            continue
        except (BinanceRateLimitError, BingXRateLimitError) as exc:
            _record_scan_error(stats, f"timeframe_{timeframe.lower()}_rate_limit", tf_stats)
            venue = "BINANCE" if MARKET_DATA_SOURCE == "binance" else "BINGX"
            log.warning("[SIGNALS] %s %s Kline rate limit reached on %s; stopping this timeframe scan for the cycle: %s", venue, timeframe.upper(), symbol, exc)
            break
        except BinanceSymbolUnavailableError as exc:
            _record_scan_error(stats, f"timeframe_{timeframe.lower()}_symbol_unavailable", tf_stats)
            log.warning("[SIGNALS] %s %s market-data symbol unavailable on Binance; skipping symbol: %s", timeframe.upper(), symbol, exc)
            continue
        except Exception as exc:
            _record_scan_error(stats, f"timeframe_{timeframe.lower()}_fetch_detection", tf_stats)
            log.warning("[SIGNALS] %s %s fetch/detection error: %s", timeframe.upper(), symbol, exc)
    return fresh


def load_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict):
            val = obj.get("event_id")
            if val:
                ids.add(str(val))
    return ids


def load_terminal_event_ids(path: Path) -> set[str]:
    """Return event IDs explicitly retired by EVENT_TERMINAL records."""
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get("record_type") == "EVENT_TERMINAL" and obj.get("event_id"):
            ids.add(str(obj["event_id"]))
    return ids


def load_pre_order_drift_failure_counts(path: Path, terminal_ids: set[str] | None = None) -> dict[str, int]:
    """Count repeated PRE_ORDER_DRIFT_EXCEEDED outcomes per event.

    Counts are persisted in trades.jsonl through EXECUTION_ATTEMPT records, so the
    retry budget survives workflow runs without another state file. Terminal events
    are excluded because their retry budget has already been exhausted.
    """
    if not path.exists():
        return {}
    terminal_ids = terminal_ids or set()
    counts: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict) or obj.get("record_type") != "EXECUTION_ATTEMPT":
            continue
        event_id = str(obj.get("event_id") or "")
        if not event_id or event_id in terminal_ids:
            continue
        result = obj.get("result") or {}
        if isinstance(result, dict) and str(result.get("status", "")) == "PRE_ORDER_DRIFT_EXCEEDED":
            counts[event_id] = counts.get(event_id, 0) + 1
    return counts


def _should_load_sr_data_failure_counts() -> bool:
    """Whether an enabled S/R gate can reject events for unavailable data."""
    return bool(
        SR_4H_DIRECTIONAL_GATE_ENABLED
        or (AJAY_SR_ROOM_ENABLED and AJAY_SR_ROOM_MODE != "off")
        or _vst_short_supply_guard_enabled("SHORT", {"event_timeframe": "1h"})
    )


def load_sr_data_failure_counts(path: Path, terminal_ids: set[str] | None = None) -> dict[str, int]:
    """Count persisted retryable S/R data failures per event."""
    if not path.exists():
        return {}
    terminal_ids = terminal_ids or set()
    counts: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict) or obj.get("record_type") != "EXECUTION_ATTEMPT":
            continue
        event_id = str(obj.get("event_id") or "")
        if not event_id or event_id in terminal_ids:
            continue
        result = obj.get("result") or {}
        if isinstance(result, dict) and str(result.get("status", "")).upper() == "SR_DATA_UNAVAILABLE":
            counts[event_id] = counts.get(event_id, 0) + 1
    return counts


def load_cross_exchange_drift_failure_counts(path: Path, terminal_ids: set[str] | None = None) -> dict[str, int]:
    """Count repeated cross-exchange drift rejections per event.

    The count is persisted in ``trades.jsonl`` via EXECUTION_ATTEMPT records so a
    workflow restart cannot reset the retry budget and retry the same stale or
    inconsistent cross-exchange event forever.
    """
    if not path.exists():
        return {}
    terminal_ids = terminal_ids or set()
    counts: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict) or obj.get("record_type") != "EXECUTION_ATTEMPT":
            continue
        event_id = str(obj.get("event_id") or "")
        if not event_id or event_id in terminal_ids:
            continue
        result = obj.get("result") or {}
        if isinstance(result, dict) and str(result.get("status", "")) == "CROSS_EXCHANGE_DRIFT_EXCEEDED":
            counts[event_id] = counts.get(event_id, 0) + 1
    return counts


def _register_cross_exchange_drift_failure(event_id: str, failure_counts: dict[str, int]) -> tuple[int, bool]:
    """Record one cross-exchange drift rejection and report whether it is exhausted."""
    current_fail_count = failure_counts.get(event_id, 0) + 1
    failure_counts[event_id] = current_fail_count
    return current_fail_count, current_fail_count >= MAX_CROSS_EXCHANGE_DRIFT_REJECTIONS


def _rollback_terminal_reason(status: Any) -> str | None:
    """Return a terminal reason for a verified rollback that left no live position.

    ``opened_rolled_back`` is returned only after the rollback path verifies that
    the position is absent or confirms the residual close. Retrying the same event
    would otherwise reopen a position that can immediately hit the same protection
    failure on every scheduler cycle.
    """
    normalized = str(status or "").strip().lower()
    if normalized == "opened_rolled_back":
        return "EXECUTION_ROLLED_BACK"
    if normalized == "opened_rollback_unconfirmed":
        return "ENTRY_ROLLBACK_UNCONFIRMED"
    return None


def _postfill_setup_terminal_reason(status: Any, execution_result: dict[str, Any], actual_qty: float) -> str | None:
    """Terminalize post-fill guard outcomes so one signal cannot loop forever."""
    if not isinstance(execution_result, dict):
        return None
    failure_status = str(execution_result.get("entry_failure_status") or status or "")
    try:
        qty = abs(float(actual_qty))
    except (TypeError, ValueError, OverflowError):
        qty = float("nan")
    flat = math.isfinite(qty) and qty <= 1e-12 and execution_result.get("rolled_back") is True
    if failure_status == "PROTECTION_SETUP_INVALID":
        return "PROTECTION_SETUP_INVALID_ROLLED_BACK" if flat else None
    if failure_status == "TWO_TP_POST_FILL_GUARD":
        if flat:
            return "TWO_TP_POST_FILL_GUARD_ROLLED_BACK"
        # An unconfirmed rollback is terminal too: its durable position/cleanup
        # quarantine prevents a duplicate MARKET entry while reconciliation owns it.
        if execution_result.get("rollback_state_unknown") is True or execution_result.get("rolled_back") is not True:
            return "TWO_TP_POST_FILL_GUARD_UNCONFIRMED"
    return None


def load_successful_telegram_ids(path: Path) -> set[str]:
    """Return only event IDs for which Telegram actually reported success.

    A failed send must remain retryable on a later cycle. Historically the code
    used load_ids(ACTIONS), which incorrectly treated telegram_sent=false rows
    as already delivered forever.
    """
    ids: set[str] = set()
    if path == ACTIONS:
        rows = _iter_action_records()
        for obj in rows:
            if bool(obj.get("telegram_sent")) and obj.get("event_id"):
                ids.add(str(obj["event_id"]))
        return ids
    if not path.exists():
        return set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if isinstance(obj, dict) and bool(obj.get("telegram_sent")) and obj.get("event_id"):
            ids.add(str(obj["event_id"]))
    return ids


def send_pending_open_trade_notifications(
    current_positions: dict[tuple[str, str], dict],
    successful_ids: set[str],
) -> set[str]:
    """Retry Telegram alerts for already-open trades that were never confirmed delivered.

    This is independent of event freshness: a notification failure must not become
    permanent merely because the 1H event aged out of the scanning window.
    Returns event IDs attempted during this cycle so the normal candidate loop does
    not send the same retry twice.
    """
    attempted: set[str] = set()
    active = _load_active_trades()
    sentinel_flags = (
        "entry_order_resolution_pending",
        "protection_cleanup_only",
        "close_cleanup_pending",
        "close_notification_pending",
        "close_journal_pending",
    )
    sentinel_prefixes = ("ENTRY_ORDER_PENDING_", "ROLLBACK_CLEANUP_")
    for event_id, trade in active.items():
        event_id = str(event_id)
        if not isinstance(trade, dict):
            continue
        if (
            trade.get("closed", False)
            or event_id in successful_ids
            or any(bool(trade.get(flag)) for flag in sentinel_flags)
            or event_id.upper().startswith(sentinel_prefixes)
        ):
            continue

        symbol = str(trade.get("symbol", ""))
        direction = str(trade.get("direction", "")).upper()
        bx_symbol = to_bx_symbol(symbol)
        if not bx_symbol or (bx_symbol, direction) not in current_positions:
            continue

        event = {
            "event_id": event_id,
            "symbol": symbol,
            "timeframe": str(trade.get("timeframe") or (trade.get("setup") or {}).get("event_timeframe") or "1h").lower(),
            "direction": direction,
            "event_type": trade.get("event_type", "TRADE_OPEN"),
            "timestamps": {},
            "event_fact": {},
        }
        position = current_positions[(bx_symbol, direction)]
        execution = {
            "status": "OPENED_CONFIRMED_RETRY",
            "mode": EXECUTION_MODE,
            "order_id": None,
            "position": position,
        }
        setup = trade.get("setup", {}) if isinstance(trade.get("setup"), dict) else {}
        msg = format_signal(event, setup=setup, execution=execution, score=trade.get("score"))
        attempted.add(event_id)
        try:
            sent = bool(send_tg(msg))
        except Exception as exc:
            sent = False
            log.error("[TELEGRAM] Pending-open retry exception for %s %s (%s): %s", direction, symbol, event_id, exc)
        record_action({
            "event_id": event_id,
            "symbol": symbol,
            "direction": direction,
            "score": trade.get("score"),
            "event_type": trade.get("event_type"),
            "telegram_sent": sent,
            "telegram_kind": "open_retry",
            "execution_status": "OPENED_CONFIRMED_RETRY",
            "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
        })
        if sent:
            successful_ids.add(event_id)
            log.info("[TELEGRAM] Pending open notification delivered for %s %s (%s).", direction, symbol, event_id)
        else:
            log.error("[TELEGRAM] Pending open notification failed for %s %s (%s); will retry.", direction, symbol, event_id)
    return attempted


def _load_symbol_quarantines(path: Path, now_ms: int, max_consecutive_losses: int, quarantine_min: float) -> dict[str, int]:
    """Return symbols temporarily quarantined after repeated confirmed losses.

    State is derived from the append-only trade journal, so a clean start needs no
    separate legacy file. Only confirmed TRADE_CLOSE records participate.
    """
    if max_consecutive_losses <= 0 or quarantine_min <= 0 or not path.exists():
        return {}
    closes: dict[str, list[dict]] = {}
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("record_type") != "TRADE_CLOSE":
                    continue
                symbol = str(obj.get("symbol") or "").strip().upper()
                closed_ts = int(_safe_float(obj.get("closed_ts"), 0.0))
                pnl = _safe_float(obj.get("realized_pnl_pct"), 0.0)
                if not symbol or closed_ts <= 0 or closed_ts > now_ms:
                    continue
                closes.setdefault(symbol, []).append({"ts": closed_ts, "pnl": pnl})
    except OSError:
        return {}

    out: dict[str, int] = {}
    window_ms = int(quarantine_min * 60_000)
    for symbol, rows in closes.items():
        rows.sort(key=lambda x: x["ts"])
        streak = 0
        for row in reversed(rows):
            if row["pnl"] < 0:
                streak += 1
                if streak >= max_consecutive_losses:
                    most_recent_loss_ts = int(rows[-1]["ts"])
                    if now_ms - most_recent_loss_ts < window_ms:
                        out[symbol] = most_recent_loss_ts + window_ms
                    break
            else:
                break
    return out


def _symbol_on_quarantine(symbol: str, quarantines: dict[str, int], now_ms: int) -> bool:
    until = int(quarantines.get(str(symbol).strip().upper(), 0) or 0)
    return until > now_ms


def _load_recent_symbol_losses(path: Path) -> dict[str, int]:
    """Return the latest confirmed LOSS close timestamp per symbol.

    DATA_ERROR/missing PnL is deliberately ignored: unknown results must never
    trigger the repeat-entry safety rule.
    """
    if not path.exists():
        return {}
    latest: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if obj.get("record_type") != "TRADE_CLOSE":
                continue
            pnl = obj.get("realized_pnl_pct")
            if not isinstance(pnl, (int, float)):
                continue
            if not math.isfinite(float(pnl)) or float(pnl) >= 0:
                continue
            symbol = str(obj.get("symbol") or "").strip().upper()
            try:
                closed_ts = int(obj.get("closed_ts") or 0)
            except (TypeError, ValueError):
                closed_ts = 0
            if symbol and closed_ts > 0:
                latest[symbol] = max(latest.get(symbol, 0), closed_ts)
    except Exception as exc:
        log.warning("[RISK] recent-loss state read failed: %s", exc)
    return latest


def _entry_quality_gate(
    *,
    ev: dict[str, Any],
    row: Any,
    direction: str,
    now_ms: int,
    recent_loss_ts: dict[str, int],
) -> tuple[bool, list[str], bool]:
    """Evaluate targeted entry vetoes without relying on the legacy score.

    Returns (allowed, reasons, terminal). Temporary recent-loss cooldowns are
    non-terminal so the event can be retried after the cooldown window.
    """
    if not ENTRY_QUALITY_GATE_ENABLED:
        return True, [], False

    event_type = str(ev.get("event_type", "")).upper()
    symbol = str(ev.get("symbol", "")).strip().upper()
    d = str(direction).upper()
    # Missing/invalid OI is unknown, not a measured 0% change. Do not let an
    # absent value accidentally trigger or bypass a numerical OI threshold.
    oi24: float | None = None
    try:
        raw_oi24 = getattr(row, "oi_chg24_pct", None)
        if raw_oi24 not in (None, ""):
            parsed_oi24 = float(raw_oi24)
            if math.isfinite(parsed_oi24):
                oi24 = parsed_oi24
    except (TypeError, ValueError):
        pass
    cvd24 = None
    try:
        raw_cvd24 = getattr(row, "cvd24", None)
        value = float(raw_cvd24) if raw_cvd24 not in (None, "") else float("nan")
        if math.isfinite(value):
            cvd24 = value
    except (TypeError, ValueError):
        pass
    liq_long24 = None
    try:
        raw_liq_long24 = getattr(row, "liq_long24", None)
        value = float(raw_liq_long24) if raw_liq_long24 not in (None, "") else float("nan")
        if math.isfinite(value):
            liq_long24 = value
    except (TypeError, ValueError):
        pass

    reasons: list[str] = []
    temporary_reasons: list[str] = []
    if ENTRY_WEAK_ENGINE_BLOCK_ENABLED and event_type in ENTRY_BLOCKED_EVENT_TYPES:
        reasons.append(f"WEAK_EVENT_TYPE:{event_type}")
    if SHORT_OI_VETO_ENABLED and d == "SHORT" and oi24 is not None and oi24 < SHORT_OI_VETO_PCT:
        reasons.append(f"SHORT_OI:{oi24:.2f}%<{SHORT_OI_VETO_PCT:.2f}%")
    if (
        COMPOUND_CVD_LIQ_VETO_ENABLED
        and d == "LONG"
        and cvd24 is not None
        and liq_long24 is not None
        and cvd24 < COMPOUND_CVD_MAX
        and liq_long24 >= COMPOUND_LIQ_LONG_MIN
    ):
        reasons.append(f"CVD_LIQ:cvd={cvd24:.2f}<{COMPOUND_CVD_MAX:.2f},liq_long24={liq_long24:.0f}>={COMPOUND_LIQ_LONG_MIN:.0f}")
    if SYMBOL_LOSS_COOLDOWN_MIN > 0 and symbol:
        last_loss_ts = int(recent_loss_ts.get(symbol, 0) or 0)
        age_min = (now_ms - last_loss_ts) / 60_000.0 if last_loss_ts > 0 else None
        if age_min is not None and 0 <= age_min <= SYMBOL_LOSS_COOLDOWN_MIN:
            reason = f"RECENT_SYMBOL_LOSS:{age_min:.1f}m<{SYMBOL_LOSS_COOLDOWN_MIN:.1f}m"
            reasons.append(reason)
            temporary_reasons.append(reason)
    # Only a pure recent-loss cooldown is temporary. Any permanent veto that
    # accompanies it must still terminalize the event in enforce mode; otherwise
    # the same permanently invalid event can be retried on every later cycle.
    terminal = bool(reasons) and not temporary_reasons or (bool(reasons) and len(temporary_reasons) < len(reasons))
    return not reasons, reasons, terminal


def _long_market_risk_gate_reasons(row: Any) -> list[str]:
    """Return approved long-only crowding/OI/funding veto reasons.

    Missing or malformed values are unknown, not a numeric zero, and therefore
    do not independently trigger a veto (owner-approved B4 semantics).
    """
    if not LONG_LS_GATE_ENABLED:
        return []

    def finite_attr(name: str) -> float | None:
        try:
            raw = getattr(row, name, None)
            if raw in (None, ""):
                return None
            value = float(raw)
            return value if math.isfinite(value) else None
        except (TypeError, ValueError, OverflowError):
            return None

    reasons: list[str] = []
    ls = finite_attr("ls_accounts")
    oi4h = finite_attr("oi_chg4h_pct")
    funding = finite_attr("fr_oiw")
    if ls is not None and ls > LONG_LS_MAX:
        reasons.append(f"LONG_LS:{ls:.5f}>{LONG_LS_MAX:.5f}")
    if oi4h is not None and oi4h > LONG_OI_CHG4H_MAX:
        reasons.append(f"LONG_OI4H:{oi4h:.5f}%>{LONG_OI_CHG4H_MAX:.5f}%")
    if funding is not None and LONG_FR_BAND_MIN <= funding <= LONG_FR_BAND_MAX:
        reasons.append(f"LONG_FR:{funding:.8g} in [{LONG_FR_BAND_MIN:.8g},{LONG_FR_BAND_MAX:.8g}]")
    return reasons


def _long_btc_regime_veto_reason(direction: str, trend_snapshot: Any, enabled: bool | None = None) -> str | None:
    """Only permit LONG when the causal BTC regime is explicitly bullish.

    SHORT is never evaluated by this veto. Unknown/missing BTC context fails
    closed for LONG as required by the approved research plan. The global
    TREND_FILTER_MODE remains shadow.
    """
    apply_veto = LONG_BTC_VETO_ENABLED if enabled is None else bool(enabled)
    if not apply_veto or str(direction or "").upper() != "LONG":
        return None
    if not isinstance(trend_snapshot, dict):
        return "LONG_BTC_REGIME:NO_DATA"
    raw = trend_snapshot.get("btc_regime")
    regime = str(raw or "UNKNOWN").strip().upper()
    if regime in {"BULL", "BULLISH"}:
        return None
    # The BTC contract's own trend snapshot marks the cross-asset BTC field as
    # SELF. For BTC itself, use its causal 4H trend label; do not unconditionally
    # veto every BTC LONG simply because BTC cannot be its own cross-asset input.
    if regime == "SELF":
        own_4h = str(trend_snapshot.get("trend_4h") or "UNKNOWN").strip().upper()
        if own_4h in {"BULL", "BULLISH"}:
            return None
        if own_4h in {"", "UNKNOWN", "NONE", "N/A"}:
            own_4h = "NO_DATA"
        return f"LONG_BTC_REGIME_SELF_{own_4h}"
    if regime in {"", "UNKNOWN", "NONE", "N/A"}:
        regime = "NO_DATA"
    return f"LONG_BTC_REGIME:{regime}"


def _entry_drift_pct(signal_price: float, trigger_price: float, direction: str) -> float | None:
    """Absolute percentage distance from signal price to trigger price.

    This is a signal-decay metric, not trade PnL slippage: a SHORT trigger below
    the signal is still a late entry and therefore carries positive drift.
    Direction is accepted for API clarity and future policy expansion.
    """
    _ = direction
    signal_price = _safe_float(signal_price, 0.0)
    trigger_price = _safe_float(trigger_price, 0.0)
    if signal_price <= 0 or trigger_price <= 0:
        return None
    return abs(trigger_price - signal_price) / signal_price * 100.0


# These event engines already confirm a sweep/rejection, pullback rejection, or
# momentum release on the source timeframe. Requiring a second 15m touch of the
# same reference level can delay/lose the intended continuation entry.
_CONTINUATION_AFTER_SOURCE_CONFIRMATION_ENGINES = {
    "SFP", "BREAKER_BLOCK", "MITIGATION_BLOCK", "EMA_PULLBACK", "LIQUIDITY_SWEEP",
    "VOLATILITY_SQUEEZE", "BREAKOUT_MOMENTUM",
}

# When the 4H Demand/Supply gate is enabled, these 1H reversal/structure events
# defer their direction check to that gate instead of requiring same-side 4H EMA.
# With the gate disabled they return to the normal causal 4H strategy-context check.
_1H_REVERSAL_ENGINES_DEFERRED_TO_4H_SR = {
    "SFP", "LIQUIDITY_SWEEP", "BREAKER_BLOCK", "CRT",
}


def _event_uses_15m_retest(ev: dict[str, Any], *, trigger_required: bool = True) -> bool:
    if not trigger_required:
        return False
    fact = ev.get("event_fact") if isinstance(ev.get("event_fact"), dict) else {}
    if not bool(fact.get("requires_retest")):
        return False
    engine = str(fact.get("engine") or "").strip().upper()
    return engine not in _CONTINUATION_AFTER_SOURCE_CONFIRMATION_ENGINES


def _defer_1h_reversal_to_4h_sr(ev: dict[str, Any]) -> bool:
    timeframe = str(ev.get("timeframe") or "").strip().lower()
    fact = ev.get("event_fact") if isinstance(ev.get("event_fact"), dict) else {}
    engine = str(fact.get("engine") or "").strip().upper()
    return bool(
        SR_4H_DIRECTIONAL_GATE_ENABLED
        and timeframe == "1h"
        and engine in _1H_REVERSAL_ENGINES_DEFERRED_TO_4H_SR
    )


def _entry_adverse_drift_pct(signal_price: float, trigger_price: float, direction: str) -> float | None:
    """Return only adverse movement; favorable retest movement is not decay."""
    signal = _safe_float(signal_price, 0.0)
    trigger = _safe_float(trigger_price, 0.0)
    side = str(direction or "").strip().upper()
    if signal <= 0 or trigger <= 0 or side not in {"LONG", "SHORT"}:
        return None
    adverse = (trigger - signal) if side == "LONG" else (signal - trigger)
    return max(0.0, adverse) / signal * 100.0


def _entry_drift_metric_for_policy(entry_trigger_policy: Any):
    """Select one drift policy and reuse it for pre-order and post-fill checks."""
    if str(entry_trigger_policy or "").strip().upper() == "RETEST":
        return _entry_adverse_drift_pct
    return _entry_drift_pct


def load_successful_trade_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        if str(obj.get("record_type", "")) == "EVENT_TERMINAL":
            event_id = obj.get("event_id")
            if event_id:
                ids.add(str(event_id))
            continue

        result = obj.get("result", {})
        if not isinstance(result, dict):
            continue
        status = str(result.get("status", "")).lower()
        if status in {"opened_protected", "opened_protection_check_required", "opened", "opened_protection_failed", "already_executed", "reconciled_adopted"}:
            event_id = obj.get("event_id")
            if event_id:
                ids.add(str(event_id))
    return ids


def append_jsonl(path: Path, obj: dict, *, durable: bool = False) -> None:
    """Append one standards-compliant JSON row to a JSONL journal.

    Actions, events and trades share this writer. Sanitize at this common
    persistence boundary so NaN/Infinity and dataclasses cannot leak into a
    journal just because a caller bypassed ``record_action``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_obj = _journal_safe(obj)
    serialized = json.dumps(safe_obj, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(serialized)
        f.flush()
        if durable:
            os.fsync(f.fileno())


def emit_event(ev: dict) -> bool:
    """Append one event to the durable source-of-truth journal.

    The caller must not advance scheduler state if this returns False.
    """
    try:
        append_jsonl(EVENTS, ev, durable=True)
        return True
    except (OSError, TypeError, ValueError) as exc:
        log.error("[EVENT_JOURNAL] durable write failed event_id=%s error=%s", ev.get("event_id"), exc)
        return False


def record_trade(obj: dict) -> None:
    append_jsonl(TRADES, {"app_version": APP_VERSION, **obj})


def _build_reconciled_setup(
    *,
    avg_price: float,
    direction: str,
    risk_pct: float,
    tp_levels: list[dict],
    risk_pct_source: str,
    invalidation_price: float | None = None,
) -> dict[str, Any]:
    """Create explicit, internally consistent setup metrics from live protection.

    For recovered positions these are inferred from the currently observed
    stop/TP orders, not the missing original signal. The source fields keep that
    distinction visible in later analytics.
    """
    entry = _safe_float(avg_price, 0.0)
    risk = _safe_float(risk_pct, 0.0)
    side = str(direction or "").upper()
    if entry <= 0 or risk <= 0 or side not in {"LONG", "SHORT"}:
        raise ValueError("cannot infer reconciled setup without valid entry, direction and risk")

    inferred: list[dict[str, Any]] = []
    for level in tp_levels if isinstance(tp_levels, list) else []:
        if not isinstance(level, dict):
            continue
        pnl_pct = _safe_float(level.get("pnl_pct"), float("nan"))
        if not math.isfinite(pnl_pct):
            tp_price = _safe_float(level.get("price"), 0.0)
            if tp_price <= 0:
                continue
            pnl_pct = ((tp_price - entry) / entry * 100.0) if side == "LONG" else ((entry - tp_price) / entry * 100.0)
        if pnl_pct <= 0:
            continue
        fraction = _safe_float(level.get("close_fraction"), 0.0)
        if fraction <= 0:
            level_qty = _safe_float(level.get("qty"), 0.0)
            fraction = level_qty if level_qty > 0 else 0.0
        if fraction <= 0:
            continue
        inferred.append({
            "leg": str(level.get("leg") or f"tp{len(inferred) + 1}"),
            "pnl_pct": pnl_pct,
            "close_fraction": fraction,
        })

    if not inferred:
        raise ValueError("cannot infer reconciled setup without a valid live take-profit order")

    total_fraction = sum(item["close_fraction"] for item in inferred)
    if not math.isfinite(total_fraction) or total_fraction <= 0:
        raise ValueError("cannot infer reconciled TP weights")
    for item in inferred:
        item["close_fraction"] /= total_fraction

    per_level_rr = [item["pnl_pct"] / risk for item in inferred]
    target_rr = max(per_level_rr)
    weighted_rr = sum(rr * item["close_fraction"] for rr, item in zip(per_level_rr, inferred))
    farthest = max(inferred, key=lambda item: item["pnl_pct"])
    target_price = entry * (1.0 + farthest["pnl_pct"] / 100.0) if side == "LONG" else entry * (1.0 - farthest["pnl_pct"] / 100.0)

    return {
        "event_type": "RECONCILED_POSITION",
        "risk_pct": risk,
        "risk_pct_source": str(risk_pct_source),
        "target_rr": target_rr,
        "planned_weighted_rr": weighted_rr,
        "effective_weighted_rr": weighted_rr,
        "tp_mode": "single_tp" if len(inferred) == 1 else ("two_tp" if len(inferred) == 2 else "multi_tp"),
        "effective_tp_levels": inferred,
        "tp_levels": inferred,
        "entry_reference": entry,
        "invalidation_price": invalidation_price if invalidation_price and invalidation_price > 0 else None,
        "target_price": target_price,
        "reconciliation_metrics_source": "LIVE_EXCHANGE_PROTECTION",
    }


def _record_reconciled_trade_open(
    symbol: str,
    direction: str,
    avg_price: float,
    qty: float,
    *,
    event_id: str,
    tp_orders: list[dict],
    sl_result: dict,
    setup: dict | None = None,
) -> None:
    """Journal an exchange position adopted by reconciliation in the TRADE_OPEN schema."""
    trade_id = "TR_" + hashlib.sha256(str(event_id).encode("utf-8")).hexdigest()[:24].upper()
    observed_ts = int(time.time() * 1000)
    setup_payload = setup if isinstance(setup, dict) else {
        "event_type": "RECONCILED_POSITION",
        "risk_pct": None,
        "risk_pct_source": "UNKNOWN",
        "target_rr": None,
        "planned_weighted_rr": None,
        "effective_weighted_rr": None,
        "tp_levels": [],
        "effective_tp_levels": [],
        "reconciliation_metrics_source": "UNKNOWN",
    }
    record_trade({
        "record_type": "TRADE_OPEN",
        "trade_id": trade_id,
        "event_id": event_id,
        "symbol": symbol,
        "direction": direction,
        "signal": {
            "event_type": "RECONCILED_POSITION",
            "timeframe": "1h",
            "signal_price": avg_price,
            "score": None,
            "detected_at_ts": None,
            "event_fact": {"reconciliation": True},
        },
        "execution": {
            "requested_price": avg_price,
            "signal_price": avg_price,
            "actual_entry_price": avg_price,
            "actual_qty": abs(qty),
            "order_id": None,
            "status": "reconciled_adopted",
            "slippage_pct": None,
            "adverse_slippage_pct": None,
            "fill_ts_ms": None,
        },
        "result": {
            "status": "reconciled_adopted",
            "position": {
                "symbol": symbol,
                "positionSide": direction,
                "positionAmt": abs(qty),
                "avgPrice": avg_price,
            },
            "protection": {"tp_orders": tp_orders, "sl_result": sl_result},
            "reconciliation": True,
        },
        "protection": {"tp_orders": tp_orders, "sl_result": sl_result},
        "setup": setup_payload,
        "planned_metrics": {
            "target_rr": setup_payload.get("target_rr"),
            "planned_weighted_rr": setup_payload.get("planned_weighted_rr"),
            "effective_weighted_rr": setup_payload.get("effective_weighted_rr"),
            "tp_mode": setup_payload.get("tp_mode"),
            "effective_tp_levels": setup_payload.get("effective_tp_levels", []),
            "realized_rr": None,
        },
        "reconciliation": True,
        "entry_time_source": "RECONCILIATION_OBSERVED",
        "status": "reconciled_adopted",
        "ts": observed_ts,
    })


def record_action(obj: dict) -> None:
    # Sanitize every action at the persistence boundary (not only candidate
    # decisions) so dataclasses and non-finite floats cannot create truncated or
    # non-standard JSON rows. The sanitized object is also what reaches disk.
    obj = _journal_safe(obj)
    # Rotate before writing, not only at workflow startup. This protects manual
    # runs and a single unusually verbose workflow cycle from exceeding GitHub's
    # per-file size limit. Existing records are retained in verified gzip history.
    serialized = json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n"
    incoming_bytes = len(serialized.encode("utf-8"))
    if incoming_bytes > ACTION_JOURNAL_ROTATE_BYTES:
        raise ValueError("single action record exceeds the configured journal rotation limit")
    rotate_jsonl_gzip(
        ACTIONS,
        threshold_bytes=ACTION_JOURNAL_ROTATE_BYTES,
        incoming_bytes=incoming_bytes,
    )
    # If a process was killed mid-write, isolate the truncated last record from
    # the next JSONL row so later records remain independently readable.
    if ACTIONS.exists() and ACTIONS.stat().st_size:
        with ACTIONS.open("rb") as current:
            current.seek(-1, os.SEEK_END)
            has_newline = current.read(1) == b"\n"
        if not has_newline:
            with ACTIONS.open("ab") as current:
                current.write(b"\n")
                current.flush()
    append_jsonl(ACTIONS, obj)


def calculate_execution_slippage(
    signal_price: float, actual_entry_price: float, direction: str,
    pre_order_price: float | None = None,
) -> dict:
    try:
        signal_price = float(signal_price)
        actual_entry_price = float(actual_entry_price)
        pre_order = float(pre_order_price) if pre_order_price is not None else None
    except (TypeError, ValueError):
        return {"slippage_pct": None, "adverse_slippage_pct": None}
    if signal_price <= 0 or actual_entry_price <= 0:
        return {"slippage_pct": None, "adverse_slippage_pct": None}
    d = str(direction).upper()
    signed_total = (actual_entry_price - signal_price) / signal_price * 100.0
    signal_to_order = None
    execution_move = None
    if pre_order and pre_order > 0:
        signal_to_order = (pre_order - signal_price) / signal_price * 100.0
        execution_move = (actual_entry_price - pre_order) / pre_order * 100.0
    def adverse(x):
        if x is None: return None
        return max(0.0, x) if d == "LONG" else max(0.0, -x)
    return {
        "slippage_pct": signed_total,
        "adverse_slippage_pct": adverse(signed_total),
        "signal_to_order_drift_pct": signal_to_order,
        "execution_slippage_pct": execution_move,
        "adverse_execution_slippage_pct": adverse(execution_move),
    }


def check_funding_filter(
    row: Any,
    direction: str,
    event_type: str | None = None,
    max_short_adverse: float | None = None,
    max_long_adverse: float | None = None,
) -> tuple[bool, str]:
    """Apply directional funding safety vetoes.

    Funding is stored in percentage-point units (0.10 == +0.10%).
    Extreme funding is a safety veto for every engine; liquidation squeezes
    additionally use tighter directional limits. Missing/invalid funding is
    policy-controlled by ``FUNDING_REQUIRED`` rather than silently hidden.
    Explicit thresholds remain supported for tests/backward compatibility.
    """
    if row is None:
        return (False, "FUNDING_REQUIRED_NO_ROW") if FUNDING_REQUIRED else (True, "NO_ROW")
    fr = getattr(row, "fr_oiw", None)
    if fr is None:
        return (False, "FUNDING_REQUIRED_NO_FUNDING_DATA") if FUNDING_REQUIRED else (True, "NO_FUNDING_DATA")
    try:
        fr_val = float(fr)
    except (TypeError, ValueError):
        return (False, "FUNDING_REQUIRED_INVALID_FUNDING_DATA") if FUNDING_REQUIRED else (True, "INVALID_FUNDING_DATA")
    if not math.isfinite(fr_val):
        return (False, "FUNDING_REQUIRED_INVALID_FUNDING_DATA") if FUNDING_REQUIRED else (True, "INVALID_FUNDING_DATA")

    d = str(direction).strip().upper()
    if d not in {"LONG", "SHORT"}:
        return False, "INVALID_DIRECTION"
    event_upper = str(event_type or "").upper()
    is_liq_squeeze = _is_liquidation_squeeze_event(event_upper)

    # Extreme funding is a universal safety veto. Only actual liquidation-squeeze
    # events get the tighter directional crowding limits; volatility squeeze release
    # is a different mechanism and must not inherit liquidation-funding semantics.
    short_limit = MAX_SHORT_SQUEEZE_ADVERSE_FUNDING if is_liq_squeeze else EXTREME_SHORT_FUNDING
    long_limit = MAX_LONG_SQUEEZE_ADVERSE_FUNDING if is_liq_squeeze else EXTREME_LONG_FUNDING
    if max_short_adverse is not None:
        short_limit = float(max_short_adverse)
    if max_long_adverse is not None:
        long_limit = float(max_long_adverse)

    if d == "SHORT" and fr_val < short_limit:
        scope = "SQUEEZE" if is_liq_squeeze else "OVERRIDE"
        return False, f"ADVERSE_FUNDING_SHORT_{scope} (fr={fr_val:.4f} < {short_limit:.4f})"
    if d == "LONG" and fr_val > long_limit:
        scope = "SQUEEZE" if is_liq_squeeze else "OVERRIDE"
        return False, f"ADVERSE_FUNDING_LONG_{scope} (fr={fr_val:.4f} > {long_limit:.4f})"

    if not is_liq_squeeze:
        return True, "OK_NORMAL_FUNDING_NOT_FILTERED"
    return True, "OK"


def resolve_symbol_direction_conflicts(
    opportunities: list[dict], *, preserve_symbols: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Resolve true LONG/SHORT conflicts; optionally retain unresolved symbols.

    The existing best_opportunities_map has already deduplicated multiple events
    in the same (symbol, direction). For ordinary symbols, score is primary and
    4H is the deterministic tie-break. When the preliminary SR fetch was
    inconclusive, callers may preserve both directions for independent final
    pre-order checks; an opened position still prevents an opposite second entry.
    """
    by_symbol: dict[str, list[dict]] = {}
    for opp in opportunities:
        by_symbol.setdefault(str(opp.get("symbol", "")), []).append(opp)

    kept: list[dict] = []
    rejected: list[dict] = []
    preserve = {str(symbol).upper() for symbol in (preserve_symbols or set())}
    tf_rank = {"4h": 2, "1h": 1}
    for symbol, items in by_symbol.items():
        directions = {str(x.get("direction", "")).upper() for x in items}
        if len(directions) <= 1 or str(symbol).upper() in preserve:
            kept.extend(items)
            continue

        ranked = sorted(
            items,
            key=lambda x: (
                float(x.get("score", 0.0)),
                tf_rank.get(str(x.get("event", {}).get("timeframe", "1h")).lower(), 0),
                1 if "SQUEEZE" in str(x.get("event", {}).get("event_type", "")).upper() else 0,
                int(x.get("event", {}).get("timestamps", {}).get("detected_at_ts", 0) or 0),
            ),
            reverse=True,
        )
        winner = ranked[0]
        winner.setdefault("conflict_events", [])
        kept.append(winner)
        for loser in ranked[1:]:
            winner["conflict_events"].append({
                "event_id": loser.get("event_id"),
                "event_type": loser.get("event", {}).get("event_type"),
                "timeframe": loser.get("event", {}).get("timeframe", "1h"),
                "direction": loser.get("direction"),
                "score": float(loser.get("score", 0.0)),
            })
            loser["conflict_rejected_against"] = {
                "direction": winner.get("direction"),
                "score": winner.get("score"),
                "timeframe": winner.get("event", {}).get("timeframe"),
                "event_id": winner.get("event_id"),
            }
            rejected.append(loser)
    return kept, rejected


def _resolve_opportunity_conflicts(
    opportunities: list[dict], *, preserve_symbols: set[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Resolve conflicts among executable strategies, not paper-only divergences."""
    if not DIVERGENCE_SHADOW_ONLY:
        return resolve_symbol_direction_conflicts(opportunities, preserve_symbols=preserve_symbols)
    shadow_divergences = [
        item for item in opportunities
        if _is_divergence_event(item.get("event") if isinstance(item.get("event"), dict) else {})
    ]
    executable = [
        item for item in opportunities
        if not _is_divergence_event(item.get("event") if isinstance(item.get("event"), dict) else {})
    ]
    executable, rejected = resolve_symbol_direction_conflicts(
        executable, preserve_symbols=preserve_symbols,
    )
    return executable + shadow_divergences, rejected


_RETRYABLE_SR_4H_REJECTION_REASONS = {
    # These describe the current market snapshot, not permanent invalidity of
    # the originating event. A later fresh cycle may have a new/closer zone.
    "NO_VALID_DEMAND_OR_SUPPLY_ZONE",
    "AMBIGUOUS_NEAREST_DEMAND_SUPPLY_ZONE",
    "NO_DIRECTIONAL_ZONE_WITHIN_DISTANCE",
    "DIRECTION_CONTRADICTS_CURRENT_ZONE",
}


def _sr_4h_rejection_is_retryable(reason: Any) -> bool:
    return str(reason or "").strip().upper() in _RETRYABLE_SR_4H_REJECTION_REASONS


_RETRYABLE_SR_ROOM_REJECTION_REASONS = {
    "ENTRY_IN_OPPOSING_ZONE",
    "OPPOSING_ZONE_BEFORE_TP1",
}


def _sr_room_rejection_is_retryable(reason: Any) -> bool:
    return str(reason or "").strip().upper() in _RETRYABLE_SR_ROOM_REJECTION_REASONS


def prefilter_opposite_directions_by_sr(
    opportunities: list[dict[str, Any]],
    *,
    snapshot_getter: Any,
    price_getter: Any,
    evaluator: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter true LONG/SHORT conflicts using one 4H Futures snapshot per symbol.

    Fetch/evaluation errors are explicitly deferred, not treated as a rejection;
    the mandatory independent pre-order gate remains responsible for fail-closed
    execution. The return decisions let the caller durably journal rejections.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in opportunities:
        grouped.setdefault(str(item.get("symbol", "")).upper(), []).append(item)

    filtered: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for symbol, items in grouped.items():
        directions = {str(item.get("direction", "")).upper() for item in items}
        if not ({"LONG", "SHORT"} <= directions):
            filtered.extend(items)
            continue
        try:
            snapshot = snapshot_getter(symbol)
            current_price = float(price_getter(symbol, snapshot=snapshot))
            if not math.isfinite(current_price) or current_price <= 0:
                raise ValueError(f"invalid Futures price {current_price!r}")
        except Exception as exc:
            for item in items:
                decisions.append({"status": "DEFERRED", "opportunity": item, "error": str(exc)})
                filtered.append(item)
            continue

        for item in items:
            direction = str(item.get("direction", "")).upper()
            try:
                result = evaluator(snapshot, current_price=current_price, direction=direction)
            except Exception as exc:
                decisions.append({"status": "DEFERRED", "opportunity": item, "error": str(exc)})
                filtered.append(item)
                continue
            if result.get("reject"):
                decisions.append({"status": "REJECTED", "opportunity": item, "gate_result": result})
                continue
            item.setdefault("setup", {})["sr_prefilter"] = _journal_safe(result)
            decisions.append({"status": "PASSED", "opportunity": item, "gate_result": result})
            filtered.append(item)
    return filtered, decisions


def _preflight_minimum_terminal_reason(error: Any) -> str | None:
    """Classify exchange minimum failures using BingX's actual error wording."""
    normalized = "".join(ch for ch in str(error or "").lower() if ch.isalnum())
    if "minqty" in normalized or "trademinquantity" in normalized:
        return "MIN_QTY_NOT_REACHABLE"
    if any(token in normalized for token in (
        "minnotional", "minusdt", "trademinusdt", "minsizeusd",
    )):
        return "MIN_NOTIONAL_NOT_REACHABLE"
    return None


def _score_gate_passed(score: float, direction: str) -> bool:
    """Return whether the setup meets the configured directional score threshold."""
    value = _safe_float(score, 0.0)
    threshold = MIN_SHORT_SCORE if str(direction).upper() == "SHORT" else MIN_SCORE
    return threshold <= 0 or value >= threshold


def calculate_setup_score(
    ev: dict,
    coinalyze_row: Any,
    df_15m: pd.DataFrame,
    trigger_diagnostic: dict | None = None,
) -> float:
    score = 50.0
    fact = ev.get("event_fact", {})
    direction = str(ev.get("direction", "LONG")).upper()
    event_type = str(ev.get("event_type", "")).upper()

    try:
        delta_atr = float(fact.get("price_delta_atr", 0))
    except (TypeError, ValueError):
        delta_atr = 0.0

    if delta_atr >= 1.0:
        score += 15.0
    elif delta_atr >= 0.5:
        score += 10.0

    if event_type.endswith(("_RSI", "_MACD", "_MACD_HIST", "_STOCH", "_OBV", "_OI", "_FR_OIW_Z", "_MFI", "_CMF")):
        score += 15.0

    if "CVD" in event_type:
        score += 15.0

    # Standalone engines get an explicit identity bonus instead of being hidden
    # inside the generic divergence score. These remain capped at 100.
    if event_type == "MACD_4H_BULLISH_CROSS" or event_type == "MACD_4H_BEARISH_CROSS":
        score += 25.0
    elif event_type == "MA_COMPRESSION_BREAKOUT":
        score += 25.0
    elif event_type == "BREAKOUT_MOMENTUM":
        score += 30.0
    elif event_type == "DONCHIAN_RETEST_BREAKOUT":
        score += 25.0
    elif event_type == "LIQUIDITY_SWEEP_RECLAIM":
        score += 25.0
    elif event_type == "EMA_PULLBACK_CONTINUATION":
        score += 20.0
    elif event_type.startswith("ORDER_BLOCK_"):
        score += 20.0
    elif event_type.startswith("BREAKER_BLOCK_"):
        score += 20.0
    elif event_type.startswith("MITIGATION_BLOCK_"):
        score += 20.0
    elif event_type.startswith("SFP_"):
        score += 20.0
    elif event_type.startswith("LIQUIDATION_CASCADE_FVG_"):
        score += 25.0
    elif event_type.startswith("CRT_") or event_type in ze.SIDES:
        score += 20.0
    elif event_type.startswith("VOLUME_PROFILE_"):
        score += 20.0
    elif event_type.startswith("HARMONIC_"):
        score += 25.0

    # Squeeze families retain a bonus, but volatility compression and liquidation
    # squeeze are separate event types and can be analysed independently.
    if _is_squeeze_event(event_type):
        score += 25.0

        try:
            comp_ratio = float(fact.get("compression_ratio", 1.0))
        except (TypeError, ValueError):
            comp_ratio = 1.0

        if comp_ratio < 0.65:
            score += 15.0

        try:
            duration = int(fact.get("squeeze_duration_bars", 0))
        except (TypeError, ValueError):
            duration = 0

        if duration >= 5:
            score += 10.0

    if coinalyze_row is not None:
        try:
            oi_chg24 = getattr(coinalyze_row, "oi_chg24_pct", None)
            if oi_chg24 is not None:
                oi_chg24 = float(oi_chg24)
                if oi_chg24 >= MAX_HOT_OI_CHG24_PCT:
                    score -= HOT_OI_SCORE_PENALTY
        except (TypeError, ValueError):
            pass
        try:
            fr = getattr(coinalyze_row, "fr_oiw", None)
            if fr is not None:
                fr = float(fr)
                if direction == "LONG" and fr < 0:
                    score += 15.0
                elif direction == "SHORT" and fr > 0.02:
                    score += 15.0
                elif direction == "LONG" and fr > 0.05:
                    score -= 15.0
                elif direction == "SHORT" and fr < -0.05:
                    score -= 15.0
        except (TypeError, ValueError):
            pass

    try:
        if isinstance(trigger_diagnostic, dict) and trigger_diagnostic.get("volume_ratio") is not None:
            vol_ratio = float(trigger_diagnostic["volume_ratio"])
            if vol_ratio >= 1.5:
                score += 10.0
            elif vol_ratio >= 1.2:
                score += 5.0
        elif "volume" in df_15m.columns and len(df_15m) >= 20:
            # Backward-compatible fallback for direct unit/test callers.
            recent_avg = df_15m["volume"].iloc[-21:-1].mean()
            if pd.notna(recent_avg) and recent_avg > 0:
                vol_ratio = float(df_15m["volume"].iloc[-1]) / float(recent_avg)
                if vol_ratio >= 1.5:
                    score += 10.0
                elif vol_ratio >= 1.2:
                    score += 5.0
    except (TypeError, ValueError):
        pass

    return max(0.0, min(100.0, score))


def build_event_setup(ev: dict, df_1h: pd.DataFrame, entry_price: float) -> dict:
    direction = str(ev.get("direction", "LONG")).upper()
    if direction not in {"LONG", "SHORT"}:
        raise ValueError(f"Invalid direction={direction}")

    entry_price = float(entry_price)
    if not math.isfinite(entry_price) or entry_price <= 0:
        raise ValueError(f"Invalid entry_price={entry_price}")

    df = df_1h.copy()
    if len(df) < 20:
        raise ValueError("insufficient 1H bars for setup")

    for col in ("high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if (not all(math.isfinite(x) and x > 0 for col in ("high", "low", "close") for x in df[col])
            or (df["low"] > df["close"]).any() or (df["high"] < df["close"]).any()):
        raise ValueError("invalid OHLC data")

    # Stop-loss is intentionally fixed for all new entries. ATR is retained only
    # as diagnostic telemetry when available; it no longer determines or vetoes
    # the entry risk. This makes the requested 7% stop deterministic across engines.
    atr = canonical_atr(df, 14).iloc[-1]
    risk_pct_raw = None
    if pd.notna(atr) and float(atr) > 0:
        atr = float(atr)
        raw = (atr * 1.5) / entry_price * 100.0
        if float("-inf") < raw < float("inf"):
            risk_pct_raw = raw

    risk_pct = float(FIXED_STOP_LOSS_PCT)

    ev_type = str(ev.get("event_type", "")).upper()
    is_squeeze = _is_squeeze_event(ev_type)
    target_rr = SQUEEZE_TP_RR[-1] if is_squeeze else NORMAL_TP_RR[-1]
    planned_weighted_rr = SQUEEZE_PLANNED_WEIGHTED_RR if is_squeeze else NORMAL_PLANNED_WEIGHTED_RR

    # The final TP2 is placed at target_rr.
    if direction == "LONG":
        invalidation = entry_price * (1.0 - risk_pct / 100.0)
        target = entry_price * (1.0 + target_rr * risk_pct / 100.0)
    else:
        invalidation = entry_price * (1.0 + risk_pct / 100.0)
        target = entry_price * (1.0 - target_rr * risk_pct / 100.0)

    return {
        "entry_reference": entry_price,
        "invalidation_price": invalidation,
        "target_price": target,
        "risk_pct": risk_pct,
        "risk_pct_raw": risk_pct_raw,
        "risk_was_clipped": False,
        "stop_loss_policy": "fixed",
        "target_rr": target_rr,
        "planned_weighted_rr": planned_weighted_rr,
        "realized_rr": None,
        "trigger_ok": True,
    }


def build_tp_levels(setup: dict, direction: str, event_type: str = "") -> Tuple[float, List[dict]]:
    direction = str(direction).upper()
    entry = float(setup["entry_reference"])
    sl_price = float(setup["invalidation_price"])

    if not math.isfinite(entry) or entry <= 0 or not math.isfinite(sl_price) or sl_price <= 0:
        raise ValueError("entry_reference and invalidation_price must be finite and positive")

    if direction == "LONG":
        sl_pct = (entry - sl_price) / entry * 100.0
    elif direction == "SHORT":
        sl_pct = (sl_price - entry) / entry * 100.0
    else:
        raise ValueError(f"Invalid direction={direction}")

    if not math.isfinite(sl_pct) or sl_pct <= 0:
        raise ValueError("Invalid SL percentage")

    ev_type = str(event_type or setup.get("event_type", "")).upper()
    is_squeeze = _is_squeeze_event(ev_type)

    if is_squeeze:
        # Squeeze entries use the same 3.5% / 6% execution ladder.
        tp_levels = [
            {"leg": f"tp{i}", "pnl_pct": round(sl_pct * rr, 6), "close_fraction": fraction}
            for i, (rr, fraction) in enumerate(zip(SQUEEZE_TP_RR, SQUEEZE_TP_FRACTIONS), start=1)
        ]
        planned_weighted_rr = SQUEEZE_PLANNED_WEIGHTED_RR
        target_rr = SQUEEZE_TP_RR[-1]
    else:
        # Normal: TP1 at 3.5%, final TP2 at 6%.
        tp_levels = [
            {"leg": f"tp{i}", "pnl_pct": round(sl_pct * rr, 6), "close_fraction": fraction}
            for i, (rr, fraction) in enumerate(zip(NORMAL_TP_RR, NORMAL_TP_FRACTIONS), start=1)
        ]
        planned_weighted_rr = NORMAL_PLANNED_WEIGHTED_RR
        target_rr = NORMAL_TP_RR[-1]

    p1, p2 = (level["pnl_pct"] for level in tp_levels)
    if not (0 < p1 < p2 and math.isfinite(p2)) or (direction == "SHORT" and p2 >= 100):
        raise ValueError("Invalid TP percentages")
    setup["risk_pct"] = sl_pct
    setup["target_rr"] = target_rr
    setup["planned_weighted_rr"] = planned_weighted_rr
    setup["realized_rr"] = None
    setup["tp_levels"] = tp_levels

    return sl_pct, tp_levels


def install_protection(
    symbol: str,
    direction: str,
    position: dict,
    setup: dict,
    sl_pct: float,
    tp_levels: list,
    trade_id: str,
    *,
    require_two_tp: bool = False,
) -> dict:
    try:
        avg_price = float(position.get("avgPrice", 0) or position.get("entryPrice", 0) or 0)
        qty = abs(float(position.get("positionAmt", 0) or 0))
    except (TypeError, ValueError):
        return {"status": "PROTECTION_INVALID_POSITION", "error": "invalid position values"}

    if not math.isfinite(avg_price) or not math.isfinite(qty) or avg_price <= 0 or qty <= 0:
        return {"status": "PROTECTION_INVALID_POSITION", "error": f"invalid avgPrice={avg_price} or qty={qty}"}

    try:
        return ensure_directional_protection(
            symbol=symbol,
            direction=direction,
            avg_price=avg_price,
            qty=qty,
            stop_loss_pct=sl_pct,
            tp_levels=tp_levels,
            trade_id=trade_id,
            require_two_tp=require_two_tp,
        )
    except Exception as exc:
        return {"status": "PROTECTION_EXCEPTION", "error": str(exc)}


def _tp_orders_to_tracker(
    tp_orders: list[dict],
    *,
    direction: str | None = None,
    avg_price: float | None = None,
    effective_levels: list[dict] | None = None,
) -> list[dict]:
    """Convert live TP orders into tracker records without relying on clientOrderId.

    BingX conditional TP orders do not support clientOrderId. For current orders,
    the trigger price is therefore the authoritative leg identity when the original
    TP profile is known. For an orphan position with no stored profile, retain the
    live protection rather than forcing a repair loop; deterministic ordering gives
    stable fallback labels for tracker state.
    """
    out: list[dict] = []
    pending: list[tuple[dict, float]] = []
    expected = [x for x in (effective_levels or []) if isinstance(x, dict)]

    for order in tp_orders:
        cid = str(order.get("clientOrderId", "")).upper()
        leg = next((x for x in ("tp1", "tp2", "tp3") if x.upper() in cid), None)
        try:
            price = float(order.get("stopPrice", 0) or order.get("price", 0) or 0)
            qty = float(order.get("origQty", 0) or order.get("quantity", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(price) or not math.isfinite(qty) or price <= 0 or qty <= 0:
            continue

        if not leg and avg_price and avg_price > 0 and direction in {"LONG", "SHORT"} and expected:
            best = None
            used_expected_legs = {str(x.get("leg", "")).lower() for x in out if x.get("leg")}
            for level in expected:
                candidate_leg = str(level.get("leg", "")).lower()
                try:
                    pnl_pct = float(level.get("pnl_pct", 0))
                except (TypeError, ValueError):
                    continue
                if candidate_leg not in {"tp1", "tp2", "tp3"} or candidate_leg in used_expected_legs or pnl_pct <= 0:
                    continue
                expected_price = avg_price * (1.0 + pnl_pct / 100.0) if direction == "LONG" else avg_price * (1.0 - pnl_pct / 100.0)
                rel = abs(price - expected_price) / max(abs(expected_price), 1e-12)
                if best is None or rel < best[0]:
                    best = (rel, candidate_leg)
            if best is not None and best[0] <= 0.0025:
                leg = best[1]

        row = {
            "leg": leg,
            "status": "already_exists",
            "order_id": str(order.get("orderId", "")),
            "price": price,
            "qty": qty,
        }
        if leg:
            out.append(row)
        else:
            pending.append((row, price))

    if pending:
        # No stored profile exists. Preserve the live orders and assign labels from
        # their favorable distance. A single current TP is treated as terminal TP2
        # for the new two-TP profile; legacy TP3 client IDs are still recognized above.
        if avg_price and avg_price > 0:
            pending.sort(key=lambda item: abs(item[1] - avg_price))
        else:
            pending.sort(key=lambda item: item[1])
        used_legs = {str(row.get("leg", "")).lower() for row in out if row.get("leg")}
        available_legs = [leg for leg in ("tp1", "tp2", "tp3") if leg not in used_legs]
        # Preserve the historic single orphan-TP convention only when no other
        # leg is already identified. Otherwise use an unused leg to avoid a
        # duplicate tp2 key in the tracker fill ledger.
        if len(pending) == 1 and not used_legs:
            fallback_legs = ["tp2"]
        else:
            fallback_legs = available_legs
        for index, (row, _) in enumerate(pending):
            if index < len(fallback_legs):
                leg = fallback_legs[index]
            else:
                # Legacy/foreign profiles can have more than three live TPs. Do not
                # silently drop any exchange order; extra identities remain unique
                # and trackable without pretending they are configured tp1/tp2/tp3.
                order_id = str(row.get("order_id") or "")
                leg = f"tp_extra_{order_id}" if order_id else f"tp_extra_{index + 1}"
                suffix = 2
                base_leg = leg
                while leg in used_legs:
                    leg = f"{base_leg}_{suffix}"
                    suffix += 1
            row["leg"] = leg
            used_legs.add(leg)
            out.append(row)

    return out


def _sl_order_to_tracker(sl_orders: list[dict]) -> dict:
    if not sl_orders:
        return {}
    sl = sl_orders[0]
    stop_price = _safe_float(sl.get("stopPrice", 0) or sl.get("price", 0), 0.0)
    qty = _safe_float(sl.get("origQty", 0) or sl.get("quantity", 0), 0.0)
    if stop_price <= 0 or qty <= 0:
        return {}
    return {
        "status": "already_exists",
        "order_id": str(sl.get("orderId", "")),
        "stop_price": stop_price,
        "qty": qty,
    }


def _find_active_trade_for_position(bx_symbol: str, direction: str, active_trades: dict) -> dict | None:
    want_dir = str(direction).upper()
    for trade in active_trades.values():
        if (
            trade.get("closed", False)
            or trade.get("entry_order_resolution_pending")
            or trade.get("protection_cleanup_only")
            or trade.get("close_cleanup_pending")
            or trade.get("close_notification_pending")
            or trade.get("close_journal_pending")
        ):
            continue
        gone_confirmation = trade.get("position_gone_confirmation")
        if isinstance(gone_confirmation, dict) and str(gone_confirmation.get("status", "")).upper() == "CONFIRMED":
            continue
        t_bx = to_bx_symbol(trade.get("symbol", ""))
        t_dir = str(trade.get("direction", "")).upper()
        if t_bx == bx_symbol and t_dir == want_dir:
            return trade
    return None


def _reconciliation_event_id(
    bx_symbol: str,
    direction: str,
    avg_price: float,
    qty: float,
    position: dict[str, Any],
    active_trades: dict[str, dict],
) -> str:
    """Return a stable id for one reconciled orphan position.

    Identity uses exchange position fields when available. A collision with a
    previously closed record gets a one-time suffix so reopening the same
    symbol/direction cannot overwrite the historical trade.
    """
    direction = str(direction).upper()
    symbol = str(bx_symbol).upper()
    position_ts = 0
    # Only use stable/opening timestamps for reconciliation identity. An
    # exchange updateTime can change every cycle and would otherwise create a
    # fresh event_id for the same still-open orphan position.
    for key in ("entryTime", "openTime", "positionTime", "time", "timestamp"):
        raw = position.get(key)
        try:
            value = int(float(raw))
        except (TypeError, ValueError):
            continue
        if value > 0:
            position_ts = value
            break

    identity = f"{symbol}|{direction}|{avg_price:.12g}|{position_ts}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12].upper()
    base = f"RECON_{symbol}_{direction}_{digest}"

    if not isinstance(active_trades, dict):
        return base

    existing = active_trades.get(base)
    if existing is None:
        return base
    if not bool(existing.get("closed", False)):
        return base

    # A prior reconciliation of this exact position may already have created a
    # suffixed ID after the base record was closed. Reuse that live ID instead
    # of minting another ID on every reconciliation cycle.
    active_suffixes = sorted(
        str(event_id)
        for event_id, trade in active_trades.items()
        if str(event_id).startswith(base + "_")
        and isinstance(trade, dict)
        and not bool(trade.get("closed", False))
    )
    if active_suffixes:
        return active_suffixes[-1]

    candidate = f"{base}_{int(time.time() * 1000)}"
    if candidate in active_trades:
        candidate = f"{base}_{hashlib.sha256(candidate.encode('utf-8')).hexdigest()[:8].upper()}"
    return candidate


def _is_be_or_profit_side_stop(direction: str, avg_price: float, stop_price: float, tolerance: float = 0.003) -> bool:
    """Recognize an exact BE or modest profit-lock stop around entry."""
    try:
        avg = float(avg_price)
        stop = float(stop_price)
        tol = max(0.0, float(tolerance))
    except (TypeError, ValueError, OverflowError):
        return False
    if not all(math.isfinite(value) for value in (avg, stop, tol)) or avg <= 0 or stop <= 0:
        return False
    side = str(direction or "").upper()
    if side == "LONG":
        return avg <= stop <= avg * (1.0 + tol)
    if side == "SHORT":
        return avg * (1.0 - tol) <= stop <= avg
    return False


def _single_directional_sl_price(orders: Any, direction: str) -> float | None:
    """Observed genuine directional SL trigger; quantity is repaired separately."""
    if not isinstance(orders, list) or len(orders) != 1 or not isinstance(orders[0], dict):
        return None
    order = orders[0]
    expected_side = "SELL" if direction == "LONG" else "BUY" if direction == "SHORT" else None
    if (expected_side is None or str(order.get("type") or "").upper() not in {"STOP", "STOP_MARKET"}
            or str(order.get("side") or "").upper() != expected_side
            or str(order.get("positionSide") or "").upper() not in {direction, "BOTH"}):
        return None
    price = _safe_float(order.get("stopPrice") or order.get("price"), 0.0)
    return price if math.isfinite(price) and price > 0 else None


def _sl_price_tighter(direction: str, observed: float, planned: float) -> bool:
    return ((direction == "LONG" and observed > planned) or
            (direction == "SHORT" and observed < planned))


def _protection_from_open_orders_snapshot(snapshot: dict, symbol: str, direction: str) -> dict | None:
    """Use the raw broker protection-evidence contract, never a weaker snapshot filter."""
    if not isinstance(snapshot, dict) or str(snapshot.get("status", "")).lower() != "ok":
        return None
    orders = snapshot.get("orders")
    if not isinstance(orders, list) or not all(isinstance(order, dict) for order in orders):
        return None

    def symbol_key(value: Any) -> str:
        return canonical_contract_symbol(value).replace("/", "").replace("-", "").replace("_", "")

    target_symbol = symbol_key(symbol)
    target_direction = str(direction or "").strip().upper()
    if not target_symbol or target_direction not in {"LONG", "SHORT"}:
        return None
    sl_orders: list[dict] = []
    tp_orders: list[dict] = []
    protective_types = {"TAKE_PROFIT", "TAKE_PROFIT_MARKET", "STOP", "STOP_MARKET"}
    for order in orders:
        if not str(order.get("symbol") or "").strip() or not str(order.get("type") or "").strip():
            return None
        order_type = str(order.get("type", "")).strip().upper()
        if order_type not in protective_types:
            continue
        # Account-wide reader would refuse a malformed protective raw row. Do
        # not let a cached/mocked snapshot bypass that validation either.
        if protection_order_evidence_error(order):
            return None
        if symbol_key(order.get("symbol")) != target_symbol:
            continue
        if str(order.get("positionSide", "")).strip().upper() != target_direction:
            continue
        if protection_order_evidence_error(order, expected_symbol=symbol, expected_direction=target_direction):
            return None
        if order_type in {"TAKE_PROFIT", "TAKE_PROFIT_MARKET"}:
            tp_orders.append(order)
        else:
            sl_orders.append(order)
    return {
        "status": "ok", "symbol": symbol, "positionSide": target_direction,
        "sl_orders": sl_orders, "tp_orders": tp_orders,
        "source": "account_open_orders_snapshot",
    }


def _missing_tp_order_state(
    symbol: str,
    matched_trade: dict | None,
    missing_legs: set[str],
) -> dict[str, Any]:
    """Check whether a locally missing TP leg has actually filled on BingX.

    Reconciliation runs after the tracker pass, so a TP can fill in the small
    interval between those two steps. Re-creating an order whose original order
    has already filled can over-close a position. Unknown order state therefore
    defers repair; only an explicitly canceled/expired/rejected order with zero
    execution is considered safe to replace.
    """
    if not missing_legs:
        return {"status": "not_needed", "orders": []}
    if not isinstance(matched_trade, dict):
        # An orphan position has no historical local TP order IDs to query.
        # Its already-open protection was inspected separately; there is no
        # prior local TP order that this helper could accidentally duplicate.
        return {"status": "safe_to_replace", "reason": "orphan_without_local_tp_ids", "orders": []}

    tracked = matched_trade.get("tp_orders")
    tracked = tracked if isinstance(tracked, list) else []
    recorded_by_leg = matched_trade.get("tp_filled_qty")
    recorded_by_leg = recorded_by_leg if isinstance(recorded_by_leg, dict) else {}
    raw_recorded_by_order = matched_trade.get("tp_filled_qty_by_order")
    recorded_by_order = raw_recorded_by_order if isinstance(raw_recorded_by_order, dict) else {}
    legacy_order_ledger = not isinstance(raw_recorded_by_order, dict) or not raw_recorded_by_order
    results: list[dict[str, Any]] = []

    for leg in sorted(missing_legs):
        leg_rows = [
            item for item in tracked
            if isinstance(item, dict)
            and str(item.get("leg") or "").strip().lower() == leg
        ]
        # A transport/post-ACK ambiguity means an order may exist at the
        # exchange even when no order ID was persisted. Do not select an older
        # canceled ID and declare the leg replaceable while that ambiguity
        # remains in its tracking history. This deliberately fails closed.
        if any(bool(item.get("protection_state_unknown")) for item in leg_rows):
            return {
                "status": "unknown",
                "reason": f"protection_submission_state_unknown:{leg}",
                "orders": results,
            }
        tracked_order_rows = [
            item for item in leg_rows
            if str(item.get("order_id") or item.get("orderId") or "").strip()
        ]
        # A leg can have multiple historical exchange orders after replacement.
        # Until every historical ID is resolved, do not let an older canceled
        # order hide a newer active/filled order and authorize a duplicate TP.
        if len(tracked_order_rows) > 1:
            return {
                "status": "unknown",
                "reason": f"multiple_tracked_orders_require_resolution:{leg}",
                "orders": [
                    {"leg": leg, "order_id": str(item.get("order_id") or item.get("orderId") or "")}
                    for item in tracked_order_rows
                ],
            }
        tp = tracked_order_rows[0] if tracked_order_rows else None
        if tp is None:
            # A row recorded as deferred proves no conditional order was sent.
            # A definitive API rejection is also replaceable; a transport or
            # post-ACK ambiguity must remain quarantined because the exchange
            # may have accepted the original order.
            no_id_row = leg_rows[-1] if leg_rows else None
            if isinstance(no_id_row, dict) and str(no_id_row.get("status") or "").lower() == "deferred":
                results.append({"leg": leg, "status": "not_submitted", "reason": no_id_row.get("reason")})
                continue
            if (
                isinstance(no_id_row, dict)
                and str(no_id_row.get("status") or "").lower() == "error"
                and not bool(no_id_row.get("protection_state_unknown"))
            ):
                results.append({"leg": leg, "status": "rejected_not_submitted", "error": no_id_row.get("error")})
                continue
            if not leg_rows and str(matched_trade.get("tp_repair_state") or "").lower() == "not_attempted":
                results.append({"leg": leg, "status": "not_attempted"})
                continue
            return {
                "status": "unknown", "reason": f"missing_tracked_order_id:{leg}",
                "orders": results,
            }

        order_id = str(tp["order_id"])
        try:
            order = get_order(symbol, order_id, timeout_sec=5.0)
        except Exception as exc:
            return {
                "status": "unknown", "reason": f"order_query_exception:{leg}:{type(exc).__name__}:{exc}",
                "orders": results,
            }
        if not isinstance(order, dict) or str(order.get("status", "")).lower() != "ok":
            return {
                "status": "unknown", "reason": f"order_state_unavailable:{leg}",
                "orders": results + [{"leg": leg, "order_id": order_id, "response": order}],
            }

        order_status = str(order.get("order_status") or "").upper()
        try:
            executed_qty = float(order.get("executed_qty"))
            if order_id in recorded_by_order:
                recorded_qty = float(recorded_by_order.get(order_id, 0.0) or 0.0)
            elif legacy_order_ledger:
                baseline_info = dict(order)
                if baseline_info.get("orig_qty") in (None, "", 0, 0.0):
                    baseline_info["orig_qty"] = tp.get("qty")
                migrated_baseline, migration_reason = _legacy_tp_order_fill_baseline(
                    matched_trade, leg, baseline_info,
                )
                if migrated_baseline is None:
                    return {
                        "status": "unknown", "reason": f"legacy_tp_fill_ledger_ambiguous:{leg}:{migration_reason}",
                        "orders": results + [{"leg": leg, "order_id": order_id, "order_status": order_status}],
                    }
                recorded_qty = float(migrated_baseline)
            else:
                recorded_qty = 0.0
        except (TypeError, ValueError, OverflowError):
            executed_qty = float("nan")
            recorded_qty = 0.0
        if not math.isfinite(executed_qty) or executed_qty < 0 or not math.isfinite(recorded_qty) or recorded_qty < 0:
            return {
                "status": "unknown", "reason": f"invalid_execution_quantity:{leg}",
                "orders": results + [{"leg": leg, "order_id": order_id, "order_status": order_status}],
            }

        item = {
            "leg": leg, "order_id": order_id, "order_status": order_status,
            "executed_qty": executed_qty, "recorded_filled_qty": recorded_qty,
        }
        results.append(item)

        terminal_status = order_status in {"CANCELED", "CANCELLED", "EXPIRED", "REJECTED"}
        if executed_qty > recorded_qty + 1e-12:
            return {
                "status": "fill_pending_tracker", "reason": f"confirmed_or_possible_tp_fill:{leg}",
                "orders": results,
            }
        if order_status in {"FILLED", "PARTIALLY_FILLED"}:
            # FILLED and still-active PARTIALLY_FILLED orders are not replaceable.
            # The tracker must first book their cumulative execution or the
            # exchange must confirm a terminal state.
            return {
                "status": "fill_pending_tracker" if order_status == "FILLED" else "unknown",
                "reason": f"tp_order_not_terminal:{leg}:{order_status}",
                "orders": results,
            }
        if not terminal_status:
            return {
                "status": "unknown", "reason": f"non_replaceable_tp_state:{leg}:{order_status or 'MISSING'}",
                "orders": results,
            }

        if executed_qty <= 1e-12:
            # Confirmed terminal zero-fill: the full target can be recreated.
            continue

        # A terminal TP can still contain a partial fill. Once the tracker has
        # applied the cumulative fill, only the exact unfilled original quantity
        # may be recreated. Never redistribute the full position across targets.
        raw_original_qty = order.get("orig_qty")
        if raw_original_qty in (None, "", 0, 0.0):
            raw_original_qty = tp.get("qty")
        try:
            original_qty = float(raw_original_qty)
        except (TypeError, ValueError, OverflowError):
            original_qty = float("nan")
        if not math.isfinite(original_qty) or original_qty <= 0 or executed_qty > original_qty + max(1e-10, original_qty * 1e-8):
            return {
                "status": "unknown", "reason": f"terminal_tp_original_quantity_unavailable_or_invalid:{leg}",
                "orders": results,
            }
        try:
            original_qty_decimal = (
                _order_decimal_quantity(order, "orig_qty", "origQty")
                if order.get("orig_qty") not in (None, "", 0, 0.0)
                else _decimal_quantity(raw_original_qty)
            )
            executed_qty_decimal = _order_decimal_quantity(order, "executed_qty", "executedQty")
            replacement_qty_decimal = max(Decimal("0"), original_qty_decimal - executed_qty_decimal)
            replacement_qty = float(replacement_qty_decimal)
        except ValueError:
            return {
                "status": "unknown", "reason": f"terminal_tp_quantity_decimal_invalid:{leg}",
                "orders": results,
            }
        if replacement_qty <= max(1e-10, original_qty * 1e-8):
            # The leg is fully executed even if the exchange's terminal status
            # was not FILLED. Let the tracker mark the milestone; do not recreate.
            return {
                "status": "fill_pending_tracker", "reason": f"terminal_tp_fully_executed:{leg}",
                "orders": results,
            }
        item["replacement_qty"] = replacement_qty
        item["original_qty"] = original_qty
        item["remaining_execution_qty"] = replacement_qty
        results[-1] = item

    return {"status": "safe_to_replace", "orders": results}


def _stable_live_protection_audit(
    symbol: str,
    direction: str,
    *,
    stop_loss_pct: float,
    expected_sl_price: float | None = None,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Re-read position around a fresh open-orders snapshot before repair/close.

    A confirmed missing SL is actionable only when the position quantity stayed
    stable across the protection read. API errors or a changing position state
    are UNKNOWN, never evidence that protection is absent.
    """
    for attempt in range(2):
        try:
            before = get_position_directional(symbol, direction)
        except Exception as exc:
            return {"status": "unknown", "reason": f"position_query_exception:{type(exc).__name__}:{exc}"}

        before_status = str(before.get("status") or "").lower() if isinstance(before, dict) else "unknown"
        if before_status == "not_found":
            return {"status": "not_found", "reason": "position_not_found_before_protection_read"}
        if before_status != "found":
            return {"status": "unknown", "reason": f"position_state_{before_status or 'unknown'}"}

        qty_before = abs(_safe_float(before.get("positionAmt"), 0.0))
        avg_before = _safe_float(before.get("avgPrice") or before.get("entryPrice"), 0.0)
        if not math.isfinite(qty_before) or qty_before <= 0 or not math.isfinite(avg_before) or avg_before <= 0:
            return {"status": "unknown", "reason": "invalid_live_position_quantity_or_entry_price"}

        try:
            protection = get_open_protection_directional(
                symbol, direction, timeout_sec=timeout_sec, retryable=False,
            )
        except Exception as exc:
            return {"status": "unknown", "reason": f"open_orders_query_exception:{type(exc).__name__}:{exc}"}
        if not isinstance(protection, dict) or str(protection.get("status", "")).lower() != "ok":
            return {
                "status": "unknown", "reason": "open_orders_state_unavailable",
                "protection_error": protection.get("error") if isinstance(protection, dict) else "invalid_response",
            }

        try:
            after = get_position_directional(symbol, direction)
        except Exception as exc:
            return {"status": "unknown", "reason": f"position_confirm_query_exception:{type(exc).__name__}:{exc}"}
        after_status = str(after.get("status") or "").lower() if isinstance(after, dict) else "unknown"
        if after_status == "not_found":
            return {"status": "not_found", "reason": "position_not_found_after_protection_read"}
        if after_status != "found":
            return {"status": "unknown", "reason": f"position_confirm_state_{after_status or 'unknown'}"}

        qty_after = abs(_safe_float(after.get("positionAmt"), 0.0))
        avg_after = _safe_float(after.get("avgPrice") or after.get("entryPrice"), 0.0)
        tolerance = max(1e-8, max(qty_before, qty_after) * 1e-6)
        avg_tolerance = max(1e-12, max(avg_before, avg_after) * 1e-6)
        if (
            qty_after <= 0 or not math.isfinite(qty_after)
            or avg_after <= 0 or not math.isfinite(avg_after)
            or abs(qty_after - qty_before) > tolerance
            or abs(avg_after - avg_before) > avg_tolerance
        ):
            if attempt == 0:
                continue
            return {"status": "unknown", "reason": "position_changed_during_protection_audit"}

        target_sl_price = expected_sl_price
        if target_sl_price is None:
            target_sl_price = (
                avg_after * (1.0 - stop_loss_pct / 100.0)
                if direction == "LONG"
                else avg_after * (1.0 + stop_loss_pct / 100.0)
            )
        sl_valid, audit = _audit_exact_single_sl(
            protection, direction=direction, avg_price=avg_after,
            expected_price=target_sl_price, expected_qty=qty_after,
        )
        return {
            "status": "ok", "live_qty": qty_after, "avg_price": avg_after,
            "protection": protection, "sl_valid": bool(sl_valid), "sl_audit": audit,
        }

    return {"status": "unknown", "reason": "protection_audit_not_stable"}


def _merge_tp_tracking_orders(existing_orders: Any, returned_orders: Any) -> list[dict]:
    """Retain old and newly returned TP IDs until each exchange order is resolved."""
    prior = existing_orders if isinstance(existing_orders, list) else []
    returned = returned_orders if isinstance(returned_orders, list) else []
    merged: list[dict] = []
    positions: dict[str, int] = {}
    for row in [*prior, *returned]:
        if not isinstance(row, dict):
            continue
        order_id = str(row.get("order_id") or row.get("orderId") or "").strip()
        client_id = str(row.get("client_order_id") or row.get("clientOrderId") or "").strip()
        key = f"order:{order_id}" if order_id else (f"client:{client_id}" if client_id else f"row:{len(merged)}")
        if key in positions:
            merged[positions[key]] = dict(row)
        else:
            positions[key] = len(merged)
            merged.append(dict(row))
    return merged


def _returned_success_tp_ids(tp_orders: Any) -> set[str]:
    """Return only successful conditional TP IDs expected to remain in openOrders."""
    if not isinstance(tp_orders, list):
        return set()
    return {
        str(order.get("order_id") or order.get("orderId") or "")
        for order in tp_orders
        if isinstance(order, dict)
        and str(order.get("status", "")).lower() in {"created", "already_exists", "new", "ok"}
        and str(order.get("order_type") or "").upper() != "MARKET"
        and not bool(order.get("immediate_market"))
        and str(order.get("order_id") or order.get("orderId") or "")
    }


def _stored_tp_profile(trade: dict | None) -> list:
    """Prefer exchange quantities, then the original planned levels for older records."""
    for field in ("effective_tp_levels", "tp_levels"):
        levels = (trade or {}).get(field)
        if isinstance(levels, list) and levels:
            return levels
    return []


def _local_trade_conflicts_with_empty_position_snapshot(trade):
    """Distinguish accounted TP quantity from last observed exchange exposure."""
    if not isinstance(trade, dict) or trade.get("closed"):
        return False
    if any(trade.get(flag) for flag in (
        "entry_order_resolution_pending", "protection_cleanup_only",
        "close_cleanup_pending", "close_notification_pending", "close_journal_pending",
    )):
        return False
    if (_safe_float(trade.get("current_position_qty"), 0.0) > 1e-12
            or trade.get("position_state_last_error") in {
                "tp_quantity_or_position_evidence_conflict",
                "tp_full_conflicts_with_other_exit_execution",
            }):
        return True
    gone = trade.get("position_gone_confirmation")
    if isinstance(gone, dict) and str(gone.get("status", "")).upper() == "CONFIRMED":
        return False
    return _safe_float(trade.get("remaining_qty"), 0.0) > 1e-12


def reconcile_all_open_positions(positions_snapshot: list[dict] | None = None) -> dict[str, Any]:
    """Reconcile every exchange position and report whether entry is safe.

    A successful position snapshot alone is not enough: every live position's
    protection must also have a known, stable state.  The caller uses this
    summary as a cycle-wide entry gate while continuing to service existing
    positions on later cycles.
    """
    reconciliation_issues: list[dict[str, Any]] = []
    positions_received = 0
    positions_checked = 0
    positions: list[dict] = []

    def mark_issue(kind: str, reason: str, *, symbol: str = "", direction: str = "") -> None:
        reconciliation_issues.append({
            "kind": str(kind),
            "reason": str(reason),
            "symbol": str(symbol or ""),
            "direction": str(direction or ""),
        })

    def result() -> dict[str, Any]:
        kinds = {item["kind"] for item in reconciliation_issues}
        if not kinds:
            status = "complete"
        elif "unknown" in kinds:
            status = "unknown"
        elif "deferred" in kinds:
            status = "deferred"
        else:
            status = "incomplete"
        return {
            "status": status,
            "complete": status == "complete",
            "positions_received": positions_received,
            "positions_checked": positions_checked,
            "positions_snapshot": list(positions) if isinstance(positions, list) else None,
            "issues": list(reconciliation_issues),
        }

    # Reconciliation must never monopolize the 5-minute event loop. The normal
    # BingX session intentionally retries GETs, but that can turn one network
    # problem into a long sequence of waits. Reconciliation uses fail-fast GETs
    # and a cycle budget; anything deferred is retried on the next workflow run.
    try:
        recon_timeout = float(os.environ.get("RECONCILIATION_HTTP_TIMEOUT_SEC", "5"))
    except (TypeError, ValueError):
        recon_timeout = 5.0
    recon_timeout = max(2.0, min(recon_timeout, 15.0))
    try:
        recon_budget = float(os.environ.get("RECONCILIATION_MAX_SECONDS", "45"))
    except (TypeError, ValueError):
        recon_budget = 45.0
    recon_budget = max(10.0, min(recon_budget, 180.0))

    started = time.monotonic()
    log.info(
        "[RECONCILIATION] Fetching open positions (timeout=%.1fs, retryable=false, budget=%.1fs)...",
        recon_timeout,
        recon_budget,
    )
    try:
        if isinstance(positions_snapshot, list):
            positions = list(positions_snapshot)
        else:
            positions = get_positions(timeout_sec=recon_timeout, retryable=False)
    except Exception as exc:
        mark_issue("unknown", f"positions_snapshot_failed:{type(exc).__name__}:{exc}")
        log.error("[RECONCILIATION] Failed to fetch positions: %s", exc)
        return result()

    positions_received = len(positions)
    log.info("[RECONCILIATION] Open-position response received: %d records.", len(positions))
    active_trades = _load_active_trades()
    log.info("[RECONCILIATION] Active trade state loaded: %d records.", len(active_trades))

    local_live_trades = [str(event_id) for event_id, trade in active_trades.items()
                         if _local_trade_conflicts_with_empty_position_snapshot(trade)]
    if not positions and local_live_trades:
        for retry_index, delay in enumerate((0.5, 1.5), start=1):
            time.sleep(delay)
            try:
                retry_positions = get_positions(
                    timeout_sec=recon_timeout, retryable=False, close_connection=True,
                )
            except Exception as exc:
                log.error(
                    "[RECONCILIATION] Empty position snapshot remains UNKNOWN after fresh-connection retry %d: %s",
                    retry_index, type(exc).__name__,
                )
                retry_positions = None
                break
            if retry_positions:
                positions = retry_positions
                log.warning(
                    "[RECONCILIATION] Empty position snapshot recovered on fresh-connection retry %d.",
                    retry_index,
                )
                break
        if not positions:
            mark_issue(
                "unknown",
                f"empty_exchange_snapshot_conflicts_with_{len(local_live_trades)}_local_live_trade(s)",
            )
            log.critical(
                "[RECONCILIATION] Exchange returned empty positions despite %d local live trade(s); skipping protection repair until state is known.",
                len(local_live_trades),
            )
            return result()

    # Do not make an orders request when every exchange position record is invalid.
    has_valid_position = False
    for candidate in positions:
        if not str(candidate.get("symbol", "")).strip():
            continue
        try:
            candidate_amt = float(candidate.get("positionAmt", 0) or 0)
            candidate_price = float(candidate.get("avgPrice", 0) or candidate.get("entryPrice", 0) or 0)
        except (TypeError, ValueError):
            continue
        if math.isfinite(candidate_amt) and math.isfinite(candidate_price) and candidate_amt != 0 and candidate_price > 0:
            has_valid_position = True
            break

    protection_snapshot = None
    snapshot_rate_limited = False
    snapshot_started = time.monotonic()
    if has_valid_position:
        try:
            snapshot_result = get_open_orders_snapshot(timeout_sec=recon_timeout, retryable=False)
            if isinstance(snapshot_result, dict) and str(snapshot_result.get("status", "")).lower() == "ok" and isinstance(snapshot_result.get("orders"), list):
                protection_snapshot = snapshot_result
                log.info(
                    "[RECONCILIATION] Account-wide open-orders snapshot received: %d orders in %.2fs.",
                    len(snapshot_result["orders"]), time.monotonic() - snapshot_started,
                )
            else:
                snapshot_error = snapshot_result.get("error", "invalid snapshot response") if isinstance(snapshot_result, dict) else "invalid snapshot response"
                snapshot_code = snapshot_result.get("code") if isinstance(snapshot_result, dict) else None
                try:
                    snapshot_code = int(snapshot_code)
                except (TypeError, ValueError, OverflowError):
                    snapshot_code = None
                snapshot_rate_limited = bool(
                    isinstance(snapshot_result, dict)
                    and (snapshot_result.get("rate_limited") or snapshot_result.get("local_cooldown"))
                ) or snapshot_code == 100410
                if snapshot_rate_limited:
                    log.error("[RECONCILIATION] BingX openOrders rate-limited; per-symbol fallback is disabled to avoid repeating the blocked endpoint: %s", snapshot_error)
                else:
                    log.warning("[RECONCILIATION] Account-wide order snapshot unavailable; falling back to symbol queries: %s", snapshot_error)
        except Exception as exc:
            log.warning("[RECONCILIATION] Account-wide order snapshot failed; falling back to symbol queries: %s", exc)

    for position_index, p in enumerate(positions, start=1):
        elapsed = time.monotonic() - started
        if elapsed >= recon_budget:
            deferred_count = max(0, len(positions) - position_index + 1)
            mark_issue("deferred", f"reconciliation_budget_exhausted:{deferred_count}_position_record(s)")
            log.warning(
                "[RECONCILIATION] Time budget reached after %.1fs; deferred %d/%d position records to next cycle.",
                elapsed,
                deferred_count,
                len(positions),
            )
            break

        bx_symbol = str(p.get("symbol", "")).upper()
        if not bx_symbol:
            mark_issue("unknown", "position_record_missing_symbol")
            continue

        position_side = str(p.get("positionSide", "")).upper()
        try:
            amt = float(p.get("positionAmt", 0) or 0)
            avg_price = float(p.get("avgPrice", 0) or p.get("entryPrice", 0) or 0)
        except (ValueError, TypeError):
            mark_issue("unknown", "unparseable_exchange_position_fields", symbol=bx_symbol)
            continue

        if math.isfinite(amt) and amt == 0:
            # Some exchange snapshots include flat rows. They are not active
            # positions and must not poison the cycle-wide reconciliation gate.
            record_action({
                "record_type": "RECONCILIATION_FLAT_POSITION_ROW_SKIPPED",
                "symbol": bx_symbol,
                "position_qty_raw": p.get("positionAmt"),
                "ts": int(time.time() * 1000),
            })
            continue

        if not math.isfinite(amt) or not math.isfinite(avg_price) or avg_price <= 0:
            mark_issue("unknown", "invalid_exchange_position_fields", symbol=bx_symbol)
            # Invalid exchange payloads must not flow into protection repair,
            # active-trade state, or journals as NaN/Infinity quantities/prices.
            record_action({
                "record_type": "RECONCILIATION_POSITION_INVALID",
                "symbol": bx_symbol,
                "position_qty_raw": p.get("positionAmt"),
                "entry_price_raw": p.get("avgPrice") or p.get("entryPrice"),
                "reason": "NON_FINITE_OR_NON_POSITIVE_POSITION_FIELDS",
                "ts": int(time.time() * 1000),
            })
            continue

        direction = position_side if position_side in {"LONG", "SHORT"} else ("LONG" if amt > 0 else "SHORT")
        qty = abs(amt)
        positions_checked += 1

        protection_started = time.monotonic()
        if protection_snapshot is not None:
            protection_source = "account_snapshot"
            prot = _protection_from_open_orders_snapshot(protection_snapshot, bx_symbol, direction)
            if prot is None:
                # Unexpected local schema is not evidence of missing protection.
                protection_source = "symbol_fallback_after_snapshot_validation"
                prot = get_open_protection_directional(
                    bx_symbol, direction, timeout_sec=recon_timeout, retryable=False,
                )
        elif snapshot_rate_limited:
            protection_source = "account_snapshot_rate_limited"
            # Do not fan out one failed account-wide 100410 into one blocked
            # per-symbol request for every position. Protection remains unknown;
            # the engine will neither repair nor close on an ambiguous read.
            prot = {
                "status": "error",
                "error": "openOrders rate-limit cooldown active; per-symbol fallback skipped",
                "sl_orders": [], "tp_orders": [],
            }
        else:
            protection_source = "symbol_query_fallback"
            prot = get_open_protection_directional(
                bx_symbol, direction, timeout_sec=recon_timeout, retryable=False,
            )
        if not isinstance(prot, dict):
            prot = {"status": "error", "error": "invalid protection query result", "sl_orders": [], "tp_orders": []}
        log.info(
            "[RECONCILIATION] Position %d/%d: %s %s | protection_source=%s elapsed=%.3fs status=%s SL=%d TP=%d",
            position_index, len(positions), bx_symbol, direction, protection_source,
            time.monotonic() - protection_started, str(prot.get("status", "unknown")),
            len(prot.get("sl_orders", []) or []), len(prot.get("tp_orders", []) or []),
        )
        if prot.get("status") != "ok":
            mark_issue("unknown", f"protection_state_unavailable:{prot.get('error') or prot.get('status')}", symbol=bx_symbol, direction=direction)
            log.warning("[RECONCILIATION] Cannot inspect protection for %s: %s", bx_symbol, prot.get("error"))
            record_action({
                "record_type": "PROTECTION_STATE_UNKNOWN",
                "symbol": bx_symbol, "direction": direction, "position_qty": qty,
                "entry_price": avg_price, "reason": "OPEN_ORDERS_QUERY_FAILED",
                "query_status": prot.get("status"), "error": prot.get("error"),
                "repair_attempted": False, "ts": int(time.time() * 1000),
            })
            # An unknown read is not evidence that orders are absent. Do not
            # create duplicate protection or market-close on this cycle.
            continue

        sl_orders = list(prot.get("sl_orders", []))
        tp_orders = list(prot.get("tp_orders", []))

        matched_trade = _find_active_trade_for_position(bx_symbol, direction, active_trades)
        hit_legs = {str(x).lower() for x in (matched_trade.get("hit_legs", []) if matched_trade else set())}
        be_activated = bool(matched_trade.get("be_activated", False)) if matched_trade else False
        observed_sl_price = 0.0
        if len(sl_orders) == 1:
            observed_sl_price = _safe_float(sl_orders[0].get("stopPrice") or sl_orders[0].get("price"), 0.0)
        live_be_or_profit_stop = _is_be_or_profit_side_stop(direction, avg_price, observed_sl_price)
        if matched_trade and live_be_or_profit_stop and not be_activated:
            # Adopt the exchange-confirmed stop state before computing repairs.
            # Otherwise the next cycle sees a local matched trade with
            # be_activated=False and can widen an existing BE/profit stop.
            try:
                live_sl_tracker = _sl_order_to_tracker(sl_orders)
                update_active_trade_protection(
                    symbol=bx_symbol,
                    direction=direction,
                    tp_orders=matched_trade.get("tp_orders", []) if isinstance(matched_trade.get("tp_orders"), list) else [],
                    sl_result=live_sl_tracker,
                    be_activated=True,
                    be_activation_ts=int(time.time() * 1000),
                )
                matched_trade["be_activated"] = True
                be_activated = True
            except Exception as exc:
                mark_issue("incomplete", f"be_state_persist_failed:{type(exc).__name__}:{exc}", symbol=bx_symbol, direction=direction)
                log.error("[RECONCILIATION] Failed to persist exchange-confirmed BE state for %s %s: %s", bx_symbol, direction, exc)

        effective_levels = _stored_tp_profile(matched_trade) or None
        configured_legs = {str(x.get("leg")).lower() for x in effective_levels if isinstance(x, dict) and x.get("leg")} if isinstance(effective_levels, list) and effective_levels else {"tp1", "tp2"}
        remaining_expected_legs = configured_legs - hit_legs

        tracker_tp_probe = _tp_orders_to_tracker(
            tp_orders,
            direction=direction,
            avg_price=avg_price,
            effective_levels=effective_levels if isinstance(effective_levels, list) else None,
        )
        known_tp_legs = {str(x.get("leg", "")).lower() for x in tracker_tp_probe if x.get("leg")}

        sl_valid = False
        if sl_orders:
            try:
                sl_price = float(sl_orders[0].get("stopPrice", 0) or sl_orders[0].get("price", 0) or 0)
                sl_amt = float(sl_orders[0].get("origQty", 0) or sl_orders[0].get("quantity", 0) or 0)

                if math.isfinite(sl_price) and math.isfinite(sl_amt) and sl_price > 0 and sl_amt > 0:
                    qty_matches = abs(sl_amt - qty) <= max(qty * 1e-6, 1e-12)
                    # An orphan has no reliable local BE flag or original risk
                    # profile. Preserve a correctly sized stop at/near entry (BE)
                    # or on the protective side; never infer that it should be
                    # replaced by the default 7% stop merely because local state is absent.
                    live_be_or_profit_stop = _is_be_or_profit_side_stop(direction, avg_price, sl_price)
                    allow_break_even = be_activated or matched_trade is None or live_be_or_profit_stop
                    if direction == "LONG":
                        price_matches = (sl_price <= avg_price * 1.003) if allow_break_even else (sl_price < avg_price)
                    elif direction == "SHORT":
                        price_matches = (sl_price >= avg_price * 0.997) if allow_break_even else (sl_price > avg_price)
                    else:
                        price_matches = False
                    sl_valid = bool(price_matches and qty_matches and len(sl_orders) == 1)
            except (TypeError, ValueError):
                sl_valid = False

        if not sl_valid:
            sl_qtys = []
            sl_prices = []
            for order in sl_orders:
                sl_qtys.append(_safe_float(order.get("origQty", 0) or order.get("quantity", 0), 0.0))
                sl_prices.append(_safe_float(order.get("stopPrice", 0) or order.get("price", 0), 0.0))
            if not sl_orders:
                mismatch_reason = "SL_MISSING"
            elif len(sl_orders) > 1:
                mismatch_reason = "SL_MULTIPLE_ORDERS"
            else:
                observed_sl_qty = sl_qtys[0] if sl_qtys else 0.0
                observed_sl_price = sl_prices[0] if sl_prices else 0.0
                if abs(observed_sl_qty - qty) > max(qty * 1e-6, 1e-12):
                    mismatch_reason = "SL_QTY_MISMATCH"
                elif direction == "LONG" and not ((observed_sl_price <= avg_price * 1.003) if (be_activated or matched_trade is None or _is_be_or_profit_side_stop(direction, avg_price, observed_sl_price)) else (observed_sl_price < avg_price)):
                    mismatch_reason = "SL_PRICE_NOT_PROTECTIVE"
                elif direction == "SHORT" and not ((observed_sl_price >= avg_price * 0.997) if (be_activated or matched_trade is None or _is_be_or_profit_side_stop(direction, avg_price, observed_sl_price)) else (observed_sl_price > avg_price)):
                    mismatch_reason = "SL_PRICE_NOT_PROTECTIVE"
                else:
                    mismatch_reason = "SL_ORDER_INVALID"
            record_action({
                "record_type": "PROTECTION_RECONCILIATION_MISMATCH",
                "symbol": bx_symbol, "direction": direction, "position_qty": qty,
                "entry_price": avg_price, "reason": mismatch_reason,
                "sl_count": len(sl_orders), "sl_order_ids": [str(x.get("orderId") or x.get("order_id") or "") for x in sl_orders],
                "sl_order_qty": sl_qtys, "sl_order_prices": sl_prices,
                "be_activated": be_activated, "hit_legs": sorted(hit_legs),
                "tp_count": len(tp_orders), "tp_order_ids": [str(x.get("orderId") or x.get("order_id") or "") for x in tp_orders],
                "ts": int(time.time() * 1000),
            })

        # A position without local tracker state is an orphan. There is no safe
        # original TP profile to compare against, so preserve any currently open
        # TP orders together with a valid SL instead of endlessly creating
        # duplicate/rewritten protection on every cycle. Once registered, the
        # inferred live profile becomes authoritative for future reconciliation.
        if matched_trade is None:
            protection_complete = sl_valid and bool(tracker_tp_probe)
        else:
            protection_complete = sl_valid and remaining_expected_legs.issubset(known_tp_legs)

        if not protection_complete and sl_valid:
            record_action({
                "record_type": "PROTECTION_RECONCILIATION_MISMATCH",
                "symbol": bx_symbol, "direction": direction, "position_qty": qty,
                "entry_price": avg_price, "reason": "TP_LEG_MISSING_OR_UNRECOGNIZED",
                "sl_valid": True,
                "sl_order_ids": [str(x.get("orderId") or x.get("order_id") or "") for x in sl_orders],
                "tp_order_ids": [str(x.get("orderId") or x.get("order_id") or "") for x in tp_orders],
                "known_tp_legs": sorted(known_tp_legs),
                "expected_remaining_tp_legs": sorted(remaining_expected_legs),
                "hit_legs": sorted(hit_legs),
                "ts": int(time.time() * 1000),
            })

        if protection_complete:
            tracker_tp = _tp_orders_to_tracker(
                tp_orders,
                direction=direction,
                avg_price=avg_price,
                effective_levels=effective_levels if isinstance(effective_levels, list) else None,
            )
            tracker_sl = _sl_order_to_tracker(sl_orders)
            if tracker_tp and tracker_sl:
                tracked = update_active_trade_protection(
                    symbol=bx_symbol,
                    direction=direction,
                    tp_orders=tracker_tp,
                    sl_result=tracker_sl,
                    effective_tp_levels=_stored_tp_profile(matched_trade) or None,
                    tp_mode=(matched_trade.get("active_tp_mode") or matched_trade.get("tp_mode")) if matched_trade else None,
                    effective_weighted_rr=matched_trade.get("effective_weighted_rr") if matched_trade else None,
                )
                if not tracked and not matched_trade:
                    try:
                        sl_price = _safe_float(sl_orders[0].get("stopPrice") or sl_orders[0].get("price"), 0.0)
                        # At this point the current SL has already passed the
                        # loss-side protection validation, so its distance is a
                        # valid risk basis for this inferred profile.
                        inferred_risk = abs(avg_price - sl_price) / avg_price * 100.0
                        risk_source = "LIVE_STOP_DISTANCE"
                        if not math.isfinite(inferred_risk) or inferred_risk <= 1e-9:
                            # A live BE stop has zero current distance by definition.
                            # Use a labelled fallback for analytical setup metadata only;
                            # the actual exchange SL remains untouched at its observed price.
                            inferred_risk = float(FIXED_STOP_LOSS_PCT)
                            risk_source = "BE_STOP_ANALYTICAL_FALLBACK"
                        inferred_setup = _build_reconciled_setup(
                            avg_price=avg_price,
                            direction=direction,
                            risk_pct=inferred_risk,
                            tp_levels=tracker_tp,
                            risk_pct_source=risk_source,
                            invalidation_price=sl_price,
                        )
                        reconciliation_event_id = _reconciliation_event_id(
                            bx_symbol, direction, avg_price, qty, p, active_trades
                        )
                        register_active_trade(
                            event_id=reconciliation_event_id,
                            symbol=bx_symbol.replace("-USDT", ""),
                            name=bx_symbol.replace("-USDT", ""),
                            direction=direction,
                            entry_price=avg_price,
                            qty=qty,
                            tp_orders=tracker_tp,
                            sl_result=tracker_sl,
                            event_type="RECONCILED_POSITION",
                            timeframe="1h",
                            score=50.0,
                            setup=inferred_setup,
                            requested_entry_price=avg_price,
                            be_activated=_is_be_or_profit_side_stop(direction, avg_price, sl_price),
                            be_activation_ts=int(time.time() * 1000) if _is_be_or_profit_side_stop(direction, avg_price, sl_price) else None,
                            tp_repair_state="attempted",
                        )
                        _record_reconciled_trade_open(
                            bx_symbol.replace("-USDT", ""), direction, avg_price, qty,
                            event_id=reconciliation_event_id,
                            tp_orders=tracker_tp, sl_result=tracker_sl, setup=inferred_setup,
                        )
                        log.warning("[RECONCILIATION] Registered orphan protected position %s (%s) into tracker and journal.", bx_symbol, direction)
                    except Exception as exc:
                        mark_issue("incomplete", f"orphan_tracker_registration_failed:{type(exc).__name__}:{exc}", symbol=bx_symbol, direction=direction)
                        log.error("[RECONCILIATION] Failed to register protected orphan %s (%s): %s", bx_symbol, direction, exc)
                elif not tracked and matched_trade:
                    mark_issue("incomplete", "active_trade_protection_state_not_persisted", symbol=bx_symbol, direction=direction)
            else:
                mark_issue("incomplete", "exchange_protection_could_not_be_mapped_to_tracker", symbol=bx_symbol, direction=direction)
            continue

        log.warning(
            "[RECONCILIATION] %s (%s) Incomplete: SL=%s, TPs=%d/%d (hit: %s). Repairing missing...",
            bx_symbol, direction, "OK" if sl_valid else "MISSING", len(known_tp_legs), len(remaining_expected_legs), list(hit_legs)
        )

        # Audit P1-3 (check/repair skew mitigation): re-inspect protection
        # immediately before repairing. A TP fill, BE move or manual change
        # that happened between the first check and now is picked up here,
        # preventing duplicate repair orders.
        recheck = get_open_protection_directional(
            bx_symbol,
            direction,
            timeout_sec=recon_timeout,
            retryable=False,
        )
        if recheck.get("status") != "ok":
            mark_issue("unknown", f"pre_repair_protection_recheck_failed:{recheck.get('error') or recheck.get('status')}", symbol=bx_symbol, direction=direction)
            record_action({
                "record_type": "PROTECTION_RECHECK_UNKNOWN",
                "symbol": bx_symbol, "direction": direction, "position_qty": qty,
                "reason": "PRE_REPAIR_OPEN_ORDERS_QUERY_FAILED", "error": recheck.get("error"),
                "repair_attempted": False, "ts": int(time.time() * 1000),
            })
            log.warning("[PROTECTION_AUDIT] %s %s pre-repair open-orders state unknown; deferring repair to next cycle.", bx_symbol, direction)
            continue

        if recheck.get("status") == "ok":
            recheck_tp = list(recheck.get("tp_orders", []))
            recheck_sl = list(recheck.get("sl_orders", []))
            recheck_tracker_probe = _tp_orders_to_tracker(
                recheck_tp,
                direction=direction,
                avg_price=avg_price,
                effective_levels=effective_levels if isinstance(effective_levels, list) else None,
            )
            recheck_known_legs = {str(x.get("leg", "")).lower() for x in recheck_tracker_probe if x.get("leg")}
            recheck_sl_valid = False
            if recheck_sl:
                try:
                    r_sl_price = float(recheck_sl[0].get("stopPrice", 0) or recheck_sl[0].get("price", 0) or 0)
                    r_sl_amt = float(recheck_sl[0].get("origQty", 0) or recheck_sl[0].get("quantity", 0) or 0)
                    r_qty_matches = abs(r_sl_amt - qty) <= max(qty * 1e-6, 1e-12)
                    allow_break_even = be_activated or matched_trade is None or _is_be_or_profit_side_stop(direction, avg_price, r_sl_price)
                    if direction == "LONG":
                        r_price_matches = (r_sl_price <= avg_price * 1.003) if allow_break_even else (r_sl_price < avg_price)
                    elif direction == "SHORT":
                        r_price_matches = (r_sl_price >= avg_price * 0.997) if allow_break_even else (r_sl_price > avg_price)
                    else:
                        r_price_matches = False
                    recheck_sl_valid = bool(r_sl_price > 0 and r_sl_amt > 0 and r_qty_matches and r_price_matches and len(recheck_sl) == 1)
                except (TypeError, ValueError):
                    recheck_sl_valid = False
            if recheck_sl_valid and remaining_expected_legs.issubset(recheck_known_legs):
                log.info("[RECONCILIATION] %s (%s) complete on re-check; skipping repair.", bx_symbol, direction)
                continue

        sl_pct = _safe_float(matched_trade.get("planned_risk_pct"), 0.0) if matched_trade else 0.0
        if sl_pct <= 0:
            # For an orphan/unmatched current position, use the shipped fixed stop
            # policy rather than inventing a legacy ATR-based risk profile.
            sl_pct = float(FIXED_STOP_LOSS_PCT)

        tp_levels = []
        tp_quantity_metadata_incomplete = False
        tp_target_levels = _stored_tp_profile(matched_trade)
        if matched_trade and isinstance(tp_target_levels, list) and tp_target_levels:
            # Preserve the exact original profile and each leg's remaining target
            # quantity. This matters when a TP was partially filled and then
            # CANCELED: the replacement must cover only original_qty - executed_qty.
            tracked_tp_orders = matched_trade.get("tp_orders", [])
            tracked_tp_orders = tracked_tp_orders if isinstance(tracked_tp_orders, list) else []
            recorded_fills = matched_trade.get("tp_filled_qty", {})
            recorded_fills = recorded_fills if isinstance(recorded_fills, dict) else {}
            for level in tp_target_levels:
                if not isinstance(level, dict):
                    continue
                leg = str(level.get("leg", "")).strip().lower()
                if not leg or leg in hit_legs:
                    continue
                try:
                    pnl_pct = float(level.get("pnl_pct", 0))
                    fraction = float(level.get("close_fraction", 0))
                except (TypeError, ValueError):
                    continue
                if pnl_pct <= 0 or fraction <= 0:
                    continue

                raw_target_qty = level.get("qty")
                if raw_target_qty in (None, "", 0, 0.0):
                    tracked_order = next((
                        item for item in tracked_tp_orders
                        if isinstance(item, dict)
                        and str(item.get("leg") or "").strip().lower() == leg
                    ), None)
                    raw_target_qty = tracked_order.get("qty") if isinstance(tracked_order, dict) else None
                try:
                    target_qty = float(raw_target_qty) if raw_target_qty not in (None, "") else None
                    filled_qty = float(recorded_fills.get(leg, 0.0) or 0.0)
                except (TypeError, ValueError, OverflowError):
                    target_qty, filled_qty = None, float("nan")
                if not math.isfinite(filled_qty) or filled_qty < 0:
                    tp_quantity_metadata_incomplete = True
                    continue
                if target_qty is not None and (not math.isfinite(target_qty) or target_qty <= 0):
                    tp_quantity_metadata_incomplete = True
                    continue
                if target_qty is not None:
                    try:
                        remaining_target_decimal = max(
                            Decimal("0"), _decimal_quantity(raw_target_qty) - _decimal_quantity(recorded_fills.get(leg, 0.0) or 0.0)
                        )
                    except ValueError:
                        tp_quantity_metadata_incomplete = True
                        continue
                    remaining_target_qty = float(remaining_target_decimal)
                    quantity_tolerance = max(1e-10, target_qty * 1e-8)
                    if remaining_target_qty <= quantity_tolerance:
                        # A target exhausted by execution must be marked as hit by
                        # the tracker; it must never be recreated as a full leg.
                        tp_quantity_metadata_incomplete = True
                        continue
                    tp_levels.append({
                        "leg": leg, "pnl_pct": pnl_pct,
                        "close_fraction": fraction, "qty": remaining_target_qty,
                    })
                else:
                    if filled_qty > 1e-12:
                        tp_quantity_metadata_incomplete = True
                    tp_levels.append({"leg": leg, "pnl_pct": pnl_pct, "close_fraction": fraction})

            has_explicit_qty = ["qty" in level for level in tp_levels]
            if has_explicit_qty and any(has_explicit_qty) and not all(has_explicit_qty):
                tp_quantity_metadata_incomplete = True

        if tp_quantity_metadata_incomplete:
            mark_issue("deferred", "tp_quantity_metadata_incomplete", symbol=bx_symbol, direction=direction)
            record_action({
                "record_type": "PROTECTION_REPAIR_DEFERRED_TP_QUANTITY_UNKNOWN",
                "event_id": (matched_trade or {}).get("event_id"),
                "symbol": bx_symbol, "direction": direction,
                "position_qty": qty,
                "reason": "tracked_target_qty_or_applied_fill_qty_is_incomplete",
                "repair_attempted": False,
                "ts": int(time.time() * 1000),
            })
            continue

        if not tp_levels:
            if _is_squeeze_event(str((matched_trade or {}).get("event_type", ""))):
                default_levels = [
                    {"leg": f"tp{i}", "pnl_pct": round(sl_pct * rr, 6), "close_fraction": fraction}
                    for i, (rr, fraction) in enumerate(zip(SQUEEZE_TP_RR, SQUEEZE_TP_FRACTIONS), start=1)
                ]
            else:
                default_levels = [
                    {"leg": f"tp{i}", "pnl_pct": round(sl_pct * rr, 6), "close_fraction": fraction}
                    for i, (rr, fraction) in enumerate(zip(NORMAL_TP_RR, NORMAL_TP_FRACTIONS), start=1)
                ]
            tp_levels.extend([x for x in default_levels if x["leg"] not in hit_legs])

        if not tp_levels:
            final_rr = SQUEEZE_TP_RR[-1] if _is_squeeze_event(str((matched_trade or {}).get("event_type", ""))) else NORMAL_TP_RR[-1]
            tp_levels = [{"leg": "tp2", "pnl_pct": round(sl_pct * final_rr, 6), "close_fraction": 1.0}]

        trade_event_id = matched_trade.get("event_id") if matched_trade else f"REC_{bx_symbol}_{direction}"

        preserved_orphan_sl_price = None
        preserved_live_profit_sl_price = None
        preserved_tighter_matched_sl_price = None
        planned_sl_price = (avg_price if be_activated else
                            avg_price * (1.0 - sl_pct / 100.0) if direction == "LONG" else
                            avg_price * (1.0 + sl_pct / 100.0))
        observed_recheck_sl = _single_directional_sl_price(recheck_sl, direction)
        if observed_recheck_sl is not None:
            # A visible manually tightened profit stop outside the currently
            # supported BE band is not evidence that the position is unprotected.
            # Do not cancel, widen or market-close it just to repair a TP.
            beyond_be_band = (
                (direction == "LONG" and observed_recheck_sl > avg_price * 1.003)
                or (direction == "SHORT" and observed_recheck_sl < avg_price * 0.997)
            )
            if beyond_be_band:
                mark_issue("deferred", "existing_profit_sl_outside_supported_be_band", symbol=bx_symbol, direction=direction)
                record_action({
                    "record_type": "PROTECTION_REPAIR_DEFERRED_TIGHTER_SL",
                    "event_id": (matched_trade or {}).get("event_id"),
                    "symbol": bx_symbol, "direction": direction,
                    "observed_sl_price": observed_recheck_sl, "planned_sl_price": planned_sl_price,
                    "reason": "EXISTING_PROFIT_STOP_OUTSIDE_SUPPORTED_BE_BAND",
                    "repair_attempted": False, "ts": int(time.time() * 1000),
                })
                continue
            if matched_trade is not None and _sl_price_tighter(direction, observed_recheck_sl, planned_sl_price):
                preserved_tighter_matched_sl_price = observed_recheck_sl
        if len(recheck_sl) == 1:
            # Preserve an exchange-confirmed BE/profit-lock trigger even when
            # local tracking already exists; quantity repair must not widen it.
            candidate_sl_price = _safe_float(
                recheck_sl[0].get("stopPrice") or recheck_sl[0].get("price"), 0.0
            )
            if _is_be_or_profit_side_stop(direction, avg_price, candidate_sl_price):
                preserved_live_profit_sl_price = candidate_sl_price
            elif matched_trade is None and math.isfinite(candidate_sl_price) and candidate_sl_price > 0 and (
                (direction == "LONG" and candidate_sl_price <= avg_price * 1.003)
                or (direction == "SHORT" and candidate_sl_price >= avg_price * 0.997)
            ):
                preserved_orphan_sl_price = candidate_sl_price
        desired_repair_sl_price = (
            preserved_live_profit_sl_price
            if preserved_live_profit_sl_price is not None
            else (preserved_tighter_matched_sl_price if preserved_tighter_matched_sl_price is not None
                  else (avg_price if be_activated else preserved_orphan_sl_price))
        )

        # The tracker runs immediately before reconciliation, but a TP can fill
        # between those two passes. Never re-create a locally missing TP until
        # its original exchange order is proven canceled with zero execution.
        missing_tp_legs = remaining_expected_legs - recheck_known_legs
        missing_tp_state = _missing_tp_order_state(
            bx_symbol, matched_trade, missing_tp_legs,
        )
        if missing_tp_state.get("status") not in {"not_needed", "safe_to_replace"}:
            mark_issue(
                "deferred" if missing_tp_state.get("status") in {"unknown", "fill_pending_tracker"} else "incomplete",
                f"missing_tp_state_{missing_tp_state.get('status')}:{missing_tp_state.get('reason', '')}",
                symbol=bx_symbol, direction=direction,
            )
            record_action({
                "record_type": "PROTECTION_REPAIR_DEFERRED_TP_STATE",
                "event_id": (matched_trade or {}).get("event_id"),
                "symbol": bx_symbol, "direction": direction,
                "position_qty": qty, "missing_tp_legs": sorted(missing_tp_legs),
                "tp_order_state": missing_tp_state,
                "repair_attempted": False,
                "ts": int(time.time() * 1000),
            })
            continue

        # Refresh quantity and open protection together before modifying orders.
        # The earlier account snapshot/recheck may have become stale after a TP
        # fill. Unknown or unstable exchange state is not authorization to repair.
        fresh_live = _stable_live_protection_audit(
            bx_symbol, direction, stop_loss_pct=sl_pct,
            expected_sl_price=desired_repair_sl_price,
            timeout_sec=recon_timeout,
        )
        if fresh_live.get("status") != "ok":
            mark_issue("unknown", f"fresh_live_protection_audit_failed:{fresh_live.get('reason') or fresh_live.get('status')}", symbol=bx_symbol, direction=direction)
            record_action({
                "record_type": "PROTECTION_REPAIR_DEFERRED_LIVE_STATE",
                "event_id": (matched_trade or {}).get("event_id"),
                "symbol": bx_symbol, "direction": direction,
                "reason": fresh_live.get("reason", fresh_live.get("status")),
                "live_state": fresh_live, "repair_attempted": False,
                "ts": int(time.time() * 1000),
            })
            continue

        qty = float(fresh_live["live_qty"])
        avg_price = float(fresh_live["avg_price"])
        if tp_levels and all("qty" in level for level in tp_levels):
            planned_remaining_tp_qty = sum(float(level["qty"]) for level in tp_levels)
            tp_qty_tolerance = max(1e-8, qty * 1e-6)
            if abs(planned_remaining_tp_qty - qty) > tp_qty_tolerance:
                mark_issue("deferred", "planned_remaining_tp_quantity_mismatch", symbol=bx_symbol, direction=direction)
                record_action({
                    "record_type": "PROTECTION_REPAIR_DEFERRED_TP_QUANTITY_MISMATCH",
                    "event_id": (matched_trade or {}).get("event_id"),
                    "symbol": bx_symbol, "direction": direction,
                    "position_qty": qty,
                    "planned_remaining_tp_qty": planned_remaining_tp_qty,
                    "difference_qty": qty - planned_remaining_tp_qty,
                    "repair_attempted": False,
                    "ts": int(time.time() * 1000),
                })
                continue
        recheck = fresh_live["protection"]
        recheck_sl = list(recheck.get("sl_orders", []))
        recheck_tp = list(recheck.get("tp_orders", []))
        latest_sl_price = _single_directional_sl_price(recheck_sl, direction)
        intended_sl_price = desired_repair_sl_price if desired_repair_sl_price is not None else (
            avg_price * (1.0 - sl_pct / 100.0) if direction == "LONG" else avg_price * (1.0 + sl_pct / 100.0)
        )
        if latest_sl_price is not None and _sl_price_tighter(direction, latest_sl_price, intended_sl_price):
            # Manual/exchange protection changed after our first read. Do not
            # apply the older, wider repair plan. The next cycle can re-audit.
            mark_issue("deferred", "existing_tighter_sl_changed_before_repair", symbol=bx_symbol, direction=direction)
            record_action({
                "record_type": "PROTECTION_REPAIR_DEFERRED_TIGHTER_SL",
                "event_id": (matched_trade or {}).get("event_id"),
                "symbol": bx_symbol, "direction": direction,
                "observed_sl_price": latest_sl_price, "planned_sl_price": intended_sl_price,
                "reason": "EXISTING_TIGHTER_STOP_CHANGED_BEFORE_REPAIR",
                "repair_attempted": False, "ts": int(time.time() * 1000),
            })
            continue
        recheck_tracker_probe = _tp_orders_to_tracker(
            recheck_tp, direction=direction, avg_price=avg_price,
            effective_levels=effective_levels if isinstance(effective_levels, list) else None,
        )
        recheck_known_legs = {str(x.get("leg", "")).lower() for x in recheck_tracker_probe if x.get("leg")}
        if fresh_live.get("sl_valid") and remaining_expected_legs.issubset(recheck_known_legs):
            record_action({
                "record_type": "PROTECTION_REPAIR_SKIPPED_FRESH_STATE_COMPLETE",
                "event_id": (matched_trade or {}).get("event_id"),
                "symbol": bx_symbol, "direction": direction,
                "position_qty": qty, "sl_audit": fresh_live.get("sl_audit"),
                "tp_legs": sorted(recheck_known_legs),
                "ts": int(time.time() * 1000),
            })
            continue

        res = ensure_directional_protection(
            symbol=bx_symbol,
            direction=direction,
            avg_price=avg_price,
            qty=qty,
            stop_loss_pct=sl_pct,
            tp_levels=tp_levels,
            trade_id=str(trade_event_id).replace("EVT_", ""),
            stop_loss_price=desired_repair_sl_price,
        )

        status = str(res.get("status", "")).upper()
        repaired_tp = res.get("tp_orders", [])
        repaired_sl = res.get("sl_result", {})
        record_action({
            "record_type": "PROTECTION_REPAIR_RESULT",
            "event_id": (matched_trade or {}).get("event_id"),
            "symbol": bx_symbol, "direction": direction, "position_qty": qty,
            "repair_status": status, "repair_error": res.get("error"),
            "repair_rolled_back": bool(res.get("rolled_back")),
            "returned_sl": repaired_sl if isinstance(repaired_sl, dict) else None,
            "returned_tp_count": len(repaired_tp) if isinstance(repaired_tp, list) else None,
            "returned_tps": repaired_tp if isinstance(repaired_tp, list) else None,
            "protection_audit": res.get("protection_audit"),
            "ts": int(time.time() * 1000),
        })

        # Persist returned TP identities immediately after the repair call. A
        # MARKET TP may already be filled (therefore absent from openOrders), and
        # a later SL/openOrders audit may fail or detect a resized position. Keep
        # the last verified SL unchanged here; this is order-fill tracking only,
        # not a declaration that the repaired protection set is healthy.
        if matched_trade and isinstance(repaired_tp, list) and repaired_tp:
            prior_tp_orders = matched_trade.get("tp_orders") if isinstance(matched_trade.get("tp_orders"), list) else []
            merged_tp_orders = _merge_tp_tracking_orders(prior_tp_orders, repaired_tp)
            tracking_saved = update_active_trade_protection(
                symbol=bx_symbol, direction=direction, tp_orders=merged_tp_orders,
                sl_result=matched_trade.get("sl_order", {}) if isinstance(matched_trade.get("sl_order"), dict) else {},
                effective_tp_levels=matched_trade.get("effective_tp_levels") or res.get("effective_tp_levels"),
                tp_mode=res.get("tp_mode") or matched_trade.get("active_tp_mode") or matched_trade.get("tp_mode"),
                effective_weighted_rr=matched_trade.get("effective_weighted_rr"),
                be_activated=be_activated,
                tp_repair_state=str(res.get("tp_repair_state") or "attempted"),
            )
            record_action({
                "record_type": "PROTECTION_REPAIR_TP_TRACKING_PERSISTED",
                "event_id": matched_trade.get("event_id"),
                "symbol": bx_symbol, "direction": direction,
                "persisted": bool(tracking_saved),
                "tracked_tp_order_ids": [str(x.get("order_id") or x.get("orderId") or "") for x in merged_tp_orders],
                "ts": int(time.time() * 1000),
            })

        # Verify the post-repair exchange state, not just the function's return.
        post_repair = get_open_protection_directional(
            bx_symbol, direction, timeout_sec=recon_timeout, retryable=False,
        )
        expected_sl_price = desired_repair_sl_price if desired_repair_sl_price is not None else (
            avg_price * (1.0 - sl_pct / 100.0) if direction == "LONG" else avg_price * (1.0 + sl_pct / 100.0)
        )
        if post_repair.get("status") != "ok":
            post_sl_valid, post_sl_audit = False, {
                "audit_reason": "POST_REPAIR_OPEN_ORDERS_STATE_UNAVAILABLE",
                "response": post_repair,
            }
        else:
            # Immediate MARKET TP can reduce (or close) the position inside
            # ensure_directional_protection(). Never audit the resized SL
            # against the pre-repair quantity.
            try:
                post_position = get_position_directional(
                    bx_symbol, direction, close_connection=True,
                )
            except Exception as exc:
                post_position = {
                    "status": "error",
                    "error": f"post_repair_position_query:{type(exc).__name__}:{exc}",
                }
            post_position_status = str(post_position.get("status") or "").lower() if isinstance(post_position, dict) else "error"
            if post_position_status == "found":
                post_repair_qty = abs(_safe_float(post_position.get("positionAmt"), 0.0))
                if not math.isfinite(post_repair_qty) or post_repair_qty <= 0:
                    mark_issue("unknown", "post_repair_position_quantity_invalid", symbol=bx_symbol, direction=direction)
                    continue
                post_sl_valid, post_sl_audit = _audit_exact_single_sl(
                    post_repair, direction=direction, avg_price=avg_price,
                    expected_price=expected_sl_price, expected_qty=post_repair_qty,
                )
                post_sl_audit["expected_qty_source"] = "fresh_post_repair_position"
                post_sl_audit["expected_qty"] = post_repair_qty
            elif post_position_status == "not_found":
                # The position may have been fully closed by an immediate TP.
                # Do not misclassify that as a missing/undersized stop.
                mark_issue("deferred", "position_closed_during_protection_repair_lifecycle_reconciliation_required", symbol=bx_symbol, direction=direction)
                record_action({
                    "record_type": "PROTECTION_REPAIR_POSITION_CLOSED_DURING_REPAIR",
                    "event_id": (matched_trade or {}).get("event_id"),
                    "symbol": bx_symbol, "direction": direction,
                    "repair_status": status,
                    "returned_tps": repaired_tp if isinstance(repaired_tp, list) else [],
                    "position_snapshot": post_position,
                    "ts": int(time.time() * 1000),
                })
                continue
            else:
                mark_issue("unknown", "post_repair_position_state_unavailable", symbol=bx_symbol, direction=direction)
                record_action({
                    "record_type": "PROTECTION_POST_REPAIR_POSITION_UNKNOWN",
                    "event_id": (matched_trade or {}).get("event_id"),
                    "symbol": bx_symbol, "direction": direction,
                    "position_snapshot": post_position,
                    "ts": int(time.time() * 1000),
                })
                continue
        if post_repair.get("status") != "ok":
            mark_issue("unknown", f"post_repair_protection_state_unknown:{post_repair.get('error') or post_repair.get('status')}", symbol=bx_symbol, direction=direction)
            record_action({
                "record_type": "PROTECTION_POST_REPAIR_UNKNOWN",
                "event_id": (matched_trade or {}).get("event_id"),
                "symbol": bx_symbol, "direction": direction, "position_qty": qty,
                "reason": "POST_REPAIR_OPEN_ORDERS_QUERY_FAILED", "error": post_repair.get("error"),
                "repair_status": status, "protection_audit": post_sl_audit,
                "emergency_close_attempted": False, "ts": int(time.time() * 1000),
            })
            # API failure cannot distinguish a working SL from a missing one.
            # Defer additional actions to the next successful reconciliation.
            continue

        actual_post_tps = list(post_repair.get("tp_orders", [])) if isinstance(post_repair.get("tp_orders"), list) else []
        actual_post_tp_ids = {
            str(order.get("orderId") or order.get("order_id") or "")
            for order in actual_post_tps if isinstance(order, dict) and str(order.get("orderId") or order.get("order_id") or "")
        }
        returned_success_tp_ids = _returned_success_tp_ids(repaired_tp)
        missing_returned_tp_ids = sorted(returned_success_tp_ids - actual_post_tp_ids)
        record_action({
            "record_type": "PROTECTION_POST_REPAIR_AUDIT",
            "event_id": (matched_trade or {}).get("event_id"),
            "symbol": bx_symbol, "direction": direction, "position_qty": qty,
            "open_orders_status": post_repair.get("status"),
            "sl_valid": bool(post_sl_valid), "sl_audit": post_sl_audit,
            "actual_tp_count": len(actual_post_tps),
            "actual_tp_order_ids": sorted(actual_post_tp_ids),
            "returned_success_tp_order_ids": sorted(returned_success_tp_ids),
            "missing_returned_tp_order_ids": missing_returned_tp_ids,
            "ts": int(time.time() * 1000),
        })
        if not post_sl_valid:
            record_action({
                "record_type": "PROTECTION_REPAIR_FAILED_UNPROTECTED",
                "event_id": (matched_trade or {}).get("event_id"),
                "symbol": bx_symbol, "direction": direction, "position_qty": qty,
                "reason": post_sl_audit.get("audit_reason"), "protection_audit": post_sl_audit,
                "repair_status": status, "repair_error": res.get("error"),
                "emergency_close_required": True, "emergency_close_attempted": False,
                "ts": int(time.time() * 1000),
            })
            # Only close after a successful exchange query proves that no single
            # correct residual SL exists. Reconfirm current position quantity.
            # A TP can execute while repair is in flight, and BingX may resize
            # the remaining SL automatically. Re-audit with a stable fresh
            # position/orders snapshot before sending a MARKET close.
            final_live = _stable_live_protection_audit(
                bx_symbol, direction, stop_loss_pct=sl_pct,
                expected_sl_price=expected_sl_price,
                timeout_sec=recon_timeout,
            )
            if final_live.get("status") != "ok":
                mark_issue("unknown", f"emergency_close_live_audit_unknown:{final_live.get('reason') or final_live.get('status')}", symbol=bx_symbol, direction=direction)
                record_action({
                    "record_type": "PROTECTION_EMERGENCY_CLOSE_SKIPPED",
                    "event_id": (matched_trade or {}).get("event_id"),
                    "symbol": bx_symbol, "direction": direction,
                    "reason": "FRESH_POSITION_OR_PROTECTION_STATE_UNKNOWN_OR_NOT_FOUND",
                    "final_live_audit": final_live,
                    "emergency_close_attempted": False,
                    "ts": int(time.time() * 1000),
                })
                continue

            if final_live.get("sl_valid"):
                mark_issue("incomplete", "repair_deferred_after_fresh_valid_sl_but_tp_state_incomplete", symbol=bx_symbol, direction=direction)
                record_action({
                    "record_type": "PROTECTION_EMERGENCY_CLOSE_SKIPPED",
                    "event_id": (matched_trade or {}).get("event_id"),
                    "symbol": bx_symbol, "direction": direction,
                    "position_qty": final_live.get("live_qty"),
                    "reason": "FRESH_LIVE_SL_VALID_AFTER_POSITION_CHANGE",
                    "final_live_audit": final_live,
                    "emergency_close_attempted": False,
                    "ts": int(time.time() * 1000),
                })
                continue

            live_qty = float(final_live["live_qty"])
            emergency_result = emergency_close_position(
                bx_symbol, direction, live_qty,
                reason_token=f"RECONSL:{str((matched_trade or {}).get('event_id') or bx_symbol).replace('EVT_', '')}",
                require_live_position=True,
                require_unprotected_position=True,
                expected_sl_price=expected_sl_price,
            )
            mark_issue("deferred", "emergency_close_attempted_reconciliation_required", symbol=bx_symbol, direction=direction)
            record_action({
                "record_type": "PROTECTION_EMERGENCY_CLOSE_RESULT",
                "event_id": (matched_trade or {}).get("event_id"),
                "symbol": bx_symbol, "direction": direction, "position_qty": live_qty,
                "reason": "FRESH_AUDIT_CONFIRMED_NO_VALID_SL", "result": emergency_result,
                "final_live_audit": final_live,
                "ts": int(time.time() * 1000),
            })
            continue

        if missing_returned_tp_ids:
            mark_issue("incomplete", "returned_tp_orders_not_visible_after_repair", symbol=bx_symbol, direction=direction)
            record_action({
                "record_type": "PROTECTION_REPAIR_TP_MISMATCH",
                "event_id": (matched_trade or {}).get("event_id"),
                "symbol": bx_symbol, "direction": direction, "position_qty": qty,
                "reason": "RETURNED_TP_ORDER_NOT_VISIBLE_AFTER_REPAIR",
                "missing_order_ids": missing_returned_tp_ids,
                "actual_order_ids": sorted(actual_post_tp_ids),
                "repair_status": status, "ts": int(time.time() * 1000),
            })
            continue

        if status != "PROTECTED" or not repaired_tp or not repaired_sl:
            mark_issue("incomplete", f"protection_repair_incomplete:{status or 'UNKNOWN'}", symbol=bx_symbol, direction=direction)
            record_action({
                "record_type": "PROTECTION_REPAIR_INCOMPLETE",
                "event_id": (matched_trade or {}).get("event_id"),
                "symbol": bx_symbol, "direction": direction, "position_qty": qty,
                "reason": "SL_CONFIRMED_TP_OR_REPAIR_INCOMPLETE", "repair_status": status,
                "repair_error": res.get("error"), "post_repair_sl_audit": post_sl_audit,
                "returned_tp_count": len(repaired_tp) if isinstance(repaired_tp, list) else None,
                "returned_tps": repaired_tp if isinstance(repaired_tp, list) else None,
                "ts": int(time.time() * 1000),
            })
            # A confirmed SL keeps the position protected. If at least one TP was
            # returned, persist these actual orders even in SL_ONLY status.
            if status not in {"PROTECTED", "SL_ONLY"} or not repaired_tp or not repaired_sl:
                continue

        if status in {"PROTECTED", "SL_ONLY"} and repaired_tp and repaired_sl:
            final_tp_orders = _merge_tp_tracking_orders(
                matched_trade.get("tp_orders", []) if isinstance(matched_trade, dict) else [],
                repaired_tp,
            )
            tracked = update_active_trade_protection(
                symbol=bx_symbol,
                direction=direction,
                tp_orders=final_tp_orders,
                sl_result=repaired_sl,
                effective_tp_levels=res.get("effective_tp_levels"),
                tp_mode=res.get("tp_mode"),
                effective_weighted_rr=res.get("effective_weighted_rr"),
                be_activated=be_activated,
                tp_repair_state=str(res.get("tp_repair_state") or "attempted"),
            )
            if not tracked and not matched_trade:
                reconciliation_event_id = _reconciliation_event_id(
                    bx_symbol, direction, avg_price, qty, p, active_trades
                )
                live_levels = res.get("effective_tp_levels") if isinstance(res.get("effective_tp_levels"), list) else []
                if not live_levels:
                    live_levels = _tp_orders_to_tracker(
                        repaired_tp, direction=direction, avg_price=avg_price,
                    )
                reconciled_setup = _build_reconciled_setup(
                    avg_price=avg_price,
                    direction=direction,
                    risk_pct=sl_pct,
                    tp_levels=live_levels,
                    risk_pct_source="FIXED_STOP_POLICY_FALLBACK",
                    invalidation_price=expected_sl_price,
                )
                register_active_trade(
                    event_id=reconciliation_event_id,
                    symbol=bx_symbol.replace("-USDT", ""),
                    name=bx_symbol.replace("-USDT", ""),
                    direction=direction,
                    entry_price=avg_price,
                    qty=qty,
                    tp_orders=repaired_tp,
                    sl_result=repaired_sl,
                    event_type="RECONCILED_POSITION",
                    timeframe="1h",
                    score=50.0,
                    setup=reconciled_setup,
                    requested_entry_price=avg_price,
                    be_activated=_is_be_or_profit_side_stop(direction, avg_price, _safe_float(repaired_sl.get("stop_price"), 0.0)),
                    be_activation_ts=int(time.time() * 1000) if _is_be_or_profit_side_stop(direction, avg_price, _safe_float(repaired_sl.get("stop_price"), 0.0)) else None,
                    tp_repair_state="attempted",
                )
                _record_reconciled_trade_open(
                    bx_symbol.replace("-USDT", ""), direction, avg_price, qty,
                    event_id=reconciliation_event_id,
                    tp_orders=repaired_tp, sl_result=repaired_sl,
                    setup=reconciled_setup,
                )

            first_tp = min((float(x.get("pnl_pct", 0)) for x in (repaired_tp or []) if x.get("pnl_pct") is not None), default=0.0)
            log.info("[RECONCILIATION] Protection restored for %s (%s): SL=%.2f%%, first TP=+%.2f%%", bx_symbol, direction, sl_pct, first_tp)
    
    summary = result()
    if summary["complete"]:
        log.info(
            "[RECONCILIATION] Finished in %.1fs; all %d position(s) have a resolved protection state.",
            time.monotonic() - started, positions_checked,
        )
    else:
        log.error(
            "[RECONCILIATION] Finished in %.1fs with status=%s; new entries must remain blocked. issues=%s",
            time.monotonic() - started, summary["status"], summary["issues"],
        )
    return summary


def _market_entry_outcome_unknown(execution_result: dict[str, Any]) -> bool:
    """Return True when an accepted/denied entry left the exchange outcome unprovable."""
    if not isinstance(execution_result, dict):
        return False
    if str(execution_result.get("status", "")).upper() != "OPEN_FAILED":
        return False
    open_result = execution_result.get("open_result")
    return isinstance(open_result, dict) and str(open_result.get("status", "")).lower() == "unknown"


def _symbol_identity_for_state(value: Any) -> str:
    raw = str(value or "").strip().upper().replace("_", "-").replace("/", "-")
    try:
        canonical = to_bx_symbol(raw)
    except Exception:
        canonical = None
    if canonical:
        return str(canonical).strip().upper().replace("_", "-").replace("/", "-")
    return raw if "-" in raw else (raw + "-USDT" if raw else "")


def _pending_protection_cleanup_for(symbol: str, direction: str) -> str | None:
    """Return a pending cleanup/entry-quarantine record for this symbol-side."""
    target_direction = str(direction or "").upper()
    if _ENTRY_EXECUTION_SAFETY_LATCH_REASON:
        return "PROCESS_ENTRY_SAFETY_LATCH"
    try:
        trades = _load_active_trades()
        fallback_latches = _load_entry_order_quarantine_latches()
    except Exception:
        # If either durable state cannot be inspected, don't guess that the
        # symbol-side is clear.
        return "UNKNOWN_ACTIVE_TRADE_STATE"
    pending = [
        (record_id, trade) for record_id, trade in trades.items()
        if isinstance(trade, dict) and (trade.get("close_cleanup_pending") or trade.get("entry_order_resolution_pending"))
    ]
    pending.extend(
        (record_id, trade) for record_id, trade in fallback_latches.items()
    )
    if not pending:
        return None
    target_symbol = _symbol_identity_for_state(symbol)
    for record_id, trade in pending:
        trade_direction = str(trade.get("direction") or "").upper()
        trade_symbol = _symbol_identity_for_state(trade.get("symbol"))
        if trade_direction == target_direction and trade_symbol == target_symbol:
            return str(record_id)
    return None


def _finalize_rollback_protection_cleanup(
    symbol: str, direction: str, event_id: str, rollback: dict | None
) -> dict:
    """Clean rollback-created protection or persist a retryable cleanup-only state."""
    global _ENTRY_EXECUTION_SAFETY_LATCH_REASON
    rollback = rollback if isinstance(rollback, dict) else {}
    rollback_status = str(rollback.get("status", "unknown") or "unknown").lower()
    if rollback_status != "closed":
        # A failed/ambiguous close is not permission to cancel protection. Persist
        # the retryable identity anyway: it prevents a second entry while the
        # engine cannot prove whether the first position still exists.
        cleanup = {
            "status": "pending",
            "error": f"rollback_not_confirmed_closed:{rollback_status}",
            "position_state": "unknown_or_still_open",
        }
    else:
        try:
            cleanup = cleanup_directional_protection_after_close(symbol, direction)
        except Exception as exc:
            cleanup = {"status": "pending", "error": f"cleanup_exception:{type(exc).__name__}:{exc}"}
    if isinstance(cleanup, dict) and cleanup.get("status") == "cleaned":
        return cleanup

    reason = str((cleanup or {}).get("error", "protection_cleanup_state_unknown")) if isinstance(cleanup, dict) else "malformed_cleanup_result"
    try:
        pending_id = queue_protection_cleanup_pending(
            symbol, direction, reason, source_event_id=event_id,
        )
    except Exception as exc:
        pending_id = None
        reason = f"{reason}; failed_to_persist_cleanup_queue:{type(exc).__name__}:{exc}"
        # The ordinary cleanup queue is not durable. Convert this into the
        # stronger entry-order quarantine, whose tracker implementation has an
        # independent fallback latch outside active_trades.json.
        try:
            pending_id = queue_entry_order_resolution_pending(
                symbol, direction, reason, source_event_id=event_id,
                order_status="ROLLBACK_OR_PROTECTION_CLEANUP_UNKNOWN",
            )
        except Exception as quarantine_exc:
            _ENTRY_EXECUTION_SAFETY_LATCH_REASON = (
                f"Rollback protection quarantine could not be persisted for {symbol} {direction}: {quarantine_exc}"
            )
            reason = f"{reason}; failed_to_persist_entry_quarantine:{type(quarantine_exc).__name__}:{quarantine_exc}"
    record_action({
        "record_type": "ROLLBACK_PROTECTION_CLEANUP_PENDING",
        "event_id": event_id, "symbol": symbol, "direction": direction,
        "cleanup": cleanup, "pending_cleanup_id": pending_id,
        "error": reason, "ts": int(time.time() * 1000),
    })
    log.critical(
        "[EXECUTION] Rollback outcome for %s %s does not have verified protection cleanup; pending_id=%s error=%s",
        direction, symbol, pending_id or "NOT_PERSISTED", reason,
    )
    try:
        send_tg(
            f"⚠️ <b>Rollback protection cleanup pending</b>\n"
            f"Symbol: <code>{html.escape(str(symbol), quote=False)}</code> | Side: <code>{html.escape(str(direction), quote=False)}</code>\n"
            f"Event: <code>{html.escape(str(event_id), quote=False)}</code>\n"
            f"Cleanup: <code>{html.escape(str(reason)[:600], quote=False)}</code>\n"
            f"New entries for this symbol/side are blocked until cleanup is verified."
        )
    except Exception as exc:
        log.error("[TELEGRAM] Could not notify rollback cleanup failure: %s", exc)
    if isinstance(cleanup, dict):
        cleanup = dict(cleanup)
    else:
        cleanup = {"status": "pending"}
    cleanup["pending_cleanup_id"] = pending_id
    return cleanup


def _handle_rollback_followup(
    *,
    symbol: str,
    direction: str,
    event_id: str,
    trade_id: str,
    last_known_position: dict,
    protection: dict,
    setup: dict,
    sl_pct: float,
    tp_levels: list,
    last_known_qty: float,
    last_known_avg_price: float,
) -> tuple[str, dict, dict]:
    """Resolve a rollback with a fresh position read before removing protection.

    A MARKET close can be acknowledged as closed while a later exchange snapshot
    shows a residual. Protection must stay in place until absence is re-confirmed;
    residual positions are repaired/closed or returned through normal tracker paths.
    """
    result_protection = dict(protection) if isinstance(protection, dict) else {}
    result_position = {**(last_known_position or {}), "positionAmt": 0.0}
    try:
        post_close = get_position_directional(symbol, direction)
    except Exception as exc:
        post_close = {"status": "error", "error": str(exc)}
    post_status = str(post_close.get("status", "")).lower() if isinstance(post_close, dict) else "error"

    if post_status == "not_found":
        result_protection["rollback_protection_cleanup"] = _finalize_rollback_protection_cleanup(
            symbol, direction, event_id, result_protection.get("emergency_close")
        )
        record_action({
            "record_type": "ROLLBACK_POST_CLOSE_STATE", "event_id": event_id,
            "symbol": symbol, "direction": direction, "post_close_status": "not_found",
            "protection_cleanup": result_protection.get("rollback_protection_cleanup"),
            "ts": int(time.time() * 1000),
        })
        return "opened_rolled_back", result_position, result_protection

    if post_status == "found":
        post_qty = abs(_safe_float(post_close.get("positionAmt"), 0.0))
        post_avg = _safe_float(post_close.get("avgPrice") or post_close.get("entryPrice"), last_known_avg_price)
        if post_qty > 0 and math.isfinite(post_qty) and post_avg > 0 and math.isfinite(post_avg):
            result_position = {**post_close, "positionAmt": post_qty, "avgPrice": post_avg}
            result_protection["rolled_back"] = False
            log.critical(
                "[EXECUTION] Rollback close was contradicted by live residual %s %s qty=%s; protection cleanup deferred",
                direction, symbol, post_qty,
            )
            try:
                recovery = install_protection(
                    symbol=symbol, direction=direction, position=result_position,
                    setup=setup, sl_pct=sl_pct, tp_levels=tp_levels,
                    trade_id=f"{trade_id}:RESIDUAL",
                )
            except Exception as exc:
                recovery = {"status": "PROTECTION_EXCEPTION", "error": str(exc)}
            result_protection["rollback_position_recovery"] = recovery
            recovery_status = str(recovery.get("status", "")).upper()
            record_action({
                "record_type": "ROLLBACK_RESIDUAL_POSITION_FOUND", "event_id": event_id,
                "symbol": symbol, "direction": direction, "position_qty": post_qty,
                "protection_recovery_status": recovery_status,
                "protection_recovery_error": recovery.get("error"),
                "protection_cleanup_deferred": True, "ts": int(time.time() * 1000),
            })
            if recovery_status in {"PROTECTED", "SL_ONLY"}:
                result_protection = {
                    **result_protection, **recovery,
                    "rollback_position_recovery": recovery, "rolled_back": False,
                }
                return ("opened_protected" if recovery_status == "PROTECTED" else "opened_protection_check_required"), result_position, result_protection

            # A protection repair that has not proven a valid SL gets one bounded
            # emergency close for the confirmed residual. Do not cancel protection
            # unless that close returns a verified closed state.
            close_result = recovery.get("emergency_close") if isinstance(recovery.get("emergency_close"), dict) else None
            if not isinstance(close_result, dict) or str(close_result.get("status", "")).lower() != "closed":
                close_result = emergency_close_position(
                    symbol, direction, post_qty,
                    reason_token=f"ROLLBACKRESIDUAL:{trade_id}:{int(time.time() * 1000)}",
                )
            result_protection["rollback_residual_close"] = close_result
            if str(close_result.get("status", "")).lower() == "closed":
                result_position = {**result_position, "positionAmt": 0.0}
                result_protection["rolled_back"] = True
                result_protection["rollback_protection_cleanup"] = _finalize_rollback_protection_cleanup(
                    symbol, direction, event_id, close_result
                )
                return "opened_rolled_back", result_position, result_protection

            result_protection["rolled_back"] = False
            result_protection["rollback_state_unknown"] = True
            log.critical(
                "[EXECUTION] Residual %s %s qty=%s remains unresolved after repair/close; it will be registered for tracker/reconciliation",
                direction, symbol, post_qty,
            )
            try:
                send_tg(
                    f"🚨 <b>Rollback left a live position</b>\n"
                    f"Symbol: <code>{html.escape(str(symbol), quote=False)}</code> | Side: <code>{html.escape(str(direction), quote=False)}</code>\n"
                    f"Qty: <code>{html.escape(str(post_qty), quote=False)}</code>\n"
                    "Protection repair and emergency close were not confirmed; the position is retained for reconciliation."
                )
            except Exception:
                pass
            return "opened_protection_failed", result_position, result_protection

    # An API error, malformed FOUND response, or unrecognized state is not proof
    # of closure. Leave existing exchange orders untouched and persist a nonzero
    # last-known quantity in tracker state to block blind re-entry and retry later.
    result_position = {
        **(last_known_position or {}),
        "positionAmt": abs(last_known_qty),
        "avgPrice": last_known_avg_price,
    }
    result_protection["rolled_back"] = False
    result_protection["rollback_state_unknown"] = True
    result_protection["rollback_state_error"] = str((post_close or {}).get("error") or post_status or "unknown")
    record_action({
        "record_type": "ROLLBACK_POST_CLOSE_STATE_UNKNOWN", "event_id": event_id,
        "symbol": symbol, "direction": direction, "post_close_status": post_status or "unknown",
        "error": result_protection["rollback_state_error"],
        "protection_cleanup_deferred": True, "last_known_qty": abs(last_known_qty),
        "ts": int(time.time() * 1000),
    })
    log.critical(
        "[EXECUTION] Rollback position state unknown for %s %s; leaving protection untouched and retaining local tracking: %s",
        direction, symbol, result_protection["rollback_state_error"],
    )
    return "opened_protection_check_required", result_position, result_protection


def _vst_short_supply_guard_enabled(direction, setup):
    """Explicit opt-in; apply to every supported VST alias, never live or existing trades."""
    return (str(EXECUTION_MODE).strip().lower() in VST_EXECUTION_MODES
            and os.environ.get("VST_SHORT_1H_SUPPLY_GUARD", "false").strip().lower() == "true"
            and str(direction).upper() == "SHORT"
            and str(setup.get("event_timeframe")).strip().lower() == "1h")


def _vst_short_supply_guard(direction, setup, room):
    """Frozen experimental exclusion: nearest SUPPLY is in (1, 3] R."""
    if not _vst_short_supply_guard_enabled(direction, setup):
        return False
    zone = room.get("nearest_supporting_zone")
    distance = finite_number(room.get("supporting_zone_distance_r"))
    return (isinstance(zone, dict) and zone.get("zone_type") == "SUPPLY"
            and distance is not None and 1.0 + 1e-9 < distance <= 3.0 + 1e-9)


def _validate_vst_supply_snapshot(snapshot):
    """Reject missing, stale or malformed production geometry, not a valid empty zone list."""
    if not isinstance(snapshot, dict) or snapshot.get("timeframe") != "4h":
        raise ValueError("missing production 4H supply snapshot")
    latest = finite_number(snapshot.get("latest_closed_timestamp"))
    now_ms = int(time.time() * 1000)
    expected = (now_ms // SR_INTERVAL_MS - 1) * SR_INTERVAL_MS
    if latest != expected or (now_ms - (expected + SR_INTERVAL_MS - 1)) / 60000.0 > SR_MAX_DATA_AGE_MIN:
        raise ValueError("stale 4H supply snapshot")
    active = snapshot.get("active_zones")
    if not isinstance(active, list):
        raise ValueError("missing explicit active supply/demand geometry")
    for raw in active:
        if not isinstance(raw, dict):
            raise ValueError("invalid active zone")
        top = finite_number(raw.get("top", raw.get("upper")))
        bottom = finite_number(raw.get("bottom", raw.get("lower")))
        center = finite_number(raw.get("center", raw.get("poi")))
        if (str(raw.get("kind", "")).upper() not in {"H", "L"}
                or top is None or bottom is None or center is None
                or not 0 < bottom <= center <= top):
            raise ValueError("invalid active zone geometry")


def _vst_supply_room_at_price(snapshot, setup, direction, event_type, reference):
    """Use exactly the existing planned-risk and TP-room geometry at current price."""
    _validate_vst_supply_snapshot(snapshot)
    reference = finite_number(reference)
    risk = finite_number(setup.get("risk_pct"))
    if reference is None or reference <= 0 or risk is None or risk <= 0:
        raise ValueError("invalid reference/risk for supply guard")
    preview = dict(setup, entry_reference=reference,
                   invalidation_price=reference * (1.0 + risk / 100.0))
    sl_pct, levels = build_tp_levels(preview, direction, event_type=event_type)
    rr = tuple(float(level.get("pnl_pct", 0) or 0) / max(float(sl_pct), 1e-12)
               for level in levels)
    return evaluate_sr_room(snapshot, entry_price=reference, direction=direction,
                            risk_pct=risk, target_rrs=rr)


def execute_new_position(symbol: str, direction: str, price: float, setup: dict, event_id: str, *, pre_entry_position_absent: bool = False) -> dict:
    global _ENTRY_EXECUTION_SAFETY_LATCH_REASON
    direction = str(direction).upper()
    trade_id = event_id.replace("EVT_", "")

    if _ENTRY_EXECUTION_SAFETY_LATCH_REASON:
        return {
            "status": "ENTRY_SAFETY_LATCH_ACTIVE", "mode": EXECUTION_MODE,
            "order_id": None, "position": {},
            "error": _ENTRY_EXECUTION_SAFETY_LATCH_REASON,
        }
    # Recheck the frozen features at the execution boundary, before any exchange call.
    if EXECUTION_ENABLED:
        admission = evaluate_entry(direction, setup)
        if not admission["allowed"]:
            return {"status": "ENTRY_POLICY_REJECTED", "order_id": None,
                    "mode": EXECUTION_MODE, "position": {}, "admission": admission,
                    "error": admission["reason"]}
    pending_cleanup_id = _pending_protection_cleanup_for(symbol, direction)
    if pending_cleanup_id:
        reason = f"protection cleanup is pending for {symbol} {direction} ({pending_cleanup_id})"
        log.critical("[EXECUTION] %s; refusing new entry until cleanup is verified", reason)
        return {
            "status": "PROTECTION_CLEANUP_PENDING", "mode": EXECUTION_MODE,
            "order_id": None, "position": {}, "error": reason,
            "pending_cleanup_id": pending_cleanup_id,
        }

    log.info("[EXECUTION] Preparing market entry: %s %s at ref price %.8g...", direction, symbol, price)

    # Hard pre-order drift guard against price movement while the opportunity
    # was being evaluated. The old implementation only compared trigger/event
    # prices and then discovered excessive drift after the fill, which could
    # force an expensive emergency close.
    def _postfill_rollback_outcome(
        failure_status: str, rollback_result: dict, cleanup_result: dict,
        error: str, *, setup_used: dict | None = None, extra: dict | None = None,
    ) -> dict:
        """Keep a non-flat or ambiguous post-fill rollback in the normal tracker.

        A cleanup-only quarantine prevents another entry, but does not manage the
        live position. Preserve the last confirmed fill when a fresh read is not
        authoritative; the tracker can then reconcile it on the next cycle.
        """
        rolled_back = str((rollback_result or {}).get("status", "")).lower() == "closed"
        if rolled_back:
            result_position = {**position, "positionAmt": 0.0}
            status = failure_status
        else:
            result_position = {**position, "positionAmt": actual_qty, "avgPrice": actual_avg_price}
            read_status = "unknown"
            try:
                fresh_position = get_position_directional(symbol, direction)
                read_status = str(fresh_position.get("status", "")).lower() if isinstance(fresh_position, dict) else "unknown"
                if read_status == "found":
                    residual_qty = abs(_safe_float(fresh_position.get("positionAmt"), 0.0))
                    residual_avg = _safe_float(fresh_position.get("avgPrice") or fresh_position.get("entryPrice"), actual_avg_price)
                    if residual_qty > 0 and math.isfinite(residual_qty) and residual_avg > 0 and math.isfinite(residual_avg):
                        result_position = {**fresh_position, "positionAmt": residual_qty, "avgPrice": residual_avg}
                        status = "opened_protection_failed"
                    else:
                        read_status = "malformed_found_position"
            except Exception as position_exc:
                read_status = f"read_error:{type(position_exc).__name__}"
            if read_status != "found":
                status = "opened_protection_check_required"
            # Do not claim a one-read NOT_FOUND is a verified rollback.
            if status not in {"opened_protection_failed", "opened_protection_check_required"}:
                status = "opened_protection_check_required"

        result_protection = {
            "status": "ROLLBACK_UNCONFIRMED" if not rolled_back else "ROLLED_BACK",
            "sl_result": {}, "tp_orders": [],
            "tp_repair_state": "not_attempted",
            "rollback": rollback_result,
            "rollback_protection_cleanup": cleanup_result,
            "protection_confirmed": False if not rolled_back else True,
        }
        result = {
            "status": status, "entry_failure_status": failure_status,
            "mode": EXECUTION_MODE, "order_id": order_id,
            "position": result_position, "open_result": opened,
            "execution_quality": execution_quality, "error": error,
            "emergency_close": rollback_result, "rolled_back": rolled_back,
            "rollback_state_unknown": not rolled_back,
            "protection_cleanup": cleanup_result,
            "protection": result_protection,
            "setup_used_for_protection": setup_used if isinstance(setup_used, dict) else dict(setup),
            "fill_ts_ms": fill_ts_ms,
            "notional_usdt": _safe_float(result_position.get("avgPrice"), actual_avg_price) * abs(_safe_float(result_position.get("positionAmt"), 0.0)),
            "leverage": opened.get("leverage"),
        }
        if isinstance(extra, dict):
            result.update(extra)
        return result

    event_type_for_risk = str(setup.get("event_type", "")).upper()
    drift_limit = MAX_SQUEEZE_ENTRY_DRIFT_PCT if _is_liquidation_squeeze_event(event_type_for_risk) else MAX_ENTRY_DRIFT_PCT
    try:
        # Execution remains on BingX; this reference is the actual BingX market price.
        live_reference = _current_close_price(symbol)
        bingx_price_observed_ts = int(time.time() * 1000)
    except Exception as exc:
        unavailable_error = str(exc)
        record_action({
            "record_type": "PRE_ORDER_PRICE_UNAVAILABLE",
            "event_id": event_id, "symbol": symbol, "direction": direction,
            "reason": "BINGX_REFERENCE_FETCH_FAILED", "error": unavailable_error,
            "ts": int(time.time() * 1000),
        })
        return {"status": "PRE_ORDER_PRICE_UNAVAILABLE", "mode": EXECUTION_MODE, "order_id": None, "error": unavailable_error}

    live_reference_value = _safe_float(live_reference, 0.0)
    if live_reference_value <= 0:
        unavailable_error = f"BingX reference price unavailable or invalid: {live_reference!r}"
        record_action({
            "record_type": "PRE_ORDER_PRICE_UNAVAILABLE",
            "event_id": event_id, "symbol": symbol, "direction": direction,
            "reason": "BINGX_REFERENCE_PRICE_INVALID", "error": unavailable_error,
            "ts": int(time.time() * 1000),
        })
        return {
            "status": "PRE_ORDER_PRICE_UNAVAILABLE", "mode": EXECUTION_MODE,
            "order_id": None, "error": unavailable_error,
        }
    live_reference = live_reference_value

    execution_quality_guard = {}
    if CROSS_EXCHANGE_PRICE_GUARD_ENABLED and MARKET_DATA_SOURCE == "binance":
        try:
            binance_live_price = fetch_binance_price(symbol)
            binance_price_observed_ts = int(time.time() * 1000)
        except BinanceRateLimitError as exc:
            _set_binance_rate_limit_cooldown(exc)
            price_error = str(exc)
            record_action({
                "record_type": "CROSS_EXCHANGE_PRICE_UNAVAILABLE",
                "event_id": event_id, "symbol": symbol, "direction": direction,
                "reason": "BINANCE_RATE_LIMIT", "error": price_error,
                "bingx_price": _safe_float(live_reference, 0.0) or None,
                "bingx_price_observed_ts": bingx_price_observed_ts,
                "ts": int(time.time() * 1000),
            })
            return {
                "status": "CROSS_EXCHANGE_PRICE_UNAVAILABLE",
                "mode": EXECUTION_MODE,
                "order_id": None,
                "error": price_error,
            }
        except BinanceSymbolUnavailableError as exc:
            price_error = str(exc)
            record_action({
                "record_type": "CROSS_EXCHANGE_PRICE_UNAVAILABLE",
                "event_id": event_id, "symbol": symbol, "direction": direction,
                "reason": "BINANCE_SYMBOL_UNAVAILABLE", "error": price_error,
                "bingx_price": _safe_float(live_reference, 0.0) or None,
                "bingx_price_observed_ts": bingx_price_observed_ts,
                "ts": int(time.time() * 1000),
            })
            return {
                "status": "CROSS_EXCHANGE_PRICE_UNAVAILABLE",
                "mode": EXECUTION_MODE,
                "order_id": None,
                "error": price_error,
            }
        except Exception as exc:
            # Do not place a BingX order when the Binance execution-quality reference cannot be verified.
            price_error = str(exc)
            record_action({
                "record_type": "CROSS_EXCHANGE_PRICE_UNAVAILABLE",
                "event_id": event_id, "symbol": symbol, "direction": direction,
                "reason": "BINANCE_REFERENCE_FETCH_FAILED", "error": price_error,
                "bingx_price": _safe_float(live_reference, 0.0) or None,
                "bingx_price_observed_ts": bingx_price_observed_ts,
                "ts": int(time.time() * 1000),
            })
            return {
                "status": "CROSS_EXCHANGE_PRICE_UNAVAILABLE",
                "mode": EXECUTION_MODE,
                "order_id": None,
                "error": price_error,
            }
        try:
            bingx_reference_price = float(live_reference)
            binance_reference_price = float(binance_live_price)
        except (TypeError, ValueError, OverflowError):
            bingx_reference_price = float("nan")
            binance_reference_price = float("nan")
        if (
            not math.isfinite(bingx_reference_price)
            or not math.isfinite(binance_reference_price)
            or bingx_reference_price <= 0
            or binance_reference_price <= 0
        ):
            price_error = f"invalid BingX/Binance reference prices: bingx={live_reference}, binance={binance_live_price}"
            quality = {
                "binance_live_price": _safe_float(binance_live_price, 0.0) or None,
                "bingx_live_price": _safe_float(live_reference, 0.0) or None,
                "binance_price_observed_ts": binance_price_observed_ts,
                "bingx_price_observed_ts": bingx_price_observed_ts,
                "price_observation_skew_ms": abs(binance_price_observed_ts - bingx_price_observed_ts),
                "price_reference_symbol": symbol,
                "drift_denominator": "BINANCE_PRICE",
                "cross_exchange_drift_limit_pct": MAX_CROSS_EXCHANGE_DRIFT_PCT,
            }
            record_action({
                "record_type": "CROSS_EXCHANGE_PRICE_UNAVAILABLE",
                "event_id": event_id, "symbol": symbol, "direction": direction,
                "reason": "INVALID_REFERENCE_PRICE", "error": price_error,
                "execution_quality": quality, "ts": int(time.time() * 1000),
            })
            return {
                "status": "CROSS_EXCHANGE_PRICE_UNAVAILABLE",
                "mode": EXECUTION_MODE,
                "order_id": None,
                "error": price_error,
                "execution_quality": quality,
            }
        cross_exchange_drift_pct = abs(bingx_reference_price - binance_reference_price) / binance_reference_price * 100.0
        if not math.isfinite(cross_exchange_drift_pct):
            price_error = (
                "non-finite cross-exchange drift: "
                f"bingx={bingx_reference_price}, binance={binance_reference_price}"
            )
            record_action({
                "record_type": "CROSS_EXCHANGE_PRICE_UNAVAILABLE",
                "event_id": event_id, "symbol": symbol, "direction": direction,
                "reason": "NON_FINITE_CROSS_EXCHANGE_DRIFT", "error": price_error,
                "ts": int(time.time() * 1000),
            })
            return {
                "status": "CROSS_EXCHANGE_PRICE_UNAVAILABLE",
                "mode": EXECUTION_MODE, "order_id": None, "error": price_error,
            }
        execution_quality_guard = {
            "binance_live_price": float(binance_live_price),
            "bingx_live_price": float(live_reference),
            "cross_exchange_drift_pct": float(cross_exchange_drift_pct),
            "cross_exchange_drift_limit_pct": float(MAX_CROSS_EXCHANGE_DRIFT_PCT),
            "price_reference_symbol": symbol,
            "binance_price_source": "binance.fetch_price",
            "bingx_price_source": "bingx.current_close_price",
            "binance_price_observed_ts": binance_price_observed_ts,
            "bingx_price_observed_ts": bingx_price_observed_ts,
            "price_observation_skew_ms": abs(binance_price_observed_ts - bingx_price_observed_ts),
            "drift_denominator": "BINANCE_PRICE",
        }
        if MAX_CROSS_EXCHANGE_DRIFT_PCT > 0 and cross_exchange_drift_pct > MAX_CROSS_EXCHANGE_DRIFT_PCT:
            drift_error = f"Binance/BingX price drift={cross_exchange_drift_pct:.6f}% > limit={MAX_CROSS_EXCHANGE_DRIFT_PCT:.6f}%"
            record_action({
                "record_type": "CROSS_EXCHANGE_DRIFT_REJECTED",
                "event_id": event_id, "symbol": symbol, "direction": direction,
                "reason": "CROSS_EXCHANGE_DRIFT_EXCEEDED", "error": drift_error,
                "execution_quality": execution_quality_guard,
                "ts": int(time.time() * 1000),
            })
            return {
                "status": "CROSS_EXCHANGE_DRIFT_EXCEEDED",
                "mode": EXECUTION_MODE,
                "order_id": None,
                "error": drift_error,
                "execution_quality": execution_quality_guard,
            }

    # One selected policy governs both the pre-order observation and the actual fill.
    drift_metric = _entry_drift_metric_for_policy(setup.get("entry_trigger_policy"))
    pre_order_drift = drift_metric(_safe_float(setup.get("signal_price", price), price), live_reference, direction) if live_reference else None
    trigger_price = _safe_float((setup.get("trigger") or {}).get("trigger_price"), 0.0)
    trigger_live_drift = drift_metric(trigger_price, live_reference, direction) if trigger_price > 0 and live_reference else None
    effective_pre_drift = max(x for x in (pre_order_drift, trigger_live_drift) if x is not None) if (pre_order_drift is not None or trigger_live_drift is not None) else None
    if drift_limit > 0 and effective_pre_drift is not None and effective_pre_drift > drift_limit:
        return {
            "status": "PRE_ORDER_DRIFT_EXCEEDED",
            "mode": EXECUTION_MODE, "order_id": None,
            "error": f"pre_order_drift={effective_pre_drift:.6f} > limit={drift_limit:.6f}",
            "execution_quality": {"signal_to_pre_order_drift_pct": pre_order_drift, "trigger_to_pre_order_drift_pct": trigger_live_drift, "pre_order_price": live_reference, "drift_limit_pct": drift_limit},
        }

    # Optional final 4H Binance Futures Demand/Supply direction check. When
    # disabled, no production S/R snapshot or directional-zone evaluation is
    # performed here. BingX remains the execution venue.
    sr_result: dict[str, Any] | None = None
    sr_snapshot: dict[str, Any] | None = None
    if SR_4H_DIRECTIONAL_GATE_ENABLED:
        try:
            sr_snapshot = get_cached_sr_snapshot(symbol)
            sr_futures_price = get_futures_current_price(symbol, snapshot=sr_snapshot)
            sr_direction_result = evaluate_sr_directional_zone(
                sr_snapshot,
                current_price=float(sr_futures_price),
                direction=direction,
            )
        except SRSymbolUnavailableError as exc:
            record_action({
                "record_type": "SR_4H_DIRECTIONAL_GATE",
                "event_id": event_id, "symbol": symbol, "direction": direction,
                "event_type": event_type_for_risk,
                "decision": "BLOCKED", "reason": "SR_SYMBOL_UNAVAILABLE",
                "error": str(exc), "ts": int(time.time() * 1000),
            })
            return {"status": "SR_SYMBOL_UNAVAILABLE", "mode": EXECUTION_MODE, "order_id": None, "position": {}, "error": str(exc)}
        except Exception as exc:
            record_action({
                "record_type": "SR_4H_DIRECTIONAL_GATE",
                "event_id": event_id, "symbol": symbol, "direction": direction,
                "event_type": event_type_for_risk,
                "decision": "BLOCKED", "reason": "SR_4H_DATA_UNAVAILABLE",
                "error": str(exc), "ts": int(time.time() * 1000),
            })
            log.warning("[SR_4H] %s %s blocked: 4H Futures S/R or current Futures price unavailable: %s", direction, symbol, exc)
            return {"status": "SR_DATA_UNAVAILABLE", "mode": EXECUTION_MODE, "order_id": None, "position": {}, "error": str(exc)}

        setup["sr_4h_directional_context"] = sr_direction_result
        record_action({
            "record_type": "SR_4H_DIRECTIONAL_GATE",
            "event_id": event_id, "symbol": symbol, "direction": direction,
            "event_type": event_type_for_risk,
            "decision": "BLOCKED" if sr_direction_result.get("reject") else "ALLOWED",
            "reason": sr_direction_result.get("reject_reason"),
            "sr_4h": sr_direction_result,
            "ts": int(time.time() * 1000),
        })
        if sr_direction_result.get("reject"):
            log.info(
                "[SR_4H] %s %s entry rejected: reason=%s zone=%s allowed=%s distance_pct=%s max_pct=%.4f",
                direction, symbol, sr_direction_result.get("reject_reason"),
                sr_direction_result.get("zone_type"), sr_direction_result.get("allowed_direction"),
                sr_direction_result.get("distance_pct"), SR_DIRECTIONAL_MAX_DISTANCE_PCT,
            )
            return {
                "status": "SR_4H_DIRECTIONAL_REJECTED", "mode": EXECUTION_MODE,
                "order_id": None, "position": {},
                "error": str(sr_direction_result.get("reject_reason") or "SR_4H_DIRECTIONAL_REJECTED"),
                "sr_4h": sr_direction_result,
            }
        log.info(
            "[SR_4H] %s %s allowed: %s zone distance=%.4f%% (limit %.4f%%)",
            direction, symbol, sr_direction_result.get("zone_type"),
            float(sr_direction_result.get("distance_pct", 0.0)), SR_DIRECTIONAL_MAX_DISTANCE_PCT,
        )

    # TP1-room check. It reuses the 4H snapshot when available; otherwise it
    # fetches the same cached Futures snapshot without using another timeframe.
    supply_guard_enabled = _vst_short_supply_guard_enabled(direction, setup)
    sr_room_enabled = AJAY_SR_ROOM_ENABLED and AJAY_SR_ROOM_MODE != "off"
    if sr_room_enabled or supply_guard_enabled:
        # Required production mode fails closed on missing S/R data; shadow or
        # explicitly optional mode can continue without room geometry.
        try:
            if sr_snapshot is None:
                sr_snapshot = get_cached_sr_snapshot(symbol)
        except SRSymbolUnavailableError as exc:
            record_action({
                "event_id": event_id, "symbol": symbol, "direction": direction,
                "event_type": event_type_for_risk,
                "execution_status": "SR_SYMBOL_UNAVAILABLE",
                "error": str(exc),
                "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
            })
            if supply_guard_enabled or (AJAY_SR_REQUIRE_DATA and AJAY_SR_ROOM_MODE == "enforce"):
                return {"status": "SR_SYMBOL_UNAVAILABLE", "mode": EXECUTION_MODE, "order_id": None, "position": {}, "error": str(exc)}
            log.warning("[SR_ROOM] %s %s S/R symbol unavailable; continuing without S/R geometry: %s", direction, symbol, exc)
            sr_snapshot = None
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            record_action({
                "event_id": event_id, "symbol": symbol, "direction": direction,
                "event_type": event_type_for_risk,
                "execution_status": "SR_DATA_UNAVAILABLE",
                "error": str(exc),
                "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
            })
            if supply_guard_enabled or (AJAY_SR_REQUIRE_DATA and AJAY_SR_ROOM_MODE == "enforce"):
                return {"status": "SR_DATA_UNAVAILABLE", "mode": EXECUTION_MODE, "order_id": None, "position": {}, "error": str(exc)}
            log.warning("[SR_ROOM] %s %s S/R data unavailable; continuing without S/R geometry: %s", direction, symbol, exc)
            sr_snapshot = None

        if supply_guard_enabled:
            try:
                _validate_vst_supply_snapshot(sr_snapshot)
            except ValueError:
                return dict(status="SR_DATA_UNAVAILABLE", mode=EXECUTION_MODE, order_id=None,
                            position={}, error="VST_SUPPLY_SNAPSHOT_INVALID")
        if sr_snapshot is not None:
            try:
                sr_setup = dict(setup)
                sr_setup["entry_reference"] = float(live_reference)
                risk_pct_for_sr = float(setup.get("risk_pct", 0) or 0)
                if risk_pct_for_sr <= 0:
                    raise ValueError("invalid planned risk_pct for SR room")
                if direction == "LONG":
                    sr_setup["invalidation_price"] = float(live_reference) * (1.0 - risk_pct_for_sr / 100.0)
                else:
                    sr_setup["invalidation_price"] = float(live_reference) * (1.0 + risk_pct_for_sr / 100.0)
                sl_pct_preview, preview_tp_levels = build_tp_levels(
                    sr_setup, direction, event_type=event_type_for_risk
                )
                tp_rrs = tuple(
                    float(level.get("pnl_pct", 0) or 0) / max(float(sl_pct_preview), 1e-12)
                    for level in preview_tp_levels
                )
                if len(tp_rrs) < 2 or any(rr <= 0 for rr in tp_rrs):
                    raise ValueError("invalid two-TP ladder for SR room")
                sr_result = evaluate_sr_room(
                    sr_snapshot,
                    entry_price=float(live_reference),
                    direction=direction,
                    risk_pct=risk_pct_for_sr,
                    target_rrs=tuple(float(rr) for rr in tp_rrs),
                )
                setup["sr_context"] = sr_result
                if sr_result.get("supporting_zone_confirmation"):
                    log.info("[SR_ROOM] %s %s supportive directional-zone confirmation: %s", direction, symbol, sr_result.get("directional_zone_alignment"))
                if sr_room_enabled and sr_result.get("reject") and AJAY_SR_ROOM_MODE == "enforce":
                    return {
                        "status": "SR_ROOM_REJECTED",
                        "mode": EXECUTION_MODE,
                        "order_id": None,
                        "position": {},
                        "error": str(sr_result.get("reject_reason") or "SR_ROOM_REJECTED"),
                        "sr_room": sr_result,
                    }
                if _vst_short_supply_guard(direction, setup, sr_result):
                    log.info("[VST_SHORT_1H_SUPPLY_GUARD] %s SHORT rejected distance=%.6fR",
                             symbol, sr_result["supporting_zone_distance_r"])
                    return dict(status="SR_ROOM_REJECTED", mode=EXECUTION_MODE, order_id=None,
                                position={}, error="VST_SHORT_1H_SUPPLY_1_TO_3R", sr_room=sr_result)
                if sr_room_enabled and sr_result.get("reject") and AJAY_SR_ROOM_MODE == "shadow":
                    record_action({
                        "event_id": event_id, "symbol": symbol, "direction": direction,
                        "event_type": event_type_for_risk,
                        "execution_status": "SR_ROOM_SHADOW_FLAGGED",
                        "sr_room": sr_result,
                        "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                    })
                    log.info("[SR_ROOM_SHADOW] %s %s rejected geometry=%s but NOT blocked", direction, symbol, sr_result.get("room_status"))
                elif sr_room_enabled and AJAY_SR_ROOM_MODE == "shadow":
                    record_action({
                        "event_id": event_id, "symbol": symbol, "direction": direction,
                        "event_type": event_type_for_risk, "execution_status": "SR_ROOM_CHECKED",
                        "sr_room": sr_result, "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                    })
            except Exception as exc:
                record_action({
                    "event_id": event_id, "symbol": symbol, "direction": direction,
                    "event_type": event_type_for_risk, "execution_status": "SR_EVALUATION_FAILED",
                    "error": str(exc), "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                })
                log.exception("[SR_ROOM] %s %s S/R evaluation failed; market entry blocked: %s", direction, symbol, exc)
                return {
                    "status": "SR_EVALUATION_FAILED",
                    "mode": EXECUTION_MODE,
                    "order_id": None,
                    "position": {},
                    "error": str(exc),
                }

    # Revalidate the closed 15M trigger at the actual MARKET submission boundary.
    # The candidate-level check in main() happens before BingX/Binance price fetches;
    # those network calls can consume the remaining freshness allowance.
    trigger_meta = setup.get("trigger") if isinstance(setup.get("trigger"), dict) else {}
    final_trigger_status, final_trigger_age_min = _trigger_freshness_status(
        trigger_meta,
        now_ms=int(time.time() * 1000),
        max_delay_min=MAX_TRIGGER_TO_ORDER_DELAY_MIN,
        required=REQUIRE_TRIGGER,
    )
    if final_trigger_status:
        trigger_close_ts = _safe_float(trigger_meta.get("trigger_bar_close_ts"), 0.0) or None
        log.info(
            "[EXECUTION] %s %s blocked at MARKET boundary: %s age=%s limit=%.2fm close_ts=%s.",
            direction, symbol, final_trigger_status,
            f"{final_trigger_age_min:.3f}m" if final_trigger_age_min is not None else "unknown",
            MAX_TRIGGER_TO_ORDER_DELAY_MIN, trigger_close_ts,
        )
        return {
            "status": final_trigger_status,
            "mode": EXECUTION_MODE,
            "order_id": None,
            "error": "15M trigger is stale or its close timestamp is unverifiable at MARKET submission",
            "trigger_age_min": final_trigger_age_min,
            "trigger_bar_close_ts": trigger_close_ts,
            "trigger_freshness_limit_min": MAX_TRIGGER_TO_ORDER_DELAY_MIN,
        }

    tp_preflight: dict[str, Any] | None = None
    if REQUIRE_MULTI_TP:
        preflight_setup = dict(setup)
        risk_pct_preflight = _safe_float(preflight_setup.get("risk_pct"), 0.0)
        if live_reference <= 0 or risk_pct_preflight <= 0:
            return {"status": "TP_PREFLIGHT_REJECTED", "mode": EXECUTION_MODE, "order_id": None,
                    "error": "invalid_live_reference_or_risk_for_two_tp_preflight"}
        preflight_setup["entry_reference"] = float(live_reference)
        preflight_setup["invalidation_price"] = (
            live_reference * (1.0 - risk_pct_preflight / 100.0) if direction == "LONG"
            else live_reference * (1.0 + risk_pct_preflight / 100.0)
        )
        try:
            preflight_sl_pct, preflight_tp_levels = build_tp_levels(
                preflight_setup, direction, event_type=str(setup.get("event_type") or ""),
            )
            tp_preflight = preflight_market_entry(
                symbol, direction, preflight_tp_levels, preflight_sl_pct,
                min_effective_weighted_rr=MIN_EFFECTIVE_WEIGHTED_RR,
                sizing_price=float(live_reference),
            )
        except Exception as exc:
            tp_preflight = {"status": "rejected", "error": f"preflight_exception:{type(exc).__name__}:{exc}"}
        if not isinstance(tp_preflight, dict) or tp_preflight.get("status") != "ok":
            record_action({
                "record_type": "TP_PREFLIGHT", "event_id": event_id, "symbol": to_bx_symbol(symbol),
                "direction": direction, "require_multi_tp": True,
                "preflight": tp_preflight, "ts": int(time.time() * 1000),
            })
            return {"status": "TP_PREFLIGHT_REJECTED", "mode": EXECUTION_MODE, "order_id": None,
                    "error": str((tp_preflight or {}).get("error") or "two_tp_preflight_failed"),
                    "tp_preflight": tp_preflight}
        record_action({
            "record_type": "TP_PREFLIGHT", "event_id": event_id, "symbol": to_bx_symbol(symbol),
            "direction": direction, "require_multi_tp": True,
            "preflight": tp_preflight, "ts": int(time.time() * 1000),
        })

    if event_type_for_risk in ze.SIDES:
        issue = ze.validate(event_type_for_risk, direction, setup.get("zone_origin"),
                            live_reference, sr_snapshot, _latest_15m_close()) if _zone_enabled() else "ZONE_DISABLED"
        if issue:
            return dict(status="SR_ROOM_REJECTED", mode=EXECUTION_MODE, order_id=None,
                        position={}, error=issue, sr_room=sr_result)
    log.info("[EXECUTION] Opening market position after all pre-order gates: %s %s at ref price %.8g...", direction, symbol, live_reference)
    supply_final_rejection = {}

    def _final_entry_guard():
        # This callback is invoked before the initial/retry MARKET request and at
        # the actual HTTP submission boundary. Re-evaluate only opted-in 1H VST
        # SHORT, without touching any existing-position close/protection path.
        trigger_status = _trigger_freshness_status(
            trigger_meta, max_delay_min=MAX_TRIGGER_TO_ORDER_DELAY_MIN, required=REQUIRE_TRIGGER,
        )[0]
        if trigger_status or not supply_guard_enabled:
            return trigger_status
        supply_final_rejection.clear()
        try:
            snapshot = get_cached_sr_snapshot(symbol)
            # Read a fresh BingX ticker AFTER the snapshot; validation below
            # checks a possible new 4H boundary elapsed during the price read.
            reference = finite_number(_current_close_price(symbol))
            if reference is None or reference <= 0:
                raise ValueError("final BingX reference unavailable")
            room = _vst_supply_room_at_price(snapshot, setup, direction, event_type_for_risk, reference)
            setup["supply_guard_pre_submit"] = room
            if _vst_short_supply_guard(direction, setup, room):
                supply_final_rejection.update(status="SR_ROOM_REJECTED", mode=EXECUTION_MODE, order_id=None,
                                              position={}, error="VST_SHORT_1H_SUPPLY_1_TO_3R", sr_room=room)
                log.info("[VST_SHORT_1H_SUPPLY_GUARD] %s SHORT final boundary rejected at %.6fR",
                         symbol, room["supporting_zone_distance_r"])
                return "VST_SHORT_1H_SUPPLY_1_TO_3R"
        except Exception as exc:
            supply_final_rejection.update(status="SR_DATA_UNAVAILABLE", mode=EXECUTION_MODE, order_id=None,
                                          position={}, error="VST_SUPPLY_FINAL_DATA_UNAVAILABLE")
            log.warning("[VST_SHORT_1H_SUPPLY_GUARD] %s final boundary data unavailable: %s", symbol, type(exc).__name__)
            return "VST_SUPPLY_FINAL_DATA_UNAVAILABLE"
        # Data reads may consume the trigger's remaining freshness window.
        return _trigger_freshness_status(
            trigger_meta, max_delay_min=MAX_TRIGGER_TO_ORDER_DELAY_MIN, required=REQUIRE_TRIGGER,
        )[0]

    token = entry_guard.set(_final_entry_guard)
    try:
        if tp_preflight is not None:
            opened = open_market(
                symbol, direction, price, trade_id,
                pre_entry_position_absent=pre_entry_position_absent,
                preflight_result=tp_preflight,
            )
        elif pre_entry_position_absent:
            opened = open_market(
                symbol, direction, price, trade_id,
                pre_entry_position_absent=True,
            )
        else:
            # Preserve the legacy isolated helper interface when strict mode is
            # disabled; production workflow always enables the preflight above.
            opened = open_market(symbol, direction, price, trade_id)
    except Exception as exc:
        return {"status": "OPEN_EXCEPTION", "mode": EXECUTION_MODE, "order_id": None, "error": str(exc)}

    finally:
        entry_guard.reset(token)

    if isinstance(opened, dict) and opened.get("local_trigger_status"):
        if supply_final_rejection and opened["local_trigger_status"] in {
                "VST_SHORT_1H_SUPPLY_1_TO_3R", "VST_SUPPLY_FINAL_DATA_UNAVAILABLE"}:
            return supply_final_rejection
        return {"status": opened["local_trigger_status"], "mode": EXECUTION_MODE, "order_id": None,
                "trigger_age_min": _trigger_age_min(trigger_meta), "error": opened["error"]}
    if not isinstance(opened, dict):
        return {"status": "OPEN_INVALID_RESPONSE", "mode": EXECUTION_MODE, "order_id": None, "raw": repr(opened)}

    open_status = str(opened.get("status", "")).lower()
    if open_status not in {"opened", "success", "ok"}:
        nested_response = opened.get("response") if isinstance(opened.get("response"), dict) else {}
        exchange_code = opened.get("code")
        if exchange_code is None:
            exchange_code = nested_response.get("code")
        error_text = opened.get("error") or opened.get("msg") or nested_response.get("msg") or open_status
        if open_status == "unknown" and opened.get("entry_order_resolution_required", True) and not opened.get("retry_exhausted"):
            try:
                quarantine_id = queue_entry_order_resolution_pending(
                    symbol, direction, str(error_text), source_event_id=event_id,
                    order_id=opened.get("order_id"),
                    client_order_id=opened.get("client_order_id") or opened.get("clientOrderId"),
                    order_status=opened.get("order_status"),
                    position_snapshot=opened.get("entry_position_snapshot"),
                )
                record_action({
                    "record_type": "ENTRY_ORDER_RESOLUTION_PENDING", "event_id": event_id,
                    "symbol": symbol, "direction": direction, "order_id": opened.get("order_id"),
                    "client_order_id": opened.get("client_order_id") or opened.get("clientOrderId"),
                    "order_status": opened.get("order_status"),
                    "quarantine_id": quarantine_id, "error": str(error_text),
                    "ts": int(time.time() * 1000),
                })
                try:
                    send_tg(
                        f"🚨 <b>Unresolved BingX MARKET entry</b>\n"
                        f"Symbol: <code>{html.escape(str(symbol), quote=False)}</code> | Side: <code>{html.escape(str(direction), quote=False)}</code>\n"
                        f"Order: <code>{html.escape(str(opened.get('order_id') or 'unknown'), quote=False)}</code>\n"
                        f"Client ID: <code>{html.escape(str(opened.get('client_order_id') or opened.get('clientOrderId') or 'unknown'), quote=False)}</code>\n"
                        "The symbol-side is quarantined. Verify the exchange order before releasing it."
                    )
                except Exception as notify_exc:
                    log.error("[EXECUTION] Could not notify unresolved entry-order quarantine %s: %s", quarantine_id, notify_exc)
            except Exception as quarantine_exc:
                _ENTRY_EXECUTION_SAFETY_LATCH_REASON = (
                    f"Unresolved entry-order quarantine could not be persisted for {symbol} {direction}: {quarantine_exc}"
                )
                log.critical(
                    "[EXECUTION] FAILED TO PERSIST unresolved entry-order quarantine for %s %s; all further entries in this process are blocked: %s",
                    symbol, direction, quarantine_exc,
                )
        return {
            "status": "EXISTING_POSITION" if open_status == "existing_position" else "OPEN_FAILED",
            "mode": EXECUTION_MODE,
            "order_id": opened.get("order_id"),
            "open_result": opened,
            "error": error_text,
            "bingx_code": exchange_code,
        }

    order_id = opened.get("order_id")

    def _rollback_unprotected_entry(status: str, *, position: dict | None = None, error: str | None = None) -> dict:
        """Fail-safe: after an accepted market entry, never abandon an unknown/unprotected position."""
        global _ENTRY_EXECUTION_SAFETY_LATCH_REASON
        rollback = emergency_close_position(
            symbol, direction,
            qty=finite_number(position.get("positionAmt")) if isinstance(position, dict) else None,
            reason_token=f"ENTRYFAIL:{trade_id}:{status}",
            require_live_position=True,
        )
        rolled_back = str(rollback.get("status", "")).lower() == "closed"
        result = {
            # The entry order was accepted. Retire this event whether the close
            # is verified or unresolved; reusing it could duplicate a late fill.
            "status": "opened_rolled_back" if rolled_back else "opened_rollback_unconfirmed",
            "entry_failure_status": status,
            "mode": EXECUTION_MODE,
            "order_id": order_id,
            "open_result": opened,
            "position": position or {},
            "error": error,
            "emergency_close": rollback,
            "rolled_back": rolled_back,
            "rollback_state_unknown": not rolled_back,
        }
        if rolled_back:
            result["position"] = {**(position or {}), "positionAmt": 0.0}
        result["protection_cleanup"] = _finalize_rollback_protection_cleanup(symbol, direction, event_id, rollback)
        if not rolled_back:
            try:
                quarantine_id = queue_entry_order_resolution_pending(
                    symbol, direction,
                    f"entry rollback is not confirmed: {status}; {rollback.get('error') or rollback.get('status')}",
                    source_event_id=event_id,
                    order_id=order_id,
                    client_order_id=opened.get("client_order_id") or opened.get("clientOrderId"),
                    order_status=opened.get("order_status"),
                    position_snapshot=position if isinstance(position, dict) else None,
                )
                record_action({
                    "record_type": "ENTRY_ROLLBACK_UNCONFIRMED",
                    "event_id": event_id, "symbol": symbol, "direction": direction,
                    "order_id": order_id,
                    "client_order_id": opened.get("client_order_id") or opened.get("clientOrderId"),
                    "order_status": opened.get("order_status"),
                    "quarantine_id": quarantine_id,
                    "entry_failure_status": status,
                    "rollback": rollback,
                    "ts": int(time.time() * 1000),
                })
                try:
                    send_tg(
                        f"🚨 <b>Entry rollback not confirmed</b>\n"
                        f"Symbol: <code>{html.escape(str(symbol), quote=False)}</code> | Side: <code>{html.escape(str(direction), quote=False)}</code>\n"
                        f"Order: <code>{html.escape(str(order_id or 'unknown'), quote=False)}</code>\n"
                        f"Client ID: <code>{html.escape(str(opened.get('client_order_id') or opened.get('clientOrderId') or 'unknown'), quote=False)}</code>\n"
                        "The symbol-side is quarantined until the order and position are reconciled."
                    )
                except Exception as notify_exc:
                    log.error("[EXECUTION] Could not notify unresolved rollback quarantine %s: %s", quarantine_id, notify_exc)
            except Exception as quarantine_exc:
                _ENTRY_EXECUTION_SAFETY_LATCH_REASON = (
                    f"Unresolved entry rollback quarantine could not be persisted for {symbol} {direction}: {quarantine_exc}"
                )
                log.critical(
                    "[EXECUTION] FAILED TO PERSIST unresolved rollback quarantine for %s %s; all further entries in this process are blocked: %s",
                    symbol, direction, quarantine_exc,
                )
        return result

    try:
        position = wait_for_position_fill_directional(symbol=symbol, direction=direction, timeout_sec=15, poll_interval=0.5)
    except Exception as exc:
        return _rollback_unprotected_entry("POSITION_WAIT_FAILED", error=str(exc))

    if not isinstance(position, dict) or str(position.get("status", "")).lower() != "found":
        return _rollback_unprotected_entry(
            "POSITION_NOT_CONFIRMED",
            position=position if isinstance(position, dict) else {},
            error=str((position.get("error") or position.get("status")) if isinstance(position, dict) else "position not confirmed"),
        )

    try:
        actual_qty = abs(float(position.get("positionAmt", 0) or 0))
        actual_avg_price = float(position.get("avgPrice", 0) or position.get("entryPrice", 0) or 0)
    except (TypeError, ValueError):
        actual_qty = 0.0
        actual_avg_price = 0.0

    if not math.isfinite(actual_qty) or not math.isfinite(actual_avg_price) or actual_qty <= 0 or actual_avg_price <= 0:
        return _rollback_unprotected_entry(
            "POSITION_INVALID",
            position=position,
            error=f"invalid confirmed position qty={actual_qty} avgPrice={actual_avg_price}",
        )

    pre_order_price = _safe_float(opened.get("order_reference_price"), 0.0)
    execution_quality = calculate_execution_slippage(
        signal_price=price, actual_entry_price=actual_avg_price, direction=direction,
        pre_order_price=pre_order_price if pre_order_price > 0 else None,
    )
    execution_quality["signal_to_pre_order_drift_pct"] = pre_order_drift
    execution_quality["trigger_to_pre_order_drift_pct"] = trigger_live_drift
    execution_quality["pre_order_price"] = live_reference
    execution_quality.update(execution_quality_guard)
    fill_ts_ms = int(pd.Timestamp.utcnow().timestamp() * 1000)
    log.info(
        "[EXECUTION] Fill confirmed: %s %s at avgPrice=%.8g (Qty: %.8g, Slippage: %+.2f%%)",
        direction, symbol, actual_avg_price, actual_qty, execution_quality.get("slippage_pct") or 0.0
    )

    event_type_for_risk = str(setup.get("event_type", "")).upper()
    drift_limit = MAX_SQUEEZE_ENTRY_DRIFT_PCT if _is_liquidation_squeeze_event(event_type_for_risk) else MAX_ENTRY_DRIFT_PCT
    signal_price_for_risk = _safe_float(setup.get("signal_price", price), 0.0)
    fill_drift_pct = drift_metric(signal_price_for_risk, actual_avg_price, direction)
    execution_quality["signal_to_fill_distance_pct"] = fill_drift_pct
    if drift_limit > 0 and fill_drift_pct is not None and fill_drift_pct > drift_limit:
        rollback = emergency_close_position(symbol, direction, actual_qty, reason_token=f"DRIFTFAIL:{trade_id}", require_live_position=True)
        flattened = rollback.get("status") == "closed"
        log.error(
            "[EXECUTION] Entry drift exceeded for %s %s: %.2f%% > %.2f%%; emergency_close=%s",
            direction, symbol, fill_drift_pct, drift_limit, rollback.get("status"),
        )
        result_position = {**position, "positionAmt": 0.0} if flattened else {**position, "positionAmt": actual_qty}
        rollback_cleanup = _finalize_rollback_protection_cleanup(symbol, direction, event_id, rollback)
        return _postfill_rollback_outcome(
            "ENTRY_DRIFT_EXCEEDED", rollback, rollback_cleanup,
            f"signal_to_fill_distance_pct={fill_drift_pct:.6f} > limit={drift_limit:.6f}",
            setup_used=setup,
        )

    try:
        setup_for_fill = dict(setup)
        setup_for_fill["contract_metadata"] = opened.get("contract_metadata") or (opened.get("tp_preflight") or {}).get("contract_metadata")
        setup_for_fill["tp_preflight"] = opened.get("tp_preflight")
        setup_for_fill["entry_reference"] = actual_avg_price
        setup_for_fill["signal_price"] = float(price)
        setup_for_fill["pre_order_reference_price"] = pre_order_price if pre_order_price > 0 else None
        planned_risk_pct = float(setup.get("risk_pct", 0) or 0)

        if not pd.notna(planned_risk_pct) or planned_risk_pct <= 0:
            raise ValueError("invalid planned risk_pct")

        ev_type = str(setup.get("event_type", "")).upper()
        is_squeeze = _is_squeeze_event(ev_type)
        target_rr = SQUEEZE_TP_RR[-1] if is_squeeze else NORMAL_TP_RR[-1]
        planned_weighted_rr = SQUEEZE_PLANNED_WEIGHTED_RR if is_squeeze else NORMAL_PLANNED_WEIGHTED_RR

        if direction == "LONG":
            invalidation = actual_avg_price * (1.0 - planned_risk_pct / 100.0)
            target = actual_avg_price * (1.0 + target_rr * planned_risk_pct / 100.0)
        else:
            invalidation = actual_avg_price * (1.0 + planned_risk_pct / 100.0)
            target = actual_avg_price * (1.0 - target_rr * planned_risk_pct / 100.0)

        setup_for_fill["invalidation_price"] = invalidation
        setup_for_fill["target_price"] = target
        setup_for_fill["target_rr"] = target_rr
        setup_for_fill["planned_weighted_rr"] = planned_weighted_rr
        setup_for_fill["realized_rr"] = None

    except (TypeError, ValueError) as exc:
        rollback = emergency_close_position(symbol, direction, actual_qty, reason_token=f"SETUPFAIL:{trade_id}", require_live_position=True)
        rollback_cleanup = _finalize_rollback_protection_cleanup(symbol, direction, event_id, rollback)
        rolled_back = str(rollback.get("status", "")).lower() == "closed"
        return _postfill_rollback_outcome(
            "PROTECTION_SETUP_INVALID", rollback, rollback_cleanup, str(exc),
            setup_used=setup,
        )

    try:
        sl_pct, tp_levels = build_tp_levels(setup_for_fill, direction, event_type=ev_type)

        # The pre-order SR check protects the decision to submit the market order.
        # Re-evaluate once on the confirmed average fill so a materially different
        # fill price cannot make TP1 unreachable. The TP ladder itself is never
        # mutated by this S/R check.
        # This uses the already-fetched closed-4H snapshot, so it adds no network call.
        if (
            AJAY_SR_ROOM_MODE == "enforce"
            and sr_snapshot is not None
            and sr_result is not None
        ):
            actual_tp_rrs = tuple(
                float(level.get("pnl_pct", 0) or 0) / max(float(sl_pct), 1e-12)
                for level in tp_levels
            )
            if len(actual_tp_rrs) < 2 or any(rr <= 0 for rr in actual_tp_rrs):
                raise ValueError("invalid actual-fill two-TP ladder for SR recheck")
            post_fill_sr = evaluate_sr_room(
                sr_snapshot,
                entry_price=float(actual_avg_price),
                direction=direction,
                risk_pct=float(sl_pct),
                target_rrs=actual_tp_rrs,
            )
            if event_type_for_risk in ze.SIDES:
                issue = ze.validate(event_type_for_risk, direction, setup.get("zone_origin"),
                                    actual_avg_price, sr_snapshot, _latest_15m_close())
                if issue:
                    post_fill_sr.update(reject=True, reject_reason=issue)
            sr_result = post_fill_sr
            setup_for_fill["sr_context"] = post_fill_sr
            if post_fill_sr.get("reject"):
                rollback = emergency_close_position(
                    symbol, direction, actual_qty, reason_token=f"SRPOSTFAIL:{trade_id}",
                    require_live_position=True,
                )
                flattened = str(rollback.get("status", "")).lower() == "closed"
                rollback_cleanup = _finalize_rollback_protection_cleanup(symbol, direction, event_id, rollback)
                return _postfill_rollback_outcome(
                    "SR_ROOM_POST_FILL_REJECTED", rollback, rollback_cleanup,
                    str(post_fill_sr.get("reject_reason") or "SR_ROOM_POST_FILL_REJECTED"),
                    setup_used=setup_for_fill, extra={"sr_room": post_fill_sr},
                )

        # Opposing zones after TP1 do not alter the target ladder. The entry gate
        # only rejects when TP1 itself is blocked; post-TP1 zones are recorded for
        # research/management context without changing the planned targets.
    except Exception as exc:
        rollback = emergency_close_position(symbol, direction, actual_qty, reason_token=f"TPSETUPFAIL:{trade_id}", require_live_position=True)
        rollback_cleanup = _finalize_rollback_protection_cleanup(symbol, direction, event_id, rollback)
        rolled_back = str(rollback.get("status", "")).lower() == "closed"
        return _postfill_rollback_outcome(
            "PROTECTION_SETUP_INVALID", rollback, rollback_cleanup, str(exc),
            setup_used=setup_for_fill if isinstance(setup_for_fill, dict) else setup,
        )

    protection = install_protection(
        symbol=symbol,
        direction=direction,
        position={**position, "positionAmt": actual_qty, "avgPrice": actual_avg_price},
        setup=setup_for_fill,
        sl_pct=sl_pct,
        tp_levels=tp_levels,
        trade_id=trade_id,
        require_two_tp=REQUIRE_MULTI_TP,
    )

    if protection.get("effective_tp_levels"):
        setup_for_fill["effective_tp_levels"] = protection["effective_tp_levels"]
    setup_for_fill["tp_mode"] = protection.get("tp_mode", "two_tp")
    if protection.get("effective_weighted_rr") is not None:
        setup_for_fill["effective_weighted_rr"] = protection["effective_weighted_rr"]

    protection_status = str(protection.get("status", "")).upper()
    if protection_status == "POSITION_CLOSED_UNATTRIBUTED":
        # The position is flat on two reads, but the immediate TP order fills do
        # not explain the full reduction. Preserve the close as unattributed and
        # let tracker reconciliation resolve it; never issue another MARKET close.
        record_action({
            "record_type": "POST_FILL_POSITION_CLOSED_UNATTRIBUTED",
            "event_id": event_id,
            "symbol": to_bx_symbol(symbol),
            "direction": direction,
            "entry_qty": actual_qty,
            "tp_orders": protection.get("tp_orders", []),
            "protection_audit": protection.get("protection_audit"),
            "emergency_close_attempted": False,
            "ts": int(time.time() * 1000),
        })
        return {
            "status": "opened_protection_check_required",
            "mode": EXECUTION_MODE,
            "order_id": order_id,
            "open_result": opened,
            "position": {**position, "positionAmt": actual_qty, "avgPrice": actual_avg_price},
            "protection": protection,
            "sl_pct": sl_pct,
            "tp_levels": tp_levels,
            "execution_quality": execution_quality,
            "setup_used_for_protection": setup_for_fill,
            "fill_ts_ms": fill_ts_ms,
            "notional_usdt": actual_avg_price * actual_qty,
            "leverage": opened.get("leverage"),
            "planned_risk_usdt": (actual_avg_price * actual_qty) * planned_risk_pct / 100.0,
        }

    if protection_status == "CLOSED_BY_IMMEDIATE_TP":
        # The exchange confirmed the position is flat on two independent reads.
        # Keep the original fill quantity and executed TP identities in the
        # returned result so the normal journal/tracker path can reconcile the
        # completed lifecycle; never send an emergency close against a flat side.
        record_action({
            "record_type": "POST_FILL_POSITION_CLOSED_BY_IMMEDIATE_TP",
            "event_id": event_id,
            "symbol": to_bx_symbol(symbol),
            "direction": direction,
            "entry_qty": actual_qty,
            "tp_orders": protection.get("tp_orders", []),
            "protection_audit": protection.get("protection_audit"),
            "emergency_close_attempted": False,
            "ts": int(time.time() * 1000),
        })
        return {
            "status": "opened_protection_check_required",
            "mode": EXECUTION_MODE,
            "order_id": order_id,
            "open_result": opened,
            "position": {**position, "positionAmt": actual_qty, "avgPrice": actual_avg_price},
            "protection": protection,
            "sl_pct": sl_pct,
            "tp_levels": tp_levels,
            "execution_quality": execution_quality,
            "setup_used_for_protection": setup_for_fill,
            "fill_ts_ms": fill_ts_ms,
            "notional_usdt": actual_avg_price * actual_qty,
            "leverage": opened.get("leverage"),
            "planned_risk_usdt": (actual_avg_price * actual_qty) * planned_risk_pct / 100.0,
        }

    if REQUIRE_MULTI_TP:
        effective_levels = protection.get("effective_tp_levels") if isinstance(protection.get("effective_tp_levels"), list) else []
        effective_rr = _safe_float(protection.get("effective_weighted_rr"), 0.0)
        rr_floor = MIN_EFFECTIVE_WEIGHTED_RR
        two_tp_valid = (
            protection_status == "PROTECTED"
            and str(protection.get("tp_mode") or "").lower() == "two_tp"
            and len(effective_levels) == 2
            and effective_rr > 0
            and (rr_floor <= 0 or effective_rr + 0.01 >= rr_floor)
        )
        if not two_tp_valid:
            if isinstance(protection.get("emergency_close"), dict) and str(
                protection["emergency_close"].get("status", "")
            ).lower() != "protected":
                # A prior resize-recovery attempt may already have submitted a
                # MARKET close or may have an unresolved exchange outcome. Reuse
                # that exact result; never issue a second close with a new
                # clientOrderId while the first outcome is not terminally known.
                rollback = protection["emergency_close"]
            else:
                # ensure_directional_protection installs/verifies the full-size
                # SL before TP placement. If the strict two-leg post-fill invariant
                # fails, flatten the confirmed fill rather than downgrade to 1 TP.
                # A prior "protected" result means no close was submitted, so this
                # is a distinct policy rollback for the failed two-TP invariant.
                rollback = emergency_close_position(
                    symbol, direction, actual_qty,
                    reason_token=f"TWO TP POSTFILL:{trade_id}", require_live_position=True,
                )
            rollback_cleanup = _finalize_rollback_protection_cleanup(symbol, direction, event_id, rollback)
            return _postfill_rollback_outcome(
                "TWO_TP_POST_FILL_GUARD", rollback, rollback_cleanup,
                f"two_tp_invariant_failed:status={protection_status},mode={protection.get('tp_mode')},legs={len(effective_levels)},effective_rr={effective_rr},floor={rr_floor}",
                setup_used=setup_for_fill,
                extra={"protection": protection, "tp_preflight": tp_preflight},
            )
    record_action({
        "record_type": "PROTECTION_INSTALL_RESULT",
        "event_id": event_id,
        "symbol": to_bx_symbol(symbol), "direction": direction,
        "position_qty": actual_qty, "entry_price": actual_avg_price,
        "protection_status": protection_status, "protection_error": protection.get("error"),
        "rolled_back": bool(protection.get("rolled_back")),
        "protection_audit": protection.get("protection_audit"),
        "sl_result": protection.get("sl_result"),
        "tp_results": protection.get("tp_orders") if isinstance(protection.get("tp_orders"), list) else None,
        "ts": int(time.time() * 1000),
    })
    if protection_status not in {"PROTECTED", "SL_ONLY"} and not protection.get("rolled_back"):
        if isinstance(protection.get("emergency_close"), dict):
            # The protection installer has already attempted a rollback. Do not
            # submit a second market close just because the first response was
            # inconclusive; the next reconciliation checks actual position state.
            rollback = protection["emergency_close"]
            protection["rollback_reason"] = protection.get("rollback_reason") or "protection_installer_rollback_already_attempted"
        else:
            rollback = emergency_close_position(symbol, direction, actual_qty, reason_token=f"PROTECTIONFAIL:{trade_id}", require_live_position=True)
            protection["emergency_close"] = rollback
            protection["rollback_reason"] = "post_entry_protection_not_verified"
        protection["rolled_back"] = str(rollback.get("status", "")).lower() == "closed"

    if protection.get("rolled_back"):
        final_status, position, protection = _handle_rollback_followup(
            symbol=symbol, direction=direction, event_id=event_id, trade_id=trade_id,
            last_known_position=position, protection=protection, setup=setup_for_fill,
            sl_pct=sl_pct, tp_levels=tp_levels, last_known_qty=actual_qty,
            last_known_avg_price=actual_avg_price,
        )
    elif protection_status not in {"PROTECTED", "SL_ONLY"} and isinstance(protection.get("emergency_close"), dict):
        # The emergency close was attempted but did not verify a flat position.
        # Keep the still-live position visible in tracker state and never fall
        # through to the summary with final_status undefined.
        final_status = "opened_protection_failed"
        protection["rollback_protection_cleanup"] = _finalize_rollback_protection_cleanup(
            symbol, direction, event_id, protection.get("emergency_close")
        )
    elif protection_status == "PROTECTED":
        final_status = "opened_protected"
    elif protection_status == "SL_ONLY":
        final_status = "opened_protection_check_required"
    else:
        final_status = "opened_protection_failed"

    effective_tp_count = len(protection.get("effective_tp_levels", [])) if isinstance(protection, dict) else 0
    log.info("[EXECUTION] Protection installed for %s %s: Status=%s, SL=%.2f%%, TPs=%d legs", direction, symbol, final_status, sl_pct, effective_tp_count)

    return {
        "status": final_status,
        "mode": EXECUTION_MODE,
        "order_id": order_id,
        "open_result": opened,
        "position": {**position, "positionAmt": _safe_float(position.get("positionAmt"), actual_qty), "avgPrice": _safe_float(position.get("avgPrice", actual_avg_price), actual_avg_price)},
        "protection": protection,
        "sl_pct": sl_pct,
        "tp_levels": tp_levels,
        "execution_quality": execution_quality,
        "setup_used_for_protection": setup_for_fill,
        "fill_ts_ms": fill_ts_ms,
        "notional_usdt": actual_avg_price * actual_qty,
        "leverage": opened.get("leverage"),
        "planned_risk_usdt": (actual_avg_price * actual_qty) * planned_risk_pct / 100.0,
    }


def _candidate_is_newer(candidate: dict[str, Any], existing: dict[str, Any]) -> bool:
    """Prefer the newest same-direction event; score breaks exact timestamp ties."""
    candidate_ts = int(candidate.get("event", {}).get("timestamps", {}).get("detected_at_ts", 0) or 0)
    existing_ts = int(existing.get("event", {}).get("timestamps", {}).get("detected_at_ts", 0) or 0)
    return (candidate_ts, float(candidate.get("score", 0.0))) > (existing_ts, float(existing.get("score", 0.0)))


def _trigger_age_min(trigger_meta: dict[str, Any] | None, now_ms: int | None = None) -> float | None:
    """Return trigger age from the actual closed 15M bar, never observation time."""
    meta = trigger_meta if isinstance(trigger_meta, dict) else {}
    trigger_bar_ts = _safe_float(meta.get("trigger_bar_close_ts"), 0.0)
    if trigger_bar_ts <= 0:
        return None
    current_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    # Preserve negative ages: a future close timestamp is invalid data, not a
    # fresh trigger. The status helper rejects it explicitly below.
    return (current_ms - trigger_bar_ts) / 60_000.0


def _trigger_freshness_status(
    trigger_meta: dict[str, Any] | None,
    now_ms: int | None = None,
    max_delay_min: float | None = None,
    required: bool = True,
) -> tuple[str | None, float | None]:
    """Fail closed when a required trigger has no verifiable close time or is stale."""
    if not required:
        return None, None
    age = _trigger_age_min(trigger_meta, now_ms)
    if age is None:
        return "TRIGGER_TIMESTAMP_UNKNOWN", None
    if age < -1.0:
        return "TRIGGER_TIMESTAMP_IN_FUTURE", age
    # Small negative values (<= 1 minute) can result from exchange/runner clock
    # skew. Clamp only after explicitly rejecting implausible future timestamps.
    age = max(0.0, age)
    limit = MAX_TRIGGER_TO_ORDER_DELAY_MIN if max_delay_min is None else float(max_delay_min)
    if finite_number(limit) is None or limit < 0:
        return "TRIGGER_LIMIT_INVALID", age
    if age > limit:
        return "TRIGGER_STALE", age
    return None, age


def _divergence_shadow_execution_allowed(
    *, execution_enabled: bool, is_divergence: bool, shadow_only: bool,
    trigger_freshness_status: str | None,
) -> bool:
    """Shadow entries must obey the same trigger-freshness gate as live entries."""
    return bool(execution_enabled and is_divergence and shadow_only and not trigger_freshness_status)


def _trend_filter_enforce_reject(snapshot: dict[str, Any] | None, mode: str) -> bool:
    """Return whether Trend Filter may block the current candidate evaluation."""
    return str(mode or "off").lower() == "enforce" and (not isinstance(snapshot, dict) or snapshot.get("trend_decision") != "ALIGNED")


def _guard_4h_snapshot(symbol, direction, event_type, decision_ts, scan_cache, cache):
    """Use only the causal 4H classification. Full 1H/BTC veto and shadow are off."""
    try:
        if symbol not in cache:
            bars = scan_cache.get((symbol, "4h"))
            if bars is None:
                bars = _fetch_market_klines_scan(symbol, "4h", int(os.environ.get("KLINE_LIMIT_4H", "400")))
            cache[symbol] = pd.DataFrame(bars)
        cache[symbol], _ = _ensure_trend_history(
            symbol=symbol, timeframe="4h", frame=cache[symbol],
            decision_ts=decision_ts, min_bars=TREND_FILTER_MIN_4H_BARS)
        result = evaluate_trend_filter(
            symbol=symbol, direction=direction, event_type=event_type,
            df_1h=pd.DataFrame(), df_4h=cache[symbol], btc_1h_df=pd.DataFrame(),
            decision_ts_ms=decision_ts, min_bars_4h=TREND_FILTER_MIN_4H_BARS,
            persistence_lookback_4h=TREND_FILTER_PERSISTENCE_LOOKBACK_4H,
            slope_lookback_4h=TREND_FILTER_SLOPE_LOOKBACK_4H, mode="off")
        return {"mode": "4h_guard", "decision_ts": decision_ts,
                **{k: v for k, v in result.items() if k.startswith("trend_4h")}}
    except Exception as exc:
        log.warning("[4H_GUARD] %s unavailable: %s", symbol, exc)
        return {"mode": "4h_guard", "trend_4h": "UNKNOWN", "decision_ts": decision_ts}


def _trend_4h_mismatch_block_reason(direction: str, snapshot: dict[str, Any] | None) -> str | None:
    """Narrow 4H guard: mismatch and unknown fail closed; transition remains allowed."""
    if not isinstance(snapshot, dict):
        return "TREND_4H_UNKNOWN"
    trend_4h = str(snapshot.get("trend_4h") or "UNKNOWN").upper()
    if trend_4h not in {"BULL", "BEAR", "TRANSITION"}:
        return "TREND_4H_UNKNOWN"
    expected = "BULL" if str(direction).upper() == "LONG" else "BEAR"
    if trend_4h in {"BULL", "BEAR"} and trend_4h != expected:
        return "TREND_4H_DIRECTION_MISMATCH"
    return None


def _reconciliation_blocks_new_entries(reconciliation_result: Any) -> bool:
    """Fail closed unless reconciliation explicitly confirms full completion."""
    return not (
        isinstance(reconciliation_result, dict)
        and reconciliation_result.get("complete") is True
        and str(reconciliation_result.get("status", "")).lower() == "complete"
        and not reconciliation_result.get("issues")
    )


def _zone_enabled():
    return (ZONE_ENTRIES_ENABLED and EXECUTION_MODE in VST_EXECUTION_MODES
            and MARKET_DATA_SOURCE == "binance" and REQUIRE_TRIGGER and REQUIRE_MULTI_TP
            and AJAY_SR_ROOM_ENABLED and AJAY_SR_ROOM_MODE == "enforce" and AJAY_SR_REQUIRE_DATA)


def _scan_zone_event(symbol, now_ms, seen, *, shared_history=True):
    expected = _latest_15m_close()
    if not 0 <= now_ms - expected <= MAX_TRIGGER_TO_ORDER_DELAY_MIN * 60000:
        return None
    try:
        limit = int(os.environ.get("KLINE_LIMIT_15M", "250")) if shared_history else 21
        rows = _fresh_trigger_rows(symbol, limit)
        event, reason = ze.detect(symbol, rows, expected, get_cached_sr_snapshot)
        if not event:
            log.info("[ZONE_4H] %s rejected: %s", symbol, reason)
            return None
        event["event_fact"].update(market_data_source=MARKET_DATA_SOURCE, execution_exchange="BingX")
        eid = event["event_id"]
        if eid not in seen:
            if not emit_event(event):
                return None
            seen.add(eid)
        log.info("[ZONE_4H] %s %s event=%s", symbol, event["event_type"], eid)
        return event
    except Exception as exc:
        log.warning("[ZONE_4H] %s rejected: %s: %s", symbol, type(exc).__name__, exc)
        return None


def main() -> None:
    global _KLINE_CACHE_ACTIVE
    _KLINE_REQUEST_CACHE.clear()
    _KLINE_CACHE_ACTIVE = False
    try:
        journal_archive = _ensure_action_journal_safe()
        if journal_archive is not None:
            log.info("[ACTION_JOURNAL] Startup rotation completed: %s", journal_archive)
    except Exception as exc:
        # Refuse to touch exchange state if journal rotation failed; otherwise
        # a large log could become unpushable and the diagnostic history unsafe.
        log.critical("[ACTION_JOURNAL] Startup rotation failed; aborting cycle before exchange work: %s", exc, exc_info=True)
        return

    log.info("========== [ENGINE] CYCLE START: version=%s | %s UTC | Mode: %s | Exec: %s ==========", APP_VERSION, pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S"), EXECUTION_MODE, EXECUTION_ENABLED)

    config_ok, config_reason = _validate_execution_config()
    if not config_ok:
        log.critical("[ENGINE] EXECUTION PREFLIGHT FAILED: %s", config_reason)
        return

    _begin_kline_request_cache_cycle()
    reconciliation_state_unknown = False
    cycle_position_rows: list[dict] | None = None

    if EXECUTION_ENABLED:
        try:
            log.info("[TRACKER] Checking active trades lifecycle & TP execution...")
            update_active_trades()
        except ActiveTradeStateError as exc:
            log.critical("[TRACKER] Active position state is not trustworthy; aborting cycle before scanning entries: %s", exc)
            return
        except Exception as exc:
            log.error("[TRACKER] Update error: %s", exc)

        try:
            log.info("[RECONCILIATION] Reconciling open positions and protection...")
            reconciliation_result = reconcile_all_open_positions()
            snapshot_result = reconciliation_result.get("positions_snapshot") if isinstance(reconciliation_result, dict) else None
            cycle_position_rows = list(snapshot_result) if isinstance(snapshot_result, list) else []
            reconciliation_state_unknown = _reconciliation_blocks_new_entries(reconciliation_result)
            if reconciliation_state_unknown:
                log.critical(
                    "[RECONCILIATION] Protection reconciliation is not complete (status=%s); NEW ENTRIES BLOCKED for this cycle.",
                    reconciliation_result.get("status") if isinstance(reconciliation_result, dict) else "missing_result",
                )
        except ActiveTradeStateError as exc:
            log.critical("[RECONCILIATION] Active position state is not trustworthy; aborting cycle before scanning entries: %s", exc)
            return
        except Exception as exc:
            cycle_position_rows = []
            reconciliation_state_unknown = True
            log.critical("[RECONCILIATION] Error; NEW ENTRIES BLOCKED for this cycle: %s", exc, exc_info=True)

    stats = {
        "coinalyze_rows": 0,
        "coinalyze_complete": False,
        "coinalyze_new_entries_frozen": False,
        "liquidity_candidates": 0,
        "contract_candidates": 0,
        "candidates_scanned": 0,
        "divergence_events": 0,
        "squeeze_events": 0,
        "events_total": 0,
        "fresh_events": 0,
        "fresh_long": 0,
        "fresh_short": 0,
        "fresh_divergence": 0,
        "fresh_squeeze": 0,
        "rejected_age": 0,
        "rejected_btc": 0,
        "rejected_funding": 0,
        "rejected_trigger": 0,
        "rejected_cvd": 0,
        "trigger_passed": 0,
        "trigger_no_window": 0,
        "trigger_breakout_failed": 0,
        "trigger_volume_failed": 0,
        "trigger_data_failed": 0,
        "trigger_direction_failed": 0,
        "rejected_disabled_event_type": 0,
        "rejected_score": 0,
        "rejected_short_score": 0,
        "rejected_entry_quality": 0,
        "rejected_weak_engine": 0,
        "rejected_short_oi": 0,
        "rejected_cvd_liq": 0,
        "rejected_recent_loss": 0,
        "rejected_risk_too_wide": 0,
        "rejected_single_tp": 0,
        "entry_quality_shadow_flags": 0,
        "rejected_entry_drift": 0,
        "rejected_trigger_stale": 0,
        "rejected_portfolio_cap": 0,
        "rejected_hot_oi": 0,
        "rejected_symbol_quarantine": 0,
        "rejected_bingx_contract": 0,
        "rejected_binance_contract": 0,
        "conflict_rejected": 0,
        "valid_signals": 0,
        "execution_attempts": 0,
        "trades": 0,
        "scan_errors": 0,
        "scan_errors_by_stage": {},
        "cached_events": 0,
        "timeframe_scanned_symbols_1h": 0,
        "timeframe_scanned_symbols_4h": 0,
        "telegram_pending_retries": 0,
        "telegram_pending_retry_success": 0,
        "by_timeframe": {},
        "trend_shadow_candidates": 0,
        "trend_shadow_aligned": 0,
        "trend_shadow_rejected": 0,
        "trend_shadow_unknown": 0,
        "trend_shadow_persistent": 0,
        "trend_shadow_by_event_type": {},
    }

    btc_regime_df = None
    try:
        log.info("[ENGINE_STAGE] BTC regime fetch START (1h, limit=10)...")
        stage_started = time.monotonic()
        btc_klines = _fresh_btc_rows()
        log.info("[ENGINE_STAGE] BTC regime fetch END in %.2fs; rows=%d.", time.monotonic() - stage_started, len(btc_klines or []))
        if btc_klines:
            btc_regime_df = pd.DataFrame(btc_klines)
            last_c = float(btc_regime_df["close"].iloc[-1])
            prev_1h = float(btc_regime_df["close"].iloc[-2])
            prev_4h = float(btc_regime_df["close"].iloc[-5])
            if not all(math.isfinite(value) for value in (last_c, prev_1h, prev_4h)):
                log.warning("[BTC_REGIME] Invalid/non-finite close values; regime snapshot unavailable.")
            elif last_c <= 0 or prev_1h <= 0 or prev_4h <= 0:
                log.warning("[BTC_REGIME] Non-positive close values; regime snapshot unavailable.")
            else:
                chg_1h = ((last_c - prev_1h) / prev_1h) * 100.0
                chg_4h = ((last_c - prev_4h) / prev_4h) * 100.0
                log.info("[BTC_REGIME] BTC: %.1f | 1H: %+.2f%% | 4H: %+.2f%% | Filter: OK", last_c, chg_1h, chg_4h)
    except Exception as exc:
        log.error("[BTC_REGIME] Fetch error: %s", exc)

    btc_regime_snapshot = _btc_regime_snapshot(btc_regime_df)
    stats["btc_regime_available"] = bool(btc_regime_snapshot.get("btc_available"))

    rows: list[Any] = []
    coinalyze_complete = False
    try:
        log.info("[ENGINE_STAGE] Coinalyze fetch START...")
        stage_started = time.monotonic()
        rows = fetch_data()
        coinalyze_complete = True
        log.info("[ENGINE_STAGE] Coinalyze fetch END in %.2fs; rows=%d.", time.monotonic() - stage_started, len(rows))
        log.info("[COINALYZE] Ingested %d rows from Coinalyze.", len(rows))
    except CoinalyzeIncompleteDataError as exc:
        rows = list(exc.rows)
        _record_scan_error(stats, "coinalyze_fetch_incomplete")
        log.error(
            "[COINALYZE] Incomplete derivatives universe: retaining %d partial rows for state/history, but freezing NEW ENTRIES: %s",
            len(rows), exc,
        )
    except Exception as exc:
        _record_scan_error(stats, "coinalyze_fetch")
        log.error("[COINALYZE] Scrape error: %s", exc)

    stats["coinalyze_complete"] = coinalyze_complete
    stats["coinalyze_rows"] = len(rows)

    # Maintain persistent paper-trade lifecycle for divergence shadow setups.
    # This never opens exchange positions and is intentionally independent of
    # real active-trade state. Market-price snapshots are used between cycles.
    if DIVERGENCE_SHADOW_ONLY:
        try:
            shadow_prices = {str(r.symbol).upper(): float(r.price) for r in rows if getattr(r, "price", None) and float(r.price) > 0}
            shadow_updates = update_divergence_shadow_state(DIVERGENCE_SHADOW_STATE, shadow_prices, now_ms=int(pd.Timestamp.utcnow().timestamp() * 1000))
            stats["divergence_shadow_active"] = shadow_updates.get("active", 0)
            stats["divergence_shadow_closed"] = shadow_updates.get("closed", 0)
        except Exception as exc:
            _record_scan_error(stats, "shadow_state_update")
            log.warning("[SHADOW] Divergence shadow state update failed: %s", exc)

    # Audit fix B2: persist OI snapshots per 1h bucket so Price-vs-OI swing
    # divergence becomes computable once enough history has accumulated.
    try:
        stats["oi_snapshots_recorded"] = _record_oi_snapshots(rows, int(pd.Timestamp.utcnow().timestamp() * 1000))
    except Exception as exc:
        log.error("[OI_HISTORY] Snapshot record error: %s", exc)

    try:
        stats["funding_snapshots_recorded"] = _record_funding_snapshots(rows, int(pd.Timestamp.utcnow().timestamp() * 1000))
    except Exception as exc:
        log.error("[FUNDING_HISTORY] Snapshot record error: %s", exc)

    bingx_contract_catalog_fresh = False
    try:
        contracts = refresh_contracts()
        bingx_contract_catalog_fresh = True
        log.info("[BINGX] Refreshed %d active perpetual contracts.", len(contracts))
    except Exception as exc:
        _record_scan_error(stats, "bingx_contract_refresh")
        log.error("[BINGX] Contracts refresh error: %s; NEW ENTRIES BLOCKED for this cycle.", exc)

    now_ms = int(pd.Timestamp.utcnow().timestamp() * 1000)
    current_open_positions: dict[tuple[str, str], bool] = {}
    current_positions: dict[tuple[str, str], dict] = {}
    position_state_unknown = bool(reconciliation_state_unknown)
    try:
        position_rows = list(cycle_position_rows) if isinstance(cycle_position_rows, list) else get_positions()
        # If the account snapshot is empty while trusted local lifecycle state
        # still records live exposure, do not interpret it as a flat account.
        local_active = _load_active_trades()
        local_live = [(str(trade.get("symbol") or ""), str(trade.get("direction") or "").upper(), event_id)
                      for event_id, trade in local_active.items()
                      if _local_trade_conflicts_with_empty_position_snapshot(trade)]
        if not position_rows and local_live:
            if cycle_position_rows is None:
                for retry_index, delay in enumerate((0.5, 1.5), start=1):
                    time.sleep(delay)
                    retry_rows = get_positions(close_connection=True)
                    if retry_rows:
                        position_rows = retry_rows
                        log.warning("[BINGX] Empty account position snapshot recovered on fresh-connection retry %d.", retry_index)
                        break
            if not position_rows:
                position_state_unknown = True
                log.critical(
                    "[BINGX] Account position snapshot remains empty despite %d locally active trade(s); NEW ENTRIES BLOCKED.",
                    len(local_live),
                )
        for position in position_rows:
            bx_sym = str(position.get("symbol", "")).upper()
            side = str(position.get("positionSide", position.get("positionAmt", ""))).upper()
            try:
                amt = float(position.get("positionAmt", 0) or 0)
            except Exception:
                amt = 0.0

            if amt != 0:
                want_dir = side if side in {"LONG", "SHORT"} else ("LONG" if amt > 0 else "SHORT")
                key = (bx_sym, want_dir)
                current_open_positions[key] = True
                current_positions[key] = position
    except Exception as exc:
        position_state_unknown = True
        log.error("[BINGX] Failed to pre-fetch positions for deduplication; NEW ENTRIES BLOCKED: %s", exc)

    recent_entry_ts = _load_recent_successful_entries(
        TRADES, now_ms, max(SYMBOL_ENTRY_COOLDOWN_MIN, SQUEEZE_SYMBOL_ENTRY_COOLDOWN_MIN)
    )
    symbol_quarantines = _load_symbol_quarantines(
        TRADES, now_ms, SYMBOL_MAX_CONSECUTIVE_LOSSES, SYMBOL_QUARANTINE_MIN
    )
    recent_symbol_losses = _load_recent_symbol_losses(TRADES)

    telegram_sent_event_ids, journaled_cache_candidate_ids = _load_action_journal_index()
    telegram_attempted_this_cycle = send_pending_open_trade_notifications(
        current_positions=current_positions,
        successful_ids=telegram_sent_event_ids,
    )
    stats["telegram_pending_retries"] = len(telegram_attempted_this_cycle)
    stats["telegram_pending_retry_success"] = sum(1 for eid in telegram_attempted_this_cycle if eid in telegram_sent_event_ids)

    candidates: List[Any] = []
    if not coinalyze_complete:
        stats["coinalyze_new_entries_frozen"] = True
        _record_candidate_decision(
            candidate_id=f"CAND_UNIVERSE_FREEZE_{int(now_ms)}", event_id=None, symbol="<ALL>",
            direction="", event_type="CONTRACT_UNIVERSE", timeframe="", stage="CONTRACT_UNIVERSE",
            decision="FROZEN", reason="COINALYZE_CONTEXT_INCOMPLETE", evaluation_ts=now_ms,
            returned_rows=len(rows), new_entries_frozen=True,
        )
        log.warning(
            "[UNIVERSE] Coinalyze context is incomplete; NEW ENTRIES are frozen for this cycle. "
            "Existing-position reconciliation/protection already ran before the derivatives fetch."
        )
    for r in _coinalyze_rows_for_new_entries(rows, coinalyze_complete):
        universe_symbol = str(getattr(r, "symbol", "<unknown>"))
        universe_id = _candidate_identifier(None, universe_symbol, "CONTRACT_UNIVERSE", "", now_ms, now_ms)
        universe_features = _journal_safe(r)

        def reject_universe(reason: str, **details: Any) -> None:
            _record_candidate_decision(
                candidate_id=universe_id, event_id=None, symbol=universe_symbol, direction="",
                event_type="CONTRACT_UNIVERSE", timeframe="", stage="CONTRACT_UNIVERSE",
                decision="REJECTED", reason=reason, evaluation_ts=now_ms,
                raw_market_features=universe_features, **details,
            )

        try:
            if getattr(r, "price", None) is None or _safe_float(getattr(r, "price", None), 0.0) <= 0:
                stats["rejected_liquidity"] = stats.get("rejected_liquidity", 0) + 1
                reject_universe("PRICE_MISSING_OR_NON_POSITIVE", price=getattr(r, "price", None))
                continue
            if getattr(r, "volume24", None) is None or _safe_float(getattr(r, "volume24", None), 0.0) < MIN_VOL:
                stats["rejected_liquidity"] = stats.get("rejected_liquidity", 0) + 1
                reject_universe("VOLUME24_MISSING_OR_BELOW_MINIMUM", volume24=getattr(r, "volume24", None), minimum_volume24=MIN_VOL)
                continue
            if getattr(r, "oi", None) is None or _safe_float(getattr(r, "oi", None), 0.0) < MIN_OI:
                stats["rejected_liquidity"] = stats.get("rejected_liquidity", 0) + 1
                reject_universe("OPEN_INTEREST_MISSING_OR_BELOW_MINIMUM", open_interest=getattr(r, "oi", None), minimum_open_interest=MIN_OI)
                continue

            stats["liquidity_candidates"] += 1
            if not bingx_contract_catalog_fresh:
                stats["rejected_bingx_contract"] += 1
                reject_universe("BINGX_CONTRACT_CATALOG_STALE")
                continue
            if not bingx_contract_exists(r.symbol):
                stats["rejected_bingx_contract"] += 1
                reject_universe("BINGX_CONTRACT_UNAVAILABLE")
                continue
            if MARKET_DATA_SOURCE == "binance":
                try:
                    if not binance_contract_exists(r.symbol):
                        stats["rejected_binance_contract"] += 1
                        reject_universe("BINANCE_CONTRACT_UNAVAILABLE")
                        continue
                except BinanceRateLimitError as exc:
                    _set_binance_rate_limit_cooldown(exc)
                    _record_scan_error(stats, "candidate_binance_exchangeinfo_rate_limit")
                    reject_universe("BINANCE_EXCHANGEINFO_RATE_LIMIT", error=str(exc), remaining_symbols_not_checked=True)
                    log.error("[BINANCE] exchangeInfo rate limit reached while building candidate universe; stopping candidate build: %s", exc)
                    break
                except BinanceSymbolUnavailableError as exc:
                    stats["rejected_binance_contract"] += 1
                    reject_universe("BINANCE_SYMBOL_UNAVAILABLE", error=str(exc))
                    continue

            stats["contract_candidates"] += 1
            candidates.append(r)
            _record_candidate_decision(
                candidate_id=universe_id, event_id=None, symbol=universe_symbol, direction="",
                event_type="CONTRACT_UNIVERSE", timeframe="", stage="CONTRACT_UNIVERSE",
                decision="PASSED", evaluation_ts=now_ms, raw_market_features=universe_features,
            )
        except Exception as exc:
            _record_scan_error(stats, "candidate_build_exception")
            reject_universe("CANDIDATE_BUILD_EXCEPTION", error=str(exc))
            log.warning("[UNIVERSE] Candidate build error for %s: %s", universe_symbol, exc)
            continue

    if MAX_CANDIDATES > 0 and len(candidates) > MAX_CANDIDATES:
        for omitted in candidates[MAX_CANDIDATES:]:
            omitted_symbol = str(getattr(omitted, "symbol", "<unknown>"))
            omitted_id = _candidate_identifier(None, omitted_symbol, "CONTRACT_UNIVERSE", "", now_ms, now_ms)
            _record_candidate_decision(
                candidate_id=omitted_id, event_id=None, symbol=omitted_symbol, direction="",
                event_type="CONTRACT_UNIVERSE", timeframe="", stage="CANDIDATE_CAP",
                decision="REJECTED", reason="MAX_CANDIDATES_CAP", evaluation_ts=now_ms,
                max_candidates=MAX_CANDIDATES, raw_market_features=_journal_safe(omitted),
            )
        candidates = candidates[:MAX_CANDIDATES]

    stats["candidates_scanned"] = len(candidates)
    log.info("[UNIVERSE] %d liquidity candidates ($%.0fM Vol, $%.0fM OI) -> %d scanned via %s / executed on BingX.", stats["liquidity_candidates"], MIN_VOL/1e6, MIN_OI/1e6, len(candidates), MARKET_DATA_SOURCE.upper())

    seen_events = load_ids(EVENTS)
    executed_event_ids = load_successful_trade_ids(TRADES)
    terminal_event_ids = load_terminal_event_ids(TRADES)
    pre_order_drift_fail_counts = load_pre_order_drift_failure_counts(TRADES, terminal_event_ids)
    cross_exchange_drift_fail_counts = load_cross_exchange_drift_failure_counts(TRADES, terminal_event_ids)
    # Load retry history whenever any mandatory or optional S/R gate can
    # reject an event because its required market data is unavailable.
    sr_data_fail_counts = (
        load_sr_data_failure_counts(TRADES, terminal_event_ids)
        if _should_load_sr_data_failure_counts()
        else {}
    )
    # Older state files may already contain an exhausted cross-exchange retry budget
    # without an EVENT_TERMINAL marker. Retire those events on restart so the next
    # scan cannot issue one more fresh MARKET-entry attempt for the same event.
    for exhausted_event_id, failure_count in cross_exchange_drift_fail_counts.items():
        if failure_count >= MAX_CROSS_EXCHANGE_DRIFT_REJECTIONS:
            terminal_event_ids.add(exhausted_event_id)
            executed_event_ids.add(exhausted_event_id)
    for exhausted_event_id, failure_count in sr_data_fail_counts.items():
        if failure_count >= MAX_SR_DATA_REJECTIONS:
            terminal_event_ids.add(exhausted_event_id)
            executed_event_ids.add(exhausted_event_id)
    best_opportunities_map: dict[tuple[str, str], dict] = {}

    scan_state = _load_timeframe_scan_state()
    event_cache = _load_cached_events(
        now_ms, terminal_event_ids,
        journaled_candidate_ids=journaled_cache_candidate_ids,
    )

    completed_1h = _completed_bucket(3_600_000, now_ms, BAR_CLOSE_GRACE_MIN)
    completed_4h = _completed_bucket(14_400_000, now_ms, BAR_CLOSE_GRACE_MIN)
    _scan_state_symbols = scan_state.get("symbols", {}) if isinstance(scan_state, dict) else {}
    log.info(
        "[SCAN_STATE] loaded symbols=%d completed_1h_bucket=%d completed_4h_bucket=%d grace_min=%.2f",
        len(_scan_state_symbols) if isinstance(_scan_state_symbols, dict) else 0,
        completed_1h, completed_4h, BAR_CLOSE_GRACE_MIN,
    )

    # Per-symbol watermarks preserve the existing event math while ensuring that a
    # symbol entering the liquidity universe late is scanned immediately for its
    # latest completed bar. Failures do not advance the watermark.
    scan_klines_cache: dict[tuple[str, str], list[dict]] = {}
    new_1h = _refresh_timeframe_events(
        candidates, "1h", int(os.environ.get("KLINE_LIMIT_1H", "250")),
        now_ms, seen_events, stats, scan_state, completed_1h, scan_klines_cache,
    )
    new_4h = _refresh_timeframe_events(
        candidates, "4h", int(os.environ.get("KLINE_LIMIT_4H", "250")),
        now_ms, seen_events, stats, scan_state, completed_4h, scan_klines_cache,
    )
    _scan_state_symbols = scan_state.get("symbols", {}) if isinstance(scan_state, dict) else {}
    log.info(
        "[SCAN_STATE] persisted symbols=%d scanned_1h=%d scanned_4h=%d cache_frames=%d",
        len(_scan_state_symbols) if isinstance(_scan_state_symbols, dict) else 0,
        int(_tf_stats(stats, "1h").get("scanned", 0)),
        int(_tf_stats(stats, "4h").get("scanned", 0)),
        len(scan_klines_cache),
    )
    # event_cache was rebuilt with durable journal rows taking precedence over
    # recalculated duplicates. Keep that canonical payload if the same event_id
    # is emitted again by a detector (including sub-ULP float differences).
    merged_event_cache = _merge_event_cache(event_cache, new_1h + new_4h, preserve_existing=True)
    event_cache = []
    for cached_event in merged_event_cache:
        if _event_is_fresh(cached_event, now_ms, _event_max_age_min(cached_event)):
            event_cache.append(cached_event)
            continue
        stale_symbol = str(cached_event.get("symbol") or "<unknown>")
        stale_type = str(cached_event.get("event_type") or "")
        stale_direction = str(cached_event.get("direction") or "")
        stale_times = cached_event.get("timestamps") if isinstance(cached_event.get("timestamps"), dict) else {}
        _record_candidate_decision(
            candidate_id=_candidate_identifier(cached_event.get("event_id"), stale_symbol, stale_type, stale_direction, stale_times.get("detected_at_ts"), now_ms),
            event_id=cached_event.get("event_id"), symbol=stale_symbol, direction=stale_direction,
            event_type=stale_type, timeframe=str(cached_event.get("timeframe") or ""),
            stage="EVENT_CACHE_FRESHNESS", decision="REJECTED",
            reason="EVENT_EXPIRED_BEFORE_CANDIDATE_EVALUATION", evaluation_ts=now_ms,
            detected_at_ts=stale_times.get("detected_at_ts"), max_age_min=_event_max_age_min(cached_event),
            raw_event=_journal_safe(cached_event),
        )
    _save_json_atomic(EVENT_CACHE, {"updated_ts": now_ms, "events": event_cache})
    _save_timeframe_scan_state(scan_state)

    stats["cached_events"] = len(event_cache)
    # These counters describe symbols actually scanned in THIS cycle, not symbols whose
    # persisted watermark already equals the current completed bucket.
    stats["timeframe_scanned_symbols_1h"] = int(_tf_stats(stats, "1h").get("scanned", 0))
    stats["timeframe_scanned_symbols_4h"] = int(_tf_stats(stats, "4h").get("scanned", 0))
    stats["fresh_events"] = 0
    stats["fresh_long"] = 0
    stats["fresh_short"] = 0
    stats["fresh_divergence"] = 0
    stats["fresh_squeeze"] = 0

    events_by_symbol: dict[str, list[dict]] = {}
    for ev in event_cache:
        events_by_symbol.setdefault(str(ev.get("symbol", "")), []).append(ev)

    # Fresh 1H ATR is fetched only after an event passes the cheap 15M trigger + score gate.
    risk_1h_cache: dict[str, pd.DataFrame] = {}
    htf_context_cache: dict[str, dict[str, Any]] = {}
    trend_1h_cache: dict[str, pd.DataFrame] = {}
    trend_4h_cache: dict[str, pd.DataFrame] = {}
    for r in candidates:
        symbol = str(r.symbol)
        # Journal rows never authorize a zone entry on their own. Recompute on fresh data.
        all_events = [e for e in events_by_symbol.get(symbol, []) if e.get("event_type") not in ze.SIDES]
        if _zone_enabled():
            zone_event = _scan_zone_event(symbol, int(time.time()*1000), seen_events, shared_history=bool(all_events))
            if zone_event:
                all_events.append(zone_event)
                stats["events_total"] += 1
                stats["zone_confirmations"] = stats.get("zone_confirmations", 0) + 1
        if not all_events:
            continue

        d15 = None
        d15_rate_limited = False
        for ev in sorted(all_events, key=lambda x: _safe_float((x.get("timestamps") if isinstance(x.get("timestamps"), dict) else {}).get("detected_at_ts"), 0.0), reverse=True):
            event_id = ev.get("event_id")
            event_type_name = str(ev.get("event_type", "")).upper()
            direction = str(ev.get("direction", "")).upper()
            tf = str(ev.get("timeframe", "1h")).lower()
            timestamps = ev.get("timestamps") if isinstance(ev.get("timestamps"), dict) else {}
            detected_candidate_ts = _safe_float(timestamps.get("detected_at_ts"), 0.0)
            candidate_id = _candidate_identifier(event_id, symbol, event_type_name, direction, detected_candidate_ts, now_ms)
            candidate_features = _journal_safe(_entry_context(r, ev, btc_regime_snapshot))
            candidate_market_features = _journal_safe(r)
            _record_candidate_decision(
                candidate_id=candidate_id, event_id=event_id, symbol=symbol,
                direction=direction, event_type=event_type_name, timeframe=tf,
                stage="SIGNAL_DISCOVERED", decision="SEEN", evaluation_ts=int(time.time() * 1000),
                detected_at_ts=int(detected_candidate_ts) if detected_candidate_ts > 0 else None,
                raw_event=_journal_safe(ev), raw_market_features=candidate_market_features,
                features=candidate_features,
            )

            def reject_candidate(stage: str, reason: str, **details: Any) -> None:
                _record_candidate_decision(
                    candidate_id=candidate_id, event_id=event_id, symbol=symbol,
                    direction=direction, event_type=event_type_name, timeframe=tf,
                    stage=stage, decision="REJECTED", reason=reason,
                    evaluation_ts=int(time.time() * 1000), features=candidate_features, **details,
                )

            if not event_id:
                reject_candidate("EVENT_LIFECYCLE", "MISSING_EVENT_ID", raw_event=_journal_safe(ev))
                continue
            event_id = str(event_id)
            if event_id in executed_event_ids:
                reject_candidate("EVENT_LIFECYCLE", "ALREADY_EXECUTED")
                continue
            if event_id in terminal_event_ids:
                reject_candidate("EVENT_LIFECYCLE", "TERMINAL_EVENT")
                continue

            if _event_type_is_disabled(event_type_name):
                tf_stats = _tf_stats(stats, tf)
                stats["rejected_disabled_event_type"] += 1
                tf_stats["rejected_disabled_event_type"] = int(tf_stats.get("rejected_disabled_event_type", 0) or 0) + 1
                reason = "EVENT_TYPE_DISABLED_BY_POLICY"
                log.info(
                    "[ENTRY_POLICY] %s %s (%s/%s) hard-rejected by DISABLED_EVENT_TYPES",
                    direction, symbol, tf, event_type_name,
                )
                reject_candidate(
                    "EVENT_TYPE_POLICY", reason,
                    disabled_event_type=event_type_name,
                    disabled_event_types=sorted(DISABLED_EVENT_TYPES),
                    enforcement="hard_denylist",
                )
                # This policy rejection is terminal for this signal. Persist the
                # marker so cached CRT_BEARISH candidates are not reconsidered on
                # every workflow cycle. This does not alter existing live positions.
                terminal_event_ids.add(event_id)
                executed_event_ids.add(event_id)
                record_trade({
                    "record_type": "EVENT_TERMINAL",
                    "event_id": event_id,
                    "symbol": symbol,
                    "direction": direction,
                    "event_type": event_type_name,
                    "reason": reason,
                    "policy": "DISABLED_EVENT_TYPES",
                    "candidate_id": candidate_id,
                    "ts": int(time.time() * 1000),
                })
                continue

            if _is_divergence_event(ev) and not ENABLE_DIVERGENCE_ENGINE:
                reject_candidate("ENGINE_ENABLED", "DIVERGENCE_ENGINE_DISABLED")
                continue
            if direction not in {"LONG", "SHORT"}:
                stats["trigger_direction_failed"] += 1
                reject_candidate("DIRECTION_VALIDATION", "INVALID_DIRECTION", observed_direction=direction)
                continue
            bx_symbol = to_bx_symbol(symbol)
            if bx_symbol and current_open_positions.get((bx_symbol, direction)):
                reject_candidate("POSITION_GUARD", "POSITION_ALREADY_OPEN", exchange_symbol=bx_symbol)
                continue
            tf_stats = _tf_stats(stats, tf)
            try:
                detected_at = int(timestamps.get("detected_at_ts", 0) or 0)
            except (TypeError, ValueError):
                stats["trigger_data_failed"] += 1
                reject_candidate("EVENT_FRESHNESS", "INVALID_DETECTED_AT_TIMESTAMP")
                continue
            if detected_at <= 0:
                stats["trigger_data_failed"] += 1
                reject_candidate("EVENT_FRESHNESS", "MISSING_DETECTED_AT_TIMESTAMP")
                continue
            evaluation_ms = int(time.time()*1000) if event_type_name in ze.SIDES else now_ms
            age = (evaluation_ms - detected_at) / 60_000.0
            event_max_age = _event_max_age_min(ev)
            if age < 0 or age > event_max_age:
                reject_candidate("EVENT_FRESHNESS", "EVENT_TOO_OLD_OR_FUTURE", age_min=age, max_age_min=event_max_age)
                continue
            # Never grant a new entry from a pre-fix cached/journaled setup.
            if (_needs_signal_revision(event_type_name)
                    and (ev.get("event_fact") or {}).get("signal_revision") != 1459):
                reject_candidate("EVENT_FRESHNESS", "LEGACY_SIGNAL_REQUIRES_RESCAN")
                continue
            # Divergence pivots are inherently confirmed only after `right` bars.
            # Freshness therefore applies to the post-confirmation lifetime, not
            # to pivot_2 itself. A 1H divergence with right=2 is about 120 minutes
            # old when confirmed; using a raw 45-minute pivot age would reject it.
            if ("REGULAR_" in str(ev.get("event_type", "")).upper() or "HIDDEN_" in str(ev.get("event_type", "")).upper()):
                valid_timing, formation_age, post_confirmation_age, confirmation_lag_min = _divergence_post_confirmation_age(ev, now_ms)
                max_post_confirm_age = DIVERGENCE_POST_CONFIRM_MAX_AGE_MIN
                if not valid_timing or post_confirmation_age > max_post_confirm_age:
                    stats["rejected_stale_formation"] = stats.get("rejected_stale_formation", 0) + 1
                    tf_stats = _tf_stats(stats, str(ev.get("timeframe", "1h")))
                    tf_stats["rejected_stale_formation"] = tf_stats.get("rejected_stale_formation", 0) + 1
                    reject_candidate("DIVERGENCE_TIMING", "POST_CONFIRMATION_AGE_INVALID_OR_STALE", valid_timing=valid_timing, formation_age_min=formation_age, post_confirmation_age_min=post_confirmation_age, max_post_confirmation_age_min=max_post_confirm_age)
                    continue
                ev.setdefault("event_fact", {})["confirmation_lag_min"] = round(confirmation_lag_min, 3)
                ev["event_fact"]["formation_age_min"] = round(formation_age, 3)
                ev["event_fact"]["post_confirmation_age_min"] = round(post_confirmation_age, 3)

            stats["fresh_events"] += 1
            tf_stats["fresh_events"] += 1
            stats["fresh_long"] += int(direction == "LONG")
            stats["fresh_short"] += int(direction == "SHORT")
            event_type = str(ev.get("event_type", "")).upper()
            is_squeeze = _is_squeeze_event(event_type)
            stats["fresh_squeeze"] += int(is_squeeze)
            is_divergence = _is_divergence_event(ev)
            stats["fresh_divergence"] += int(is_divergence)
            tf_stats["fresh_squeeze"] += int(is_squeeze)
            tf_stats["fresh_divergence"] += int(is_divergence)
            log.info("[SIGNALS] Fresh event: %s %s | TF: %s | Type: %s | Age: %.1fm", direction, symbol, tf, event_type, age)

            if not _is_btc_symbol(symbol):
                # BTC is a mandatory context gate for every new altcoin entry.
                # Missing/invalid BTC data fails closed; open-position management
                # has already completed earlier in main() and is unaffected.
                btc_ok, btc_reason = _btc_entry_check(btc_regime_df, direction)
                if not btc_ok:
                    stats["rejected_btc"] += 1
                    tf_stats["rejected_btc"] += 1
                    reject_candidate("BTC_CONTEXT", str(btc_reason or "BTC_CONTEXT_REJECTED"), btc_context=candidate_features)
                    continue

            funding_ok, funding_reason = check_funding_filter(
                r, direction, event_type=event_type
            )
            if not funding_ok:
                stats["rejected_funding"] += 1
                tf_stats["rejected_funding"] += 1
                log.info("[SIGNALS] %s %s (%s/%s) rejected by funding filter: %s", direction, symbol, tf, event_type, funding_reason)
                reject_candidate("FUNDING_FILTER", str(funding_reason or "FUNDING_REJECTED"), funding=_safe_float(getattr(r, "fr_oiw", None), float("nan")) if getattr(r, "fr_oiw", None) is not None else None, pfr_oiw=getattr(r, "pfr_oiw", None))
                continue

            if d15 is not None and (d15.empty or "close_time" not in d15 or
                    finite_number(d15["close_time"].iloc[-1]) != _latest_15m_close()):
                d15 = None
            if d15 is None:
                if d15_rate_limited:
                    stats["trigger_data_failed"] += 1
                    reject_candidate("MARKET_DATA_15M", "RATE_LIMIT_ALREADY_HIT_FOR_SYMBOL_CYCLE")
                    continue
                try:
                    k15 = _fresh_trigger_rows(symbol, int(os.environ.get("KLINE_LIMIT_15M", "250")))
                except (BinanceRateLimitError, BingXRateLimitError) as exc:
                    d15_rate_limited = True
                    stats["trigger_data_failed"] += 1
                    _record_scan_error(stats, "trigger_15m_rate_limit")
                    log.warning("[SIGNALS] 15M market-data rate limited for %s; suppressing further 15M requests for this symbol/cycle: %s", symbol, exc)
                    reject_candidate("MARKET_DATA_15M", "RATE_LIMIT", error=str(exc))
                    continue
                except BinanceSymbolUnavailableError as exc:
                    d15_rate_limited = True
                    stats["trigger_data_failed"] += 1
                    log.warning("[SIGNALS] 15M Binance symbol unavailable for %s; suppressing further 15M requests for this symbol/cycle: %s", symbol, exc)
                    reject_candidate("MARKET_DATA_15M", "BINANCE_SYMBOL_UNAVAILABLE", error=str(exc))
                    continue
                except Exception as exc:
                    stats["trigger_data_failed"] += 1
                    _record_scan_error(stats, "trigger_15m_fetch")
                    log.warning("[SIGNALS] 15M fetch error for %s: %s", symbol, exc)
                    reject_candidate("MARKET_DATA_15M", "FETCH_EXCEPTION", error=str(exc))
                    continue
                if len(k15) < 20:
                    stats["trigger_data_failed"] += 1
                    reject_candidate("MARKET_DATA_15M", "INSUFFICIENT_CANDLES", candle_count=len(k15), required_candles=20)
                    continue
                d15 = pd.DataFrame(k15)

            if not {"close_time", "close", "high", "low", "volume"}.issubset(d15.columns):
                stats["trigger_data_failed"] += 1
                reject_candidate("MARKET_DATA_15M", "REQUIRED_COLUMNS_MISSING", observed_columns=list(d15.columns), required_columns=["close_time", "close", "high", "low", "volume"])
                continue

            signal_price = _safe_float(ev.get("event_fact", {}).get("detection_close_price") or r.price, 0.0)
            if signal_price <= 0:
                _record_scan_error(stats, "signal_price_invalid")
                log.warning("[SIGNALS] Invalid signal price for %s %s (%s/%s): %.8f", direction, symbol, tf, event_type, signal_price)
                reject_candidate("SIGNAL_PRICE", "SIGNAL_PRICE_INVALID", signal_price=signal_price)
                continue

            # 1H divergences require a 4H directional context; hidden divergences
            # are especially strict because they are continuation setups.
            htf_context: dict[str, Any] = {}
            requires_div_context = ("REGULAR_" in event_type or "HIDDEN_" in event_type) and (tf == "4h" or REQUIRE_4H_CONTEXT_FOR_1H)
            requires_strategy_context = bool(ev.get("event_fact", {}).get("requires_htf_context")) and not requires_div_context
            defer_strategy_context_to_sr = requires_strategy_context and _defer_1h_reversal_to_4h_sr(ev)
            if defer_strategy_context_to_sr:
                ev.setdefault("event_fact", {})["strategy_htf_context_policy"] = "DEFERRED_TO_MANDATORY_4H_DEMAND_SUPPLY"
                record_action({
                    "record_type": "STRATEGY_HTF_CONTEXT_DEFERRED",
                    "event_id": ev.get("event_id"), "symbol": symbol, "direction": direction,
                    "event_type": event_type, "timeframe": tf,
                    "reason": "1H_STRUCTURE_REVERSAL_CONFIRMED; FINAL_DIRECTION_CHECK_USES_4H_DEMAND_SUPPLY",
                    "ts": int(time.time() * 1000),
                })
                requires_strategy_context = False
            if requires_div_context or requires_strategy_context:
                context_tf = "1d" if tf == "4h" else "4h"
                context_limit = int(os.environ.get("KLINE_LIMIT_1D", "250")) if context_tf == "1d" else int(os.environ.get("KLINE_LIMIT_4H", "250"))
                cache_key = f"{symbol}:{context_tf}"
                htf_context = htf_context_cache.get(cache_key)
                if htf_context is None or (htf_context.get("error") and not htf_context.get("rate_limited")):
                    try:
                        kctx = scan_klines_cache.get((symbol, context_tf))
                        if kctx is None:
                            kctx = _fetch_market_klines_scan(symbol, context_tf, context_limit)
                        cdf = pd.DataFrame(kctx)
                        if len(kctx) >= 60:
                            cdf = add_cvd(cdf)
                            cdf = attach_oi_series(cdf, _load_oi_history().get(symbol))
                            cdf = attach_funding_series(cdf, _load_funding_history().get(symbol))
                            htf_context = {"df": cdf}
                        else:
                            htf_context = {"df": None}
                        htf_context_cache[cache_key] = htf_context
                    except (BinanceRateLimitError, BingXRateLimitError) as exc:
                        htf_context = {"df": None, "error": str(exc), "rate_limited": True}
                        htf_context_cache[cache_key] = htf_context
                    except BinanceSymbolUnavailableError as exc:
                        htf_context = {"df": None, "error": str(exc), "symbol_unavailable": True}
                        htf_context_cache[cache_key] = htf_context
                    except Exception as exc:
                        htf_context = {"df": None, "error": str(exc)}
                        # Do not cache ordinary transient errors; a later event/cycle may succeed.
                        htf_context_cache.pop(cache_key, None)

                raw_ctx_df = (htf_context or {}).get("df") if isinstance(htf_context, dict) else None
                # Historical/recovered events must see only HTF candles that had
                # actually closed by the event timestamp. This removes future HTF
                # information without changing the validator or detector formulas.
                ctx_df = _frame_through_event_ts(raw_ctx_df, detected_at)
                expected_htf = _htf_close_at_event(context_tf, detected_at)
                if (not ctx_df.empty and finite_number(ctx_df["close_time"].iloc[-1]) != expected_htf):
                    # An older close is not equivalent to the bar due at the event.
                    try:
                        _KLINE_REQUEST_CACHE.pop(_kline_request_cache_key(
                            MARKET_DATA_SOURCE, symbol, context_tf, context_limit), None)
                        fresh = _fetch_market_klines_scan(symbol, context_tf, context_limit)
                        raw = pd.DataFrame(fresh)
                        causal = _frame_through_event_ts(raw, detected_at)
                        if (len(causal) < 60 or finite_number(causal["close_time"].iloc[-1]) != expected_htf):
                            raise ValueError(f"missing {context_tf} close {expected_htf}")
                        raw = attach_funding_series(attach_oi_series(add_cvd(raw),
                            _load_oi_history().get(symbol)), _load_funding_history().get(symbol))
                        ctx_df = _frame_through_event_ts(raw, detected_at)
                        htf_context_cache[cache_key] = {"df": raw}
                    except Exception as exc:
                        _record_scan_error(stats, "htf_refresh")
                        stats["rejected_context"] = stats.get("rejected_context", 0) + 1
                        tf_stats["rejected_context"] = tf_stats.get("rejected_context", 0) + 1
                        log.warning("[SIGNALS] %s %s %s HTF_CLOSE_MISSING: %s", direction, symbol, context_tf, exc)
                        reject_candidate("HTF_CONTEXT", "HTF_CLOSE_MISSING", expected_close=expected_htf, error=str(exc))
                        continue
                if requires_div_context:
                    valid_ctx, ctx_reason, ctx_meta = validate_divergence_context(
                        ev, ctx_df, context_timeframe=context_tf,
                        require_context_data=True,
                    )
                else:
                    valid_ctx, ctx_reason, ctx_meta = validate_strategy_htf_context(ev, ctx_df, context_timeframe=context_tf)
                if not valid_ctx:
                    if requires_div_context and tf == "1h" and not REQUIRE_4H_CONTEXT_FOR_1H:
                        pass
                    else:
                        stats["rejected_context"] = stats.get("rejected_context", 0) + 1
                        tf_stats["rejected_context"] = tf_stats.get("rejected_context", 0) + 1
                        log.info("[SIGNALS] %s %s (%s/%s) rejected by HTF context: %s", direction, symbol, tf, event_type, ctx_reason)
                        reject_candidate("HTF_CONTEXT", str(ctx_reason or "HTF_CONTEXT_REJECTED"), context_timeframe=context_tf, context_metadata=_journal_safe(ctx_meta), context_error=(htf_context or {}).get("error") if isinstance(htf_context, dict) else None)
                        continue
                ev.setdefault("event_fact", {}).update(ctx_meta)

            trigger_observed_at_ts: int | None = None
            # Trigger policy only changes entry drift when the 15m trigger is
            # actually enforced. With REQUIRE_TRIGGER=false preserve the legacy
            # absolute pre-order drift check.
            use_retest_trigger = _event_uses_15m_retest(ev, trigger_required=REQUIRE_TRIGGER)
            if REQUIRE_TRIGGER:
                if finite_number(d15["close_time"].iloc[-1]) != _latest_15m_close():
                    try:
                        d15 = pd.DataFrame(_fresh_trigger_rows(symbol, int(os.environ.get("KLINE_LIMIT_15M", "250"))))
                    except Exception as exc:
                        d15 = None
                        d15_rate_limited = isinstance(exc, (BinanceRateLimitError, BingXRateLimitError))
                        stats["trigger_data_failed"] += 1
                        _record_scan_error(stats, "trigger_15m_refresh")
                        log.warning("[SIGNALS] %s %s 15m refresh failed: %s", direction, symbol, exc)
                        reject_candidate("MARKET_DATA_15M", "REFRESH_FAILED", error=str(exc))
                        continue
                if event_type in ze.SIDES:
                    fact = ev["event_fact"]
                    if detected_at != _latest_15m_close() or detected_at != int(d15["close_time"].iloc[-1]):
                        reject_candidate("ZONE_4H", "ZONE_CONFIRMATION_EXPIRED")
                        continue
                    if finite_number(d15["close"].iloc[-1]) != signal_price:
                        reject_candidate("ZONE_4H", "ZONE_CONFIRMATION_PRICE_CHANGED")
                        continue
                    issue = ze.recheck(ev, d15.tail(21).to_dict("records"), detected_at, get_cached_sr_snapshot)
                    if issue:
                        reject_candidate("ZONE_4H", issue)
                        continue
                    trigger_diag = dict(ok=True, reason="ZONE_REACTION_CONFIRMED",
                                        trigger_bar_close_ts=detected_at, trigger_price=signal_price,
                                        trigger_delay_min=(detected_at - fact["zone_origin"]["touch_close"])/60000, volume_ratio=fact["volume_ratio"])
                elif use_retest_trigger:
                    fact = ev.get("event_fact") if isinstance(ev.get("event_fact"), dict) else {}
                    ref_level = _safe_float(fact.get("trigger_level"), 0.0)
                    if ref_level <= 0:
                        stats["trigger_data_failed"] += 1
                        reject_candidate("15M_RETEST_TRIGGER", "MISSING_OR_INVALID_TRIGGER_LEVEL", trigger_level=ref_level)
                        continue
                    trigger_diag = diagnose_15m_retest_trigger(
                        d15, direction, ref_level, detected_at,
                        max_delay_min=_event_trigger_max_delay_min(ev), volume_mult=1.10,
                        zone_low=fact.get("zone_low"), zone_high=fact.get("zone_high"),
                    )
                else:
                    trigger_diag = diagnose_15m_trigger(d15, direction, event_detected_at_ts=detected_at, max_trigger_delay_min=MAX_TRIGGER_DELAY, min_vol_mult=1.05)
                trigger_diag["expected_15m_close_ms"] = _latest_15m_close()
                trigger_diag["received_15m_close_ms"] = int(d15["close_time"].iloc[-1])
                log.info("[15M_CHECK] %s %s event=%s expected=%s received=%s selected=%s reason=%s",
                         direction, symbol, event_id, trigger_diag["expected_15m_close_ms"],
                         trigger_diag["received_15m_close_ms"], trigger_diag.get("trigger_bar_close_ts"), trigger_diag.get("reason"))
                if not trigger_diag.get("ok"):
                    reason = trigger_diag.get("reason") or "failed"
                    _record_trigger_failure(stats, tf_stats, reason)
                    log.info("[SIGNALS] %s %s (%s/%s) failed 15m trigger: %s", direction, symbol, tf, event_type, reason)
                    reject_candidate("15M_TRIGGER", str(reason), trigger_diagnostics=_journal_safe(trigger_diag))
                    continue

                # A trigger may satisfy the event-to-trigger window yet already be
                # too old to trade by the time a sequential universe scan reaches it.
                # Reject it here before scoring/shadow telemetry/opportunity queuing;
                # the independent pre-order check below still protects against queue delay.
                trigger_observed_at_ts = int(time.time() * 1000)
                trigger_freshness_status, trigger_age_at_observation = _trigger_freshness_status(
                    trigger_diag,
                    now_ms=trigger_observed_at_ts,
                    max_delay_min=MAX_TRIGGER_TO_ORDER_DELAY_MIN,
                    required=REQUIRE_TRIGGER,
                )
                if trigger_freshness_status:
                    if trigger_freshness_status == "TRIGGER_STALE":
                        stats["rejected_trigger_stale"] = int(stats.get("rejected_trigger_stale", 0) or 0) + 1
                        tf_stats["rejected_trigger_stale"] = int(tf_stats.get("rejected_trigger_stale", 0) or 0) + 1
                        reason = "TRIGGER_STALE_AT_CANDIDATE_EVALUATION"
                        log.info(
                            "[SIGNALS] %s %s (%s/%s) rejected: trigger age %.2fm > %.2fm freshness limit",
                            direction, symbol, tf, event_type,
                            float(trigger_age_at_observation), MAX_TRIGGER_TO_ORDER_DELAY_MIN,
                        )
                        reject_candidate(
                            "15M_TRIGGER", reason,
                            trigger_age_min=trigger_age_at_observation,
                            trigger_freshness_limit_min=MAX_TRIGGER_TO_ORDER_DELAY_MIN,
                            trigger_bar_close_ts=trigger_diag.get("trigger_bar_close_ts"),
                            trigger_bar_close_utc=_format_execution_ts(_safe_float(trigger_diag.get("trigger_bar_close_ts"), 0.0)),
                            trigger_observed_at_ts=trigger_observed_at_ts,
                            trigger_diagnostics=_journal_safe(trigger_diag),
                        )
                    else:
                        stats["trigger_data_failed"] = int(stats.get("trigger_data_failed", 0) or 0) + 1
                        tf_stats["trigger_data_failed"] = int(tf_stats.get("trigger_data_failed", 0) or 0) + 1
                        reject_candidate(
                            "15M_TRIGGER", "TRIGGER_TIMESTAMP_UNAVAILABLE",
                            trigger_observed_at_ts=trigger_observed_at_ts,
                            trigger_diagnostics=_journal_safe(trigger_diag),
                        )
                    continue

                trigger_price = _safe_float(trigger_diag.get("trigger_price") or trigger_diag.get("current_close"), 0.0)
                if trigger_price <= 0:
                    stats["trigger_data_failed"] += 1
                    tf_stats["trigger_data_failed"] += 1
                    reject_candidate("15M_TRIGGER", "INVALID_TRIGGER_PRICE", trigger_price=trigger_price, trigger_diagnostics=_journal_safe(trigger_diag))
                    continue
                drift_pct = (
                    _entry_adverse_drift_pct(signal_price, trigger_price, direction)
                    if use_retest_trigger else _entry_drift_pct(signal_price, trigger_price, direction)
                )
                drift_limit = MAX_SQUEEZE_ENTRY_DRIFT_PCT if _is_liquidation_squeeze_event(event_type) else MAX_ENTRY_DRIFT_PCT
                if drift_pct is None:
                    stats["trigger_data_failed"] += 1
                    tf_stats["trigger_data_failed"] += 1
                    reject_candidate("ENTRY_DRIFT", "DRIFT_UNAVAILABLE", signal_price=signal_price, trigger_price=trigger_price)
                    continue
                if drift_pct > max(0.0, drift_limit):
                    stats["rejected_entry_drift"] += 1
                    tf_stats["rejected_entry_drift"] = tf_stats.get("rejected_entry_drift", 0) + 1
                    log.info("[SIGNALS] %s %s (%s/%s) rejected: entry drift %.2f%% > %.2f%%", direction, symbol, tf, event_type, drift_pct, drift_limit)
                    reject_candidate("ENTRY_DRIFT", "SIGNAL_TO_TRIGGER_DRIFT_EXCEEDED", drift_pct=drift_pct, drift_limit_pct=drift_limit, signal_price=signal_price, trigger_price=trigger_price, trigger_diagnostics=_journal_safe(trigger_diag))
                    continue
                trigger_diag["signal_to_trigger_drift_pct"] = round(drift_pct, 6)
                # trigger_observed_at_ts was captured immediately after the closed
                # trigger passed its predicate and freshness checks above.
                stats["trigger_passed"] += 1
                tf_stats["trigger_passed"] += 1
            else:
                trigger_diag = {"ok": True, "reason": "not_required"}
                stats["trigger_passed"] += 1
                tf_stats["trigger_passed"] += 1

            # Trend Filter v1 uses the closed-15M trigger timestamp when available.
            # If REQUIRE_15M_TRIGGER is disabled, there is no trigger timestamp; use
            # the event detection time (or cycle time only as a last resort) instead
            # of passing zero, which would reject every trend evaluation and force
            # pointless empty causal-history refetches. HTF frames remain clipped to
            # the selected decision timestamp to prevent future-data leakage.
            if TREND_FILTER_ENABLED and TREND_FILTER_MODE != "off":
                decision_ts = _trend_decision_timestamp(trigger_diag, detected_at, now_ms)
                try:
                    if symbol not in trend_1h_cache:
                        k1_trend = scan_klines_cache.get((symbol, "1h"))
                        if k1_trend is None:
                            k1_trend = _fetch_market_klines_scan(symbol, "1h", int(os.environ.get("KLINE_LIMIT_1H", "400")))
                        trend_1h_cache[symbol] = pd.DataFrame(k1_trend or [])
                    if symbol not in trend_4h_cache:
                        k4_trend = scan_klines_cache.get((symbol, "4h"))
                        if k4_trend is None:
                            k4_trend = _fetch_market_klines_scan(symbol, "4h", int(os.environ.get("KLINE_LIMIT_4H", "400")))
                        trend_4h_cache[symbol] = pd.DataFrame(k4_trend or [])

                    # The scanner intentionally keeps the detector history at 400 closed bars.
                    # A 15M trigger may close before the latest 1H/4H bar, leaving only 399
                    # causal bars. Top up Trend Filter history only in that edge case.
                    trend_1h_cache[symbol], refetched_1h = _ensure_trend_history(
                        symbol=symbol, timeframe="1h", frame=trend_1h_cache[symbol],
                        decision_ts=decision_ts, min_bars=TREND_FILTER_MIN_1H_BARS,
                    )
                    trend_4h_cache[symbol], refetched_4h = _ensure_trend_history(
                        symbol=symbol, timeframe="4h", frame=trend_4h_cache[symbol],
                        decision_ts=decision_ts, min_bars=TREND_FILTER_MIN_4H_BARS,
                    )
                    if refetched_1h or refetched_4h:
                        log.info(
                            "[TREND_FILTER] topped-up causal history for %s | 1H=%s 4H=%s decision_ts=%s.",
                            symbol, refetched_1h, refetched_4h, _format_execution_ts(decision_ts),
                        )
                    trend_snapshot = evaluate_trend_filter(
                        symbol=symbol,
                        direction=direction,
                        event_type=event_type,
                        df_1h=trend_1h_cache[symbol],
                        df_4h=trend_4h_cache[symbol],
                        btc_1h_df=btc_regime_df,
                        decision_ts_ms=decision_ts,
                        min_bars_1h=TREND_FILTER_MIN_1H_BARS,
                        min_bars_4h=TREND_FILTER_MIN_4H_BARS,
                        persistence_lookback_1h=TREND_FILTER_PERSISTENCE_LOOKBACK_1H,
                        persistence_lookback_4h=TREND_FILTER_PERSISTENCE_LOOKBACK_4H,
                        slope_lookback_4h=TREND_FILTER_SLOPE_LOOKBACK_4H,
                        require_persistence=TREND_FILTER_REQUIRE_PERSISTENCE,
                        mode=TREND_FILTER_MODE,
                    )
                except Exception as exc:
                    trend_snapshot = {
                        "version": "trend-v1-2026-10-04",
                        "enabled": True,
                        "mode": TREND_FILTER_MODE,
                        "symbol": symbol,
                        "event_direction": direction,
                        "event_type": event_type,
                        "decision_ts": decision_ts,
                        "trend_decision": "REJECT",
                        "trend_reject_reason": "TREND_DATA_ERROR",
                        "trend_4h": "UNKNOWN",
                        "trend_1h": "UNKNOWN",
                        "trend_persistence": "UNKNOWN",
                        "error": str(exc),
                    }
                    stats["trend_shadow_unknown"] += 1
                    _record_scan_error(stats, "trend_filter")
                    ev.setdefault("event_fact", {})["trend_filter"] = trend_snapshot
                    log.warning("[TREND_SHADOW] %s %s (%s/%s) unavailable: %s", direction, symbol, tf, event_type, exc)
                    trend_rejected = _trend_filter_enforce_reject(trend_snapshot, TREND_FILTER_MODE)
                    _record_candidate_decision(
                        candidate_id=candidate_id, event_id=event_id, symbol=symbol, direction=direction,
                        event_type=event_type, timeframe=tf, stage="TREND_FILTER",
                        decision="REJECTED" if trend_rejected else "FLAGGED_SHADOW",
                        reason="TREND_DATA_ERROR", evaluation_ts=now_ms,
                        trend_filter=_journal_safe(trend_snapshot),
                    )
                    if trend_rejected:
                        log.info("[TREND_FILTER] %s %s rejected for current evaluation: TREND_DATA_ERROR", direction, symbol)
                        continue
                else:
                    stats["trend_shadow_candidates"] += 1
                    reason = trend_snapshot.get("trend_reject_reason")
                    decision = str(trend_snapshot.get("trend_decision") or "REJECT")
                    if decision == "ALIGNED":
                        stats["trend_shadow_aligned"] += 1
                    else:
                        stats["trend_shadow_rejected"] += 1
                        if str(reason or "").endswith("UNKNOWN") or str(reason or "") in {"TREND_DATA_ERROR", "TREND_DECISION_TS_INVALID"}:
                            stats["trend_shadow_unknown"] += 1
                    if trend_snapshot.get("trend_persistence") == "PERSISTENT":
                        stats["trend_shadow_persistent"] += 1
                    by_event = stats.setdefault("trend_shadow_by_event_type", {})
                    bucket = by_event.setdefault(event_type, {"candidates": 0, "aligned": 0, "rejected": 0})
                    bucket["candidates"] += 1
                    bucket["aligned" if decision == "ALIGNED" else "rejected"] += 1
                    ev.setdefault("event_fact", {})["trend_filter"] = trend_snapshot
                    log.info(
                        "[TREND_SHADOW] %s %s (%s/%s) decision=%s reason=%s 4H=%s 1H=%s persistence=%s BTC=%s decision_ts=%s 4H_bar=%s 1H_bar=%s.",
                        direction, symbol, tf, event_type, decision, reason or "NONE",
                        trend_snapshot.get("trend_4h"), trend_snapshot.get("trend_1h"),
                        trend_snapshot.get("trend_persistence"), trend_snapshot.get("btc_regime"),
                        _format_execution_ts(decision_ts),
                        _format_execution_ts(trend_snapshot.get("trend_4h_bar_close_ts")),
                        _format_execution_ts(trend_snapshot.get("trend_1h_bar_close_ts")),
                    )
                    trend_rejected = _trend_filter_enforce_reject(trend_snapshot, TREND_FILTER_MODE)
                    record_action({
                        "record_type": "CANDIDATE_TREND_TELEMETRY", "candidate_id": candidate_id,
                        "event_id": event_id, "symbol": symbol, "direction": direction,
                        "event_type": event_type, "execution_status": "TREND_SHADOW_" + ("ALIGNED" if decision == "ALIGNED" else "REJECTED"),
                        "trend_filter": trend_snapshot,
                        "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                    })
                    _record_candidate_decision(
                        candidate_id=candidate_id, event_id=event_id, symbol=symbol, direction=direction,
                        event_type=event_type, timeframe=tf, stage="TREND_FILTER",
                        decision="PASSED" if decision == "ALIGNED" else ("REJECTED" if trend_rejected else "FLAGGED_SHADOW"),
                        reason=None if decision == "ALIGNED" else str(reason or "TREND_NOT_ALIGNED"),
                        evaluation_ts=now_ms, trend_filter=_journal_safe(trend_snapshot),
                    )
                    if trend_rejected:
                        # Even in enforce mode this is a retryable current-evaluation veto;
                        # do not terminalize the parent event because the trend can change.
                        log.info("[TREND_FILTER] %s %s rejected for current evaluation: %s", direction, symbol, reason or "trend_not_aligned")
                        continue
            elif TREND_FILTER_4H_MISMATCH_BLOCK:
                trend_snapshot = _guard_4h_snapshot(
                    symbol, direction, event_type, _trend_decision_timestamp(trigger_diag, detected_at, now_ms),
                    scan_klines_cache, trend_4h_cache,
                )
            else:
                trend_snapshot = None

            # Narrow 4H-only veto: preserve 1H pullbacks and 4H TRANSITION.
            # UNKNOWN is fail-closed when this guard is enabled; no incomplete HTF
            # context is silently treated as aligned.
            if TREND_FILTER_4H_MISMATCH_BLOCK:
                _4h_block_reason = _trend_4h_mismatch_block_reason(direction, trend_snapshot)
                if _4h_block_reason:
                    reject_candidate("TREND_FILTER", _4h_block_reason, trend_filter=_journal_safe(trend_snapshot))
                    continue

            # Optional B4/B5 directional protections are hard gates when enabled,
            # independent of ENTRY_QUALITY_MODE="shadow". The current research policy
            # keeps the LONG crowding/OI/funding gate and LONG BTC-regime veto off;
            # the global trend filter is disabled in v14.45.
            if direction == "LONG" and LONG_LS_GATE_ENABLED:
                long_risk_reasons = _long_market_risk_gate_reasons(r)
                if long_risk_reasons:
                    stats["rejected_long_risk_gate"] = stats.get("rejected_long_risk_gate", 0) + 1
                    tf_stats["rejected_long_risk_gate"] = tf_stats.get("rejected_long_risk_gate", 0) + 1
                    log.info("[LONG_RISK_GATE] %s %s rejected: %s", symbol, event_type_name, ";".join(long_risk_reasons))
                    reject_candidate(
                        "DIRECTION_RISK", long_risk_reasons[0],
                        long_risk_gate_reasons=long_risk_reasons,
                        long_ls_max=LONG_LS_MAX,
                        long_oi_chg4h_max=LONG_OI_CHG4H_MAX,
                        long_fr_band=[LONG_FR_BAND_MIN, LONG_FR_BAND_MAX],
                    )
                    continue

            btc_veto_reason = _long_btc_regime_veto_reason(direction, trend_snapshot)
            if btc_veto_reason:
                stats["rejected_long_btc_regime"] = stats.get("rejected_long_btc_regime", 0) + 1
                tf_stats["rejected_long_btc_regime"] = tf_stats.get("rejected_long_btc_regime", 0) + 1
                log.info("[LONG_BTC_VETO] %s %s rejected: %s", symbol, event_type_name, btc_veto_reason)
                reject_candidate(
                    "DIRECTION_RISK", btc_veto_reason,
                    btc_regime=(trend_snapshot.get("btc_regime") if isinstance(trend_snapshot, dict) else None),
                    trend_filter_mode=TREND_FILTER_MODE,
                )
                continue

            if REQUIRE_CVD:
                try:
                    cvd24_value = float(getattr(r, "cvd24", 0.0))
                except (TypeError, ValueError):
                    stats["rejected_cvd"] += 1
                    reject_candidate("CVD_FILTER", "CVD_VALUE_INVALID", cvd24=getattr(r, "cvd24", None))
                    continue
                if not pd.notna(cvd24_value) or cvd24_value <= CVD_MIN_CONFIRMATION:
                    stats["rejected_cvd"] += 1
                    tf_stats["rejected_cvd"] += 1
                    reject_candidate("CVD_FILTER", "CVD_BELOW_CONFIRMATION_THRESHOLD", cvd24=cvd24_value, minimum_cvd=CVD_MIN_CONFIRMATION)
                    continue

            if REQUIRE_TRIGGER and trigger_diag.get("signal_to_trigger_drift_pct") is not None:
                setup_drift = float(trigger_diag["signal_to_trigger_drift_pct"])
            else:
                setup_drift = 0.0

            if _symbol_on_quarantine(symbol, symbol_quarantines, now_ms):
                stats["rejected_symbol_quarantine"] += 1
                tf_stats["rejected_symbol_quarantine"] = tf_stats.get("rejected_symbol_quarantine", 0) + 1
                log.info("[RISK] %s %s rejected: symbol quarantine active until %s", direction, symbol, pd.to_datetime(symbol_quarantines.get(symbol.upper()), unit="ms", utc=True).isoformat())
                reject_candidate("SYMBOL_QUARANTINE", "SYMBOL_QUARANTINE_ACTIVE", quarantine_until_ts=symbol_quarantines.get(symbol.upper()))
                continue

            oi_chg24 = _safe_float(getattr(r, "oi_chg24_pct", None), None)
            if oi_chg24 is not None and not math.isfinite(oi_chg24):
                oi_chg24 = None

            entry_allowed, entry_quality_reasons, entry_quality_terminal = _entry_quality_gate(
                ev=ev, row=r, direction=direction, now_ms=now_ms, recent_loss_ts=recent_symbol_losses
            )
            ev.setdefault("event_fact", {})["entry_quality_gate_enabled"] = bool(ENTRY_QUALITY_GATE_ENABLED)
            ev["event_fact"]["entry_quality_mode"] = ENTRY_QUALITY_MODE
            ev["event_fact"]["entry_quality_allowed"] = bool(entry_allowed)
            ev["event_fact"]["entry_quality_reasons"] = list(entry_quality_reasons)
            if not entry_allowed:
                if ENTRY_QUALITY_MODE == "shadow":
                    stats["entry_quality_shadow_flags"] += 1
                    tf_stats["entry_quality_shadow_flags"] = tf_stats.get("entry_quality_shadow_flags", 0) + 1
                    log.info("[ENTRY_QUALITY_SHADOW] %s %s (%s/%s) flagged but NOT rejected: %s", direction, symbol, tf, event_type, ";".join(entry_quality_reasons))
                    record_action({
                        "record_type": "CANDIDATE_ENTRY_QUALITY_TELEMETRY", "candidate_id": candidate_id,
                        "event_id": event_id, "symbol": symbol, "direction": direction,
                        "event_type": event_type, "execution_status": "ENTRY_QUALITY_SHADOW_FLAGGED",
                        "entry_quality_reasons": list(entry_quality_reasons),
                        "entry_quality_terminal": bool(entry_quality_terminal),
                        "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                    })
                    _record_candidate_decision(
                        candidate_id=candidate_id, event_id=event_id, symbol=symbol, direction=direction,
                        event_type=event_type, timeframe=tf, stage="ENTRY_QUALITY",
                        decision="FLAGGED_SHADOW", reason="ENTRY_QUALITY_SHADOW_FLAGGED",
                        evaluation_ts=now_ms, entry_quality_reasons=list(entry_quality_reasons),
                        terminal=bool(entry_quality_terminal),
                    )
                elif ENTRY_QUALITY_MODE == "enforce":
                    stats["rejected_entry_quality"] += 1
                    tf_stats["rejected_entry_quality"] = tf_stats.get("rejected_entry_quality", 0) + 1
                    if any(x.startswith("WEAK_EVENT_TYPE:") for x in entry_quality_reasons):
                        stats["rejected_weak_engine"] += 1
                        tf_stats["rejected_weak_engine"] = tf_stats.get("rejected_weak_engine", 0) + 1
                    if any(x.startswith("SHORT_OI:") for x in entry_quality_reasons):
                        stats["rejected_short_oi"] += 1
                        tf_stats["rejected_short_oi"] = tf_stats.get("rejected_short_oi", 0) + 1
                    if any(x.startswith("CVD_LIQ:") for x in entry_quality_reasons):
                        stats["rejected_cvd_liq"] += 1
                        tf_stats["rejected_cvd_liq"] = tf_stats.get("rejected_cvd_liq", 0) + 1
                    if any(x.startswith("RECENT_SYMBOL_LOSS:") for x in entry_quality_reasons):
                        stats["rejected_recent_loss"] += 1
                        tf_stats["rejected_recent_loss"] = tf_stats.get("rejected_recent_loss", 0) + 1
                    log.info("[ENTRY_QUALITY] %s %s (%s/%s) rejected: %s", direction, symbol, tf, event_type, ";".join(entry_quality_reasons))
                    record_action({
                        "record_type": "CANDIDATE_ENTRY_QUALITY_TELEMETRY", "candidate_id": candidate_id,
                        "event_id": event_id, "symbol": symbol, "direction": direction,
                        "event_type": event_type, "execution_status": "ENTRY_QUALITY_REJECTED",
                        "entry_quality_reasons": list(entry_quality_reasons),
                        "entry_quality_terminal": bool(entry_quality_terminal),
                        "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                    })
                    reject_candidate("ENTRY_QUALITY", "ENTRY_QUALITY_REJECTED", entry_quality_reasons=list(entry_quality_reasons), terminal=bool(entry_quality_terminal))
                    if entry_quality_terminal:
                        terminal_event_ids.add(event_id)
                        executed_event_ids.add(event_id)
                        record_trade({
                            "record_type": "EVENT_TERMINAL", "event_id": event_id,
                            "symbol": symbol, "direction": direction, "event_type": event_type,
                            "reason": "ENTRY_QUALITY_REJECTED",
                            "entry_quality_reasons": list(entry_quality_reasons),
                            "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                        })
                    continue
                else:
                    log.info("[ENTRY_QUALITY_OFF] %s %s (%s/%s) ignored: %s", direction, symbol, tf, event_type, ";".join(entry_quality_reasons))

            # High OI growth remains diagnostic context, but the configured directional
            # score thresholds are now real admission gates. A signal below the threshold
            # is skipped for this trigger evaluation without terminalizing the parent event,
            # because trigger-side diagnostics can legitimately change on a later closed bar.
            score = calculate_setup_score(ev=ev, coinalyze_row=r, df_15m=d15, trigger_diagnostic=trigger_diag)
            min_score_for_direction = MIN_SHORT_SCORE if direction == "SHORT" else MIN_SCORE
            score_gate_passed = _score_gate_passed(score, direction)
            ev.setdefault("event_fact", {})["score"] = score
            ev["event_fact"]["score_gate_threshold"] = min_score_for_direction
            ev["event_fact"]["score_gate_passed"] = bool(score_gate_passed)
            if not score_gate_passed:
                stats["rejected_score"] += 1
                tf_stats["rejected_score"] = tf_stats.get("rejected_score", 0) + 1
                if direction == "SHORT":
                    stats["rejected_short_score"] += 1
                log.info(
                    "[SCORE] %s %s (%s/%s) rejected: score=%.2f < threshold=%.2f",
                    direction, symbol, tf, event_type, score, min_score_for_direction,
                )
                record_action({
                    "record_type": "CANDIDATE_SCORE_REJECTION", "candidate_id": candidate_id,
                    "event_id": event_id, "symbol": symbol, "direction": direction,
                    "event_type": event_type, "execution_status": "SCORE_REJECTED",
                    "score": score, "score_gate_threshold": min_score_for_direction,
                    "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                })
                reject_candidate("SCORE_GATE", "SCORE_BELOW_DIRECTION_THRESHOLD", score=score, score_threshold=min_score_for_direction)
                continue

            if symbol not in risk_1h_cache:
                try:
                    k1_risk = scan_klines_cache.get((symbol, "1h"))
                    if k1_risk is None:
                        k1_risk = _fetch_market_klines_scan(symbol, "1h", int(os.environ.get("KLINE_LIMIT_1H", "250")))
                    if len(k1_risk) < 20:
                        stats["trigger_data_failed"] += 1
                        reject_candidate("RISK_1H_DATA", "INSUFFICIENT_CANDLES", candle_count=len(k1_risk), required_candles=20)
                        continue
                    risk_1h_cache[symbol] = pd.DataFrame(k1_risk)
                except Exception as exc:
                    _record_scan_error(stats, "risk_1h_fetch")
                    log.warning("[RISK] Fresh 1H ATR fetch error for %s: %s", symbol, exc)
                    reject_candidate("RISK_1H_DATA", "FETCH_EXCEPTION", error=str(exc))
                    continue

            try:
                setup = build_event_setup(ev=ev, df_1h=risk_1h_cache[symbol], entry_price=signal_price)
            except (TypeError, ValueError, KeyError) as exc:
                if "ENTRY_RISK_TOO_WIDE" in str(exc):
                    stats["rejected_risk_too_wide"] += 1
                    tf_stats["rejected_risk_too_wide"] = tf_stats.get("rejected_risk_too_wide", 0) + 1
                    record_action({
                        "record_type": "CANDIDATE_RISK_REJECTION", "candidate_id": candidate_id,
                        "event_id": event_id, "symbol": symbol, "direction": direction,
                        "event_type": event_type, "execution_status": "ENTRY_RISK_TOO_WIDE",
                        "error": str(exc), "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                    })
                    terminal_event_ids.add(event_id)
                    executed_event_ids.add(event_id)
                    record_trade({
                        "record_type": "EVENT_TERMINAL", "event_id": event_id,
                        "symbol": symbol, "direction": direction, "event_type": event_type,
                        "reason": "ENTRY_RISK_TOO_WIDE",
                        "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                    })
                    reject_candidate("ENTRY_RISK", "ENTRY_RISK_TOO_WIDE", error=str(exc), terminal=True)
                    continue
                stats["trigger_data_failed"] += 1
                log.warning("[RISK] Invalid setup for %s %s (%s/%s): %s", direction, symbol, tf, event_type, exc)
                reject_candidate("SETUP_BUILD", "INVALID_SETUP", error=str(exc))
                continue
            except Exception as exc:
                _record_scan_error(stats, "risk_setup_unexpected")
                log.exception("[RISK] Unexpected setup error for %s %s (%s/%s)", direction, symbol, tf, event_type)
                reject_candidate("SETUP_BUILD", "UNEXPECTED_EXCEPTION", error=str(exc))
                continue
            setup["trigger"] = {
                "event_detected_at_ts": detected_at,
                "trigger_observed_at_ts": trigger_observed_at_ts,
                "trigger_bar_close_ts": trigger_diag.get("trigger_bar_close_ts"),
                "trigger_price": _safe_float(trigger_diag.get("trigger_price") or trigger_diag.get("current_close"), 0.0) or None,
                "trigger_delay_min": trigger_diag.get("trigger_delay_min"),
                "signal_to_trigger_drift_pct": trigger_diag.get("signal_to_trigger_drift_pct"),
                "volume_ratio": trigger_diag.get("volume_ratio"),
            }
            setup["signal_price"] = signal_price
            setup["entry_risk"] = {
                "signal_to_trigger_drift_pct": trigger_diag.get("signal_to_trigger_drift_pct"),
                "oi_chg24_pct": oi_chg24,
                "hot_oi_warning": oi_chg24 is not None and oi_chg24 >= MAX_HOT_OI_CHG24_PCT,
                "oi_chg24_status": "KNOWN" if oi_chg24 is not None else "UNKNOWN",
                "short_defensive_mode": direction == "SHORT",
                "symbol_quarantine_until_ts": symbol_quarantines.get(symbol.upper()),
            }
            if event_type in ze.SIDES:
                setup["zone_origin"] = dict(ev["event_fact"]["zone_origin"])
            setup["event_timeframe"] = tf
            setup["event_type"] = event_type
            setup["entry_trigger_policy"] = "RETEST" if use_retest_trigger else "CONTINUATION"
            setup["requires_retest"] = bool(use_retest_trigger)
            if isinstance(trend_snapshot, dict):
                setup["trend_filter"] = trend_snapshot
            setup["entry_context"] = _entry_context(r, ev, btc_regime_snapshot)
            admission = evaluate_entry(direction, setup)
            setup["signal_profile"] = classify_signal(direction, setup["entry_context"], admission, int(time.time()*1000))
            setup["admission"] = admission
            counts = stats.setdefault("admission_counts", {})
            counts[admission["reason"]] = counts.get(admission["reason"], 0) + 1
            if not admission["allowed"]:
                stats["rejected_admission"] = stats.get("rejected_admission", 0) + 1
                reject_candidate("SHORT_REVERSAL_C1_OR_C6", admission["reason"], admission=admission, signal_profile=setup["signal_profile"])
                continue
            _record_candidate_decision(
                candidate_id=candidate_id, event_id=event_id, symbol=symbol, direction=direction,
                event_type=event_type, timeframe=tf, stage="SHORT_REVERSAL_C1_OR_C6",
                decision="PASSED", reason=admission["reason"], evaluation_ts=int(time.time()*1000),
                admission=admission, signal_profile=setup["signal_profile"],
            )
            setup["trigger_ok"] = True
            _record_candidate_decision(
                candidate_id=candidate_id, event_id=event_id, symbol=symbol, direction=direction,
                event_type=event_type, timeframe=tf, stage="STRATEGY_FILTERS", decision="PASSED",
                evaluation_ts=int(time.time() * 1000), score=score, signal_price=signal_price,
                trigger_diagnostics=_journal_safe(trigger_diag),
                trend_filter=_journal_safe(trend_snapshot),
                entry_quality_reasons=list(entry_quality_reasons),
                setup=_journal_safe(setup), features=_journal_safe(_entry_context(r, ev, btc_regime_snapshot)),
            )

            key = (symbol, direction)
            evidence = {
                "event_id": event_id,
                "event_type": event_type,
                "timeframe": tf,
                "score": float(score),
                "detected_at_ts": detected_at,
            }
            cand = {
                "candidate_id": candidate_id,
                "event": ev, "event_id": event_id, "symbol": symbol, "direction": direction,
                "price": signal_price, "setup": setup, "score": score, "coinalyze_row": r,
                "confluence_events": [evidence],
            }
            if key not in best_opportunities_map:
                best_opportunities_map[key] = cand
            else:
                existing = best_opportunities_map[key]
                existing.setdefault("confluence_events", []).append(evidence)
                if _candidate_is_newer(cand, existing):
                    cand["confluence_events"] = existing.get("confluence_events", [])
                    best_opportunities_map[key] = cand

            tp_log_parts = []
            for level in (setup.get("tp_levels") if isinstance(setup.get("tp_levels"), list) else [])[:2]:
                if not isinstance(level, dict):
                    continue
                tp_pct = _safe_float(level.get("pnl_pct"), 0.0)
                tp_price = tp_price_from_pnl(setup.get("entry_reference"), direction, tp_pct)
                risk_for_rr = _safe_float(setup.get("risk_pct"), 0.0)
                rr_text = format_rr(tp_pct / risk_for_rr) if risk_for_rr > 0 and tp_pct > 0 else "—"
                tp_pct_text = f"{format_number(tp_pct, decimals=2)}%"
                tp_log_parts.append(
                    f"{str(level.get('leg', 'TP')).upper()}={format_price(tp_price)} ({tp_pct_text} {rr_text})"
                )
            tp_log_text = " | ".join(tp_log_parts) if tp_log_parts else f"TP2={format_price(setup.get('target_price'))}"
            log.info(
                "[SIGNALS] Signal valid: %s %s | Score: %.0f/100 | TF: %s | Event: %s | Price: %s | SL: %s (-%s) | %s",
                direction, symbol, score, tf, event_type, format_price(signal_price),
                format_price(setup["invalidation_price"]),
                format_number(setup.get("risk_pct"), decimals=2),
                tp_log_text,
            )

    opportunities = list(best_opportunities_map.values())
    for opp in opportunities:
        tf = str(opp.get("event", {}).get("timeframe", "1h")).lower()
        _tf_stats(stats, tf)["valid_signals"] += 1
    # When enabled, compare both sides of symbol conflicts against one shared
    # cached 4H Futures snapshot before score ranking. Otherwise ordinary score
    # conflict resolution applies without S/R-zone filtering.
    sr_prefilter_deferred_symbols: set[str] = set()
    if SR_4H_DIRECTIONAL_GATE_ENABLED:
        opportunities, sr_prefilter_decisions = prefilter_opposite_directions_by_sr(
            opportunities, snapshot_getter=get_cached_sr_snapshot,
            price_getter=get_futures_current_price, evaluator=evaluate_sr_directional_zone,
        )
        sr_prefilter_deferred_symbols = {
            str((decision.get("opportunity") or {}).get("symbol", "")).upper()
            for decision in sr_prefilter_decisions if decision.get("status") == "DEFERRED"
        }
        for decision in sr_prefilter_decisions:
            item = decision.get("opportunity") if isinstance(decision.get("opportunity"), dict) else {}
            event = item.get("event") if isinstance(item.get("event"), dict) else {}
            symbol = str(item.get("symbol", "")).upper()
            direction = str(item.get("direction", "")).upper()
            event_id = str(item.get("event_id") or event.get("event_id") or "")
            event_type = str(event.get("event_type", ""))
            timeframe = str(event.get("timeframe", ""))
            candidate_id = str(item.get("candidate_id") or _candidate_identifier(
                event_id, symbol, event_type, direction,
                (event.get("timestamps") or {}).get("detected_at_ts"), now_ms,
            ))
            status = str(decision.get("status", "DEFERRED"))
            gate_result = decision.get("gate_result") if isinstance(decision.get("gate_result"), dict) else {}
            if status == "DEFERRED":
                _record_candidate_decision(
                    candidate_id=candidate_id, event_id=event_id or None, symbol=symbol,
                    direction=direction, event_type=event_type, timeframe=timeframe,
                    stage="SR_DIRECTION_PREFILTER", decision="DEFERRED",
                    reason="PREFILTER_UNAVAILABLE_FINAL_GATE_WILL_RECHECK",
                    error=decision.get("error"), evaluation_ts=now_ms,
                )
                log.warning("[SR_PREFILTER] Deferred %s %s; final directional gate will recheck: %s", direction, symbol, decision.get("error"))
            elif status == "PASSED":
                _record_candidate_decision(
                    candidate_id=candidate_id, event_id=event_id or None, symbol=symbol,
                    direction=direction, event_type=event_type, timeframe=timeframe,
                    stage="SR_DIRECTION_PREFILTER", decision="PASSED",
                    reason="DIRECTION_ALLOWED_BY_4H_DEMAND_SUPPLY",
                    sr_gate=_journal_safe(gate_result), evaluation_ts=now_ms,
                )
            else:
                reason = str(gate_result.get("reject_reason") or "SR_DIRECTION_REJECTED")
                retryable_sr_reject = _sr_4h_rejection_is_retryable(reason)
                _record_candidate_decision(
                    candidate_id=candidate_id, event_id=event_id or None, symbol=symbol,
                    direction=direction, event_type=event_type, timeframe=timeframe,
                    stage="SR_DIRECTION_PREFILTER", decision="REJECTED", reason=reason,
                    sr_gate=_journal_safe(gate_result), evaluation_ts=now_ms,
                    terminal=not retryable_sr_reject, retryable=retryable_sr_reject,
                )
                record_action({
                    "record_type": "SR_4H_DIRECTIONAL_PREFILTER", "event_id": event_id or None,
                    "symbol": symbol, "direction": direction, "decision": "BLOCKED",
                    "reason": reason, "sr_gate": _journal_safe(gate_result), "ts": now_ms,
                })
                if event_id and not retryable_sr_reject:
                    terminal_event_ids.add(event_id)
                    executed_event_ids.add(event_id)
                    record_trade({
                        "record_type": "EVENT_TERMINAL", "event_id": event_id,
                        "symbol": symbol, "direction": direction, "event_type": event_type,
                        "reason": f"SR_4H_DIRECTION_PREFILTER:{reason}", "ts": now_ms,
                    })
                stats["sr_direction_prefilter_rejected"] = int(stats.get("sr_direction_prefilter_rejected", 0) or 0) + 1

    opportunities, conflict_rejected = _resolve_opportunity_conflicts(
        opportunities, preserve_symbols=sr_prefilter_deferred_symbols,
    )
    stats["conflict_rejected"] = len(conflict_rejected)
    stats["valid_signals"] = len(opportunities)
    def _opportunity_rank_key(item: dict[str, Any]) -> tuple[float, float, float, str, str]:
        event = item.get("event") if isinstance(item.get("event"), dict) else {}
        setup = item.get("setup") if isinstance(item.get("setup"), dict) else {}
        trigger = setup.get("trigger") if isinstance(setup.get("trigger"), dict) else {}
        trigger_ts = _safe_float(trigger.get("trigger_bar_close_ts"), 0.0)
        detected_ts = _safe_float((event.get("timestamps") or {}).get("detected_at_ts"), 0.0)
        return (-trigger_ts, -_safe_float(item.get("score"), 0.0), -detected_ts, str(item.get("symbol", "")), str(item.get("direction", "")))
    opportunities.sort(key=_opportunity_rank_key)
    prioritize_vst(opportunities, EXECUTION_MODE)

    for rejected in conflict_rejected:
        loser = rejected.get("direction")
        symbol = rejected.get("symbol")
        against = rejected.get("conflict_rejected_against", {})
        rejected_event = rejected.get("event") if isinstance(rejected.get("event"), dict) else {}
        rejected_candidate_id = str(rejected.get("candidate_id") or _candidate_identifier(
            rejected.get("event_id"), str(symbol or ""), str(rejected_event.get("event_type", "")),
            str(loser or ""), (rejected_event.get("timestamps") or {}).get("detected_at_ts"), now_ms,
        ))
        _record_candidate_decision(
            candidate_id=rejected_candidate_id, event_id=rejected.get("event_id"),
            symbol=str(symbol or ""), direction=str(loser or ""),
            event_type=str(rejected_event.get("event_type", "")),
            timeframe=str(rejected_event.get("timeframe", "")),
            stage="SYMBOL_DIRECTION_CONFLICT", decision="REJECTED",
            reason="CONFLICT_WITH_HIGHER_PRIORITY_OPPOSITE_DIRECTION", evaluation_ts=now_ms,
            rejected_score=rejected.get("score"), conflict_rejected_against=_journal_safe(against),
        )
        log.info("[RANKING] Conflict rejected: %s %s (Score %.0f, TF %s) vs %s %s (Score %.0f, TF %s).",
                 loser, symbol, float(rejected.get("score", 0)), rejected.get("event", {}).get("timeframe"),
                 against.get("direction"), symbol, float(against.get("score", 0)), against.get("timeframe"))

    log.info("[RANKING] Unique non-conflicting signals ready: %d (trigger recency and score, with same-bar SHORT priority in VST).", len(opportunities))
    for i, opp in enumerate(opportunities[:5], start=1):
        log.info("  [RANKING] #%d: %s %s | Score: %.0f | %s", i, opp['direction'], opp['symbol'], opp['score'], opp['event'].get('event_type'))

    execution_attempts_this_cycle = 0
    opened_trades_this_cycle = 0

    for opp in opportunities:
        evidence = list(opp.get("confluence_events", []))
        primary_id = str(opp.get("event_id", ""))
        evidence = [e for e in evidence if str(e.get("event_id", "")) != primary_id]
        evidence.sort(key=lambda e: (-{"4h": 2, "1h": 1}.get(str(e.get("timeframe", "1h")).lower(), 0), str(e.get("event_type", ""))))
        conflicts = list(opp.get("conflict_events", []))
        setup_obj = opp.get("setup") if isinstance(opp.get("setup"), dict) else {}
        setup_obj["confluence_events"] = evidence
        setup_obj["conflict_events"] = conflicts
        opp["setup"] = setup_obj
        event_id = opp["event_id"]
        candidate_id = str(opp.get("candidate_id") or _candidate_identifier(
            event_id, str(opp.get("symbol", "")), str((opp.get("event") or {}).get("event_type", "")),
            str(opp.get("direction", "")), ((opp.get("event") or {}).get("timestamps") or {}).get("detected_at_ts"), now_ms,
        ))
        symbol = opp["symbol"]
        direction = opp["direction"]
        price = opp["price"]
        setup = opp["setup"]
        score = opp["score"]
        r = opp["coinalyze_row"]
        ev = opp["event"]
        event_type_name = str(ev.get("event_type", "")).upper()

        bx_symbol = to_bx_symbol(symbol)
        opposite_direction = "SHORT" if direction == "LONG" else "LONG"
        opposite_position_open = bool(bx_symbol and current_open_positions.get((bx_symbol, opposite_direction)))
        is_squeeze_opp = _is_squeeze_event(str(ev.get("event_type", "")))
        effective_cooldown = max(SYMBOL_ENTRY_COOLDOWN_MIN, SQUEEZE_SYMBOL_ENTRY_COOLDOWN_MIN) if is_squeeze_opp else SYMBOL_ENTRY_COOLDOWN_MIN
        symbol_cooldown = _symbol_on_cooldown(symbol, recent_entry_ts, now_ms, effective_cooldown)

        # A valid setup can become stale while the opportunity list is being
        # built or while higher-ranked trades are executed. Do not submit a
        # market order from an old trigger.
        trigger_meta = setup.get("trigger") or {}
        trigger_observed_ts = _safe_float(trigger_meta.get("trigger_observed_at_ts"), 0.0)
        trigger_bar_ts = _safe_float(trigger_meta.get("trigger_bar_close_ts"), 0.0)
        # The cycle-start now_ms is intentionally not used here. The opportunity
        # list may contain many signals, and earlier trades can consume enough time
        # for a previously-valid trigger to become stale before this order is sent.
        execution_now_ms = int(time.time() * 1000)
        trigger_freshness_status, trigger_age_min = _trigger_freshness_status(
            trigger_meta,
            now_ms=execution_now_ms,
            max_delay_min=MAX_TRIGGER_TO_ORDER_DELAY_MIN,
            required=REQUIRE_TRIGGER,
        )
        if _divergence_shadow_execution_allowed(
            execution_enabled=EXECUTION_ENABLED,
            is_divergence=_is_divergence_event(ev),
            shadow_only=DIVERGENCE_SHADOW_ONLY,
            trigger_freshness_status=trigger_freshness_status,
        ):
            shadow_ts = int(pd.Timestamp.utcnow().timestamp() * 1000)
            trigger_entry = _safe_float(trigger_meta.get("trigger_price"), 0.0) or float(price)
            try:
                shadow_result = record_divergence_shadow_open(
                    DIVERGENCE_SHADOW_STATE,
                    event_id=event_id,
                    symbol=symbol,
                    direction=direction,
                    event_type=event_type_name,
                    timeframe=str(ev.get("timeframe", "1h")),
                    entry_price=trigger_entry,
                    setup=setup,
                    score=float(score),
                    opened_ts=shadow_ts,
                )
                execution_result = {
                    "status": "DIVERGENCE_SHADOW",
                    "mode": EXECUTION_MODE,
                    "order_id": None,
                    "position": {},
                    "error": "DIVERGENCE_SHADOW_ONLY=true",
                    "shadow": shadow_result,
                }
                record_action({
                    "event_id": event_id, "symbol": symbol, "direction": direction,
                    "score": score, "event_type": ev.get("event_type"),
                    "execution_status": "DIVERGENCE_SHADOW",
                    "shadow_entry_price": trigger_entry,
                    "ts": shadow_ts,
                })
                record_trade({
                    "record_type": "EVENT_TERMINAL",
                    "event_id": event_id,
                    "reason": "DIVERGENCE_SHADOW_OPENED",
                    "symbol": symbol,
                    "direction": direction,
                    "event_type": ev.get("event_type"),
                    "ts": shadow_ts,
                })
                terminal_event_ids.add(event_id)
            except Exception as exc:
                execution_result = {
                    "status": "DIVERGENCE_SHADOW_ERROR",
                    "mode": EXECUTION_MODE,
                    "order_id": None,
                    "position": {},
                    "error": str(exc),
                }
                log.exception("[SHADOW] Failed to record divergence paper trade for %s %s (%s)", direction, symbol, event_id)
        elif EXECUTION_ENABLED and trigger_freshness_status:
            if trigger_freshness_status == "TRIGGER_STALE":
                stats["rejected_trigger_stale"] = int(stats.get("rejected_trigger_stale", 0) or 0) + 1
                tf_stats = _tf_stats(stats, str(ev.get("timeframe", "1h")))
                tf_stats["rejected_trigger_stale"] = int(tf_stats.get("rejected_trigger_stale", 0) or 0) + 1
                freshness_error = f"trigger_age={trigger_age_min:.3f}m > limit={MAX_TRIGGER_TO_ORDER_DELAY_MIN:.3f}m"
            else:
                # When trigger-required mode is enabled, an absent close timestamp
                # must never degrade to an unchecked/eligible market order.
                stats["trigger_data_failed"] = int(stats.get("trigger_data_failed", 0) or 0) + 1
                tf_stats = _tf_stats(stats, str(ev.get("timeframe", "1h")))
                tf_stats["trigger_data_failed"] = int(tf_stats.get("trigger_data_failed", 0) or 0) + 1
                freshness_error = "required trigger close timestamp unavailable; order blocked"
            execution_result = {"status": trigger_freshness_status, "mode": EXECUTION_MODE, "order_id": None,
                                "error": freshness_error}
            # A stale/unverifiable trigger is a cycle-local skip, not a terminal event.
            # The parent setup may be retried only with a freshly validated trigger.
            freshness_candidate_id = str(
                opp.get("candidate_id") or setup.get("candidate_id")
                or _candidate_identifier(
                    event_id, symbol, event_type_name, direction,
                    (ev.get("timestamps") or {}).get("detected_at_ts"), execution_now_ms,
                )
            )
            _record_candidate_decision(
                candidate_id=freshness_candidate_id,
                event_id=event_id,
                symbol=symbol,
                direction=direction,
                event_type=event_type_name,
                timeframe=str(ev.get("timeframe", "1h")),
                stage="PRE_ORDER_TRIGGER_FRESHNESS",
                decision="REJECTED",
                reason=trigger_freshness_status,
                evaluation_ts=execution_now_ms,
                trigger_age_min=trigger_age_min,
                trigger_bar_close_ts=trigger_bar_ts,
                trigger_bar_close_utc=_format_execution_ts(trigger_bar_ts),
                trigger_freshness_limit_min=MAX_TRIGGER_TO_ORDER_DELAY_MIN,
                trigger_observed_at_ts=trigger_observed_ts or None,
            )
        elif EXECUTION_ENABLED:
            active_total = sum(1 for p in current_open_positions.values() if p)
            active_longs = sum(1 for (sym, d), p in current_open_positions.items() if p and d == "LONG")
            active_shorts = sum(1 for (sym, d), p in current_open_positions.items() if p and d == "SHORT")
            portfolio_cap_hit = PORTFOLIO_CAP_ENABLED and (
                active_total >= MAX_ACTIVE_TRADES
                or (direction == "LONG" and active_longs >= MAX_ACTIVE_LONGS)
                or (direction == "SHORT" and active_shorts >= MAX_ACTIVE_SHORTS)
            )
            if portfolio_cap_hit:
                stats["rejected_portfolio_cap"] += 1
                execution_result = {"status": "PORTFOLIO_CAP_REACHED", "mode": EXECUTION_MODE, "order_id": None,
                                    "error": f"active={active_total}/{MAX_ACTIVE_TRADES}, longs={active_longs}/{MAX_ACTIVE_LONGS}, shorts={active_shorts}/{MAX_ACTIVE_SHORTS}"}
                log.info("[RISK] %s %s rejected by portfolio cap: %s", direction, symbol, execution_result["error"])
            elif position_state_unknown:
                stats["blocked_by_position_state_unknown"] = stats.get("blocked_by_position_state_unknown", 0) + 1
                execution_result = {"status": "POSITION_STATE_UNKNOWN", "mode": EXECUTION_MODE, "order_id": None, "position": {}}
                log.error("[EXECUTION] %s %s blocked: exchange position state is UNKNOWN.", direction, symbol)
            elif event_id in executed_event_ids or (bx_symbol and current_open_positions.get((bx_symbol, direction))) or opposite_position_open or symbol_cooldown:
                existing_position = current_positions.get((bx_symbol, direction), {}) if bx_symbol else {}
                active_trade = None
                try:
                    active_trade = next((x for x in _load_active_trades().values() if not x.get("closed", False) and str(x.get("event_id", "")) == event_id), None)
                except Exception:
                    active_trade = None
                execution_result = {
                    "status": ("SYMBOL_COOLDOWN" if symbol_cooldown and not existing_position and not opposite_position_open and event_id not in executed_event_ids
                                else ("CONFLICTING_DIRECTION_POSITION" if opposite_position_open and not existing_position
                                      else ("ALREADY_EXECUTED_WITH_POSITION" if existing_position else "ALREADY_EXECUTED"))),
                    "mode": EXECUTION_MODE, "order_id": None, "position": existing_position,
                    "setup_used_for_protection": (active_trade or {}).get("setup", {}) if active_trade else setup,
                }
                log.info("[EXECUTION] %s (%s) - Already open/executed or blocked by cooldown.", symbol, direction)
            elif MAX_TRADES <= 0 or execution_attempts_this_cycle < MAX_TRADES:
                stats["execution_attempts"] += 1
                execution_attempts_this_cycle += 1
                attempt_limit = "unlimited" if MAX_TRADES <= 0 else str(MAX_TRADES)
                log.info("[EXECUTION] Attempt #%d/%s: %s %s (Score: %.0f, Ref: %.8g)...", execution_attempts_this_cycle, attempt_limit, direction, symbol, score, price)
                execution_result = execute_new_position(symbol=symbol, direction=direction, price=price, setup=setup, event_id=event_id, pre_entry_position_absent=bool(bx_symbol and not position_state_unknown and not current_open_positions.get((bx_symbol, direction))))
                if isinstance(execution_result, dict) and execution_result.get("trigger_age_min") is not None:
                    trigger_age_min = _safe_float(execution_result.get("trigger_age_min"), trigger_age_min)
                actual_position = execution_result.get("position", {}) if isinstance(execution_result, dict) else {}
                actual_qty_for_state = _safe_float(actual_position.get("positionAmt"), 0.0) if isinstance(actual_position, dict) else 0.0
                if actual_qty_for_state > 0:
                    _mark_local_position_state(current_open_positions, current_positions, actual_position, symbol, direction)
                    executed_event_ids.add(event_id)
                    recent_entry_ts[str(symbol).upper()] = now_ms
    
                err_str = str(execution_result.get("error", "")).lower()
                status_now = str(execution_result.get("status", ""))
                terminal_reason = _rollback_terminal_reason(status_now) or _postfill_setup_terminal_reason(
                    status_now, execution_result, actual_qty_for_state,
                )
                if terminal_reason == "EXECUTION_ROLLED_BACK":
                    log.warning(
                        "[EXECUTION] %s (%s) entry was verified rolled back; terminalizing event %s.",
                        symbol, direction, event_id,
                    )
                elif terminal_reason == "ENTRY_ROLLBACK_UNCONFIRMED":
                    log.critical(
                        "[EXECUTION] %s (%s) entry rollback is not confirmed; terminalizing event %s and retaining cleanup quarantine.",
                        symbol, direction, event_id,
                    )
                elif status_now == "PRE_ORDER_DRIFT_EXCEEDED":
                    current_fail_count = pre_order_drift_fail_counts.get(event_id, 0) + 1
                    pre_order_drift_fail_counts[event_id] = current_fail_count
                    if current_fail_count >= MAX_PRE_ORDER_DRIFT_REJECTIONS:
                        terminal_reason = "ENTRY_DRIFT_EXHAUSTED"
                        log.warning(
                            "[EXECUTION] %s (%s) pre-order drift rejected %d times; terminalizing event %s.",
                            symbol, direction, current_fail_count, event_id,
                        )
                    else:
                        log.info(
                            "[EXECUTION] %s (%s) pre-order drift rejection %d/%d for event %s; keeping event retryable.",
                            symbol, direction, current_fail_count, MAX_PRE_ORDER_DRIFT_REJECTIONS, event_id,
                        )
                elif status_now == "CROSS_EXCHANGE_DRIFT_EXCEEDED":
                    current_fail_count, exhausted = _register_cross_exchange_drift_failure(
                        event_id, cross_exchange_drift_fail_counts
                    )
                    if exhausted:
                        terminal_reason = "CROSS_EXCHANGE_DRIFT_EXHAUSTED"
                        log.warning(
                            "[EXECUTION] %s (%s) cross-exchange drift rejected %d times; terminalizing event %s.",
                            symbol, direction, current_fail_count, event_id,
                        )
                    else:
                        log.info(
                            "[EXECUTION] %s (%s) cross-exchange drift rejection %d/%d for event %s; keeping event retryable.",
                            symbol, direction, current_fail_count, MAX_CROSS_EXCHANGE_DRIFT_REJECTIONS, event_id,
                        )
                elif status_now == "ENTRY_DRIFT_EXCEEDED":
                    terminal_reason = "ENTRY_DRIFT_EXCEEDED"
                    log.warning("[EXECUTION] %s (%s) fill drift exceeded configured limit; terminalizing event %s.", symbol, direction, event_id)
                elif terminal_reason == "PROTECTION_SETUP_INVALID_ROLLED_BACK":
                    log.warning(
                        "[EXECUTION] %s (%s) post-fill protection setup was invalid but rollback was verified; terminalizing event %s.",
                        symbol, direction, event_id,
                    )
                elif status_now == "SR_4H_DIRECTIONAL_REJECTED":
                    sr_reject_reason = str(execution_result.get("error") or "SR_4H_DIRECTIONAL_REJECTED")
                    # The gate evaluates a changing market snapshot. These
                    # reasons are cycle-local vetoes; retain the event for a
                    # later fresh evaluation while its normal age limit holds.
                    if not _sr_4h_rejection_is_retryable(sr_reject_reason):
                        terminal_reason = "SR_4H_DIRECTIONAL_REJECTED"
                    stats["rejected_sr_4h_direction"] = stats.get("rejected_sr_4h_direction", 0) + 1
                    log.info("[SR_4H] %s (%s) rejected by enabled 4H Demand/Supply direction gate: %s (retryable=%s)", symbol, direction, sr_reject_reason, _sr_4h_rejection_is_retryable(sr_reject_reason))
                elif status_now == "SR_SYMBOL_UNAVAILABLE":
                    terminal_reason = "SR_SYMBOL_UNAVAILABLE"
                    stats["rejected_sr_symbol"] = stats.get("rejected_sr_symbol", 0) + 1
                    log.warning("[SR_ROOM] %s (%s) no active Binance USDⓈ-M Futures contract; terminalizing event %s: %s", symbol, direction, event_id, execution_result.get("error"))
                elif status_now == "SR_DATA_UNAVAILABLE":
                    current_fail_count = sr_data_fail_counts.get(event_id, 0) + 1
                    sr_data_fail_counts[event_id] = current_fail_count
                    stats["rejected_sr_data"] = stats.get("rejected_sr_data", 0) + 1
                    if current_fail_count >= MAX_SR_DATA_REJECTIONS:
                        terminal_reason = "SR_DATA_EXHAUSTED"
                        log.warning("[SR_ROOM] %s (%s) S/R data failure %d/%d; terminalizing event %s.", symbol, direction, current_fail_count, MAX_SR_DATA_REJECTIONS, event_id)
                    else:
                        log.info("[SR_ROOM] %s (%s) S/R data failure %d/%d; event remains retryable.", symbol, direction, current_fail_count, MAX_SR_DATA_REJECTIONS)
                elif status_now == "SR_ROOM_REJECTED":
                    sr_room_reason = str(execution_result.get("error") or status_now)
                    if not _sr_room_rejection_is_retryable(sr_room_reason):
                        terminal_reason = status_now
                    stats["rejected_sr_room"] = stats.get("rejected_sr_room", 0) + 1
                    log.info(
                        "[SR_ROOM] %s (%s) rejected by S/R rule: %s (retryable=%s)",
                        symbol, direction, sr_room_reason,
                        _sr_room_rejection_is_retryable(sr_room_reason),
                    )
                elif status_now == "SR_ROOM_POST_FILL_REJECTED":
                    terminal_reason = status_now
                    stats["rejected_sr_room"] = stats.get("rejected_sr_room", 0) + 1
                    log.info("[SR_ROOM] %s (%s) post-fill opposing-zone room failed: %s", symbol, direction, execution_result.get("error"))
                elif _market_entry_outcome_unknown(execution_result):
                    # A MARKET entry whose exchange outcome is genuinely UNKNOWN
                    # must never be retried as a fresh signal on a later cycle: the
                    # original order may have been accepted while its ACK was lost.
                    # Reconciliation will adopt/track any position that eventually
                    # appears; a new market entry requires a new, independently
                    # validated event.
                    terminal_reason = "MARKET_ENTRY_OUTCOME_UNKNOWN"
                    log.critical(
                        "[EXECUTION] %s (%s) MARKET entry outcome is UNKNOWN; terminalizing event %s to prevent a duplicate entry. ",
                        symbol, direction, event_id,
                    )
                elif err_str in {"contract_unavailable", "contract_not_found"} or "contract_unavailable" in err_str:
                    terminal_reason = "BINGX_CONTRACT_UNAVAILABLE"
                    stats["rejected_bingx_contract"] = stats.get("rejected_bingx_contract", 0) + 1
                    log.warning("[EXECUTION] %s (%s) BingX contract disappeared/closed after preflight; terminalizing event %s.", symbol, direction, event_id)
                elif execution_result.get("bingx_code") == 101481 or "clientorderid unique check failed" in err_str or "clientorderid has already been used" in err_str:
                    terminal_reason = "CLIENT_ORDER_ID_ALREADY_USED"
                    log.warning("[EXECUTION] %s (%s) clientOrderId already used on exchange; terminalizing event %s.", symbol, direction, event_id)
                elif execution_result.get("bingx_code") == 101400 and ("clientorderid" in err_str or "duplicate" in err_str):
                    terminal_reason = "CLIENT_ORDER_ID_ALREADY_USED"
                    log.warning("[EXECUTION] %s (%s) 101400 reported a duplicate clientOrderId; terminalizing event %s.", symbol, direction, event_id)
                elif execution_result.get("bingx_code") == 101400 and "suspend" in err_str:
                    terminal_reason = "SYMBOL_SUSPENDED"
                    log.warning("[EXECUTION] %s (%s) pair suspended on exchange; terminalizing event %s.", symbol, direction, event_id)
                elif "multi_tp_not_supported" in err_str:
                    terminal_reason = "MULTI_TP_NOT_REACHABLE"
                    stats["rejected_single_tp"] += 1
                    log.warning("[EXECUTION] %s (%s) cannot support two TP legs at configured leverage; terminalizing event %s.", symbol, direction, event_id)
                elif _preflight_minimum_terminal_reason(err_str) == "MIN_QTY_NOT_REACHABLE":
                    terminal_reason = "MIN_QTY_NOT_REACHABLE"
                    log.warning("[EXECUTION] %s (%s) min_qty not met at configured leverage; terminalizing event %s to prevent slot burn.", symbol, direction, event_id)
                elif _preflight_minimum_terminal_reason(err_str) == "MIN_NOTIONAL_NOT_REACHABLE":
                    terminal_reason = "MIN_NOTIONAL_NOT_REACHABLE"
                    log.warning("[EXECUTION] %s (%s) exchange minimum notional not reachable at configured margin/leverage; terminalizing event %s.", symbol, direction, event_id)
    
                if terminal_reason:
                    executed_event_ids.add(event_id)
                    terminal_event_ids.add(event_id)
                    record_trade({
                        "record_type": "EVENT_TERMINAL",
                        "event_id": event_id,
                        "symbol": symbol,
                        "direction": direction,
                        "event_type": ev.get("event_type"),
                        "reason": terminal_reason,
                        "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                    })
    
                actual_entry_raw = _safe_float(
                    actual_position.get("avgPrice", 0) or actual_position.get("entryPrice", 0),
                    0.0,
                )
                actual_entry = actual_entry_raw if actual_entry_raw > 0 else None
                actual_qty = actual_position.get("positionAmt")
                execution_quality = execution_result.get("execution_quality", {}) if isinstance(execution_result, dict) else {}
    
                execution_status = str(execution_result.get("status", ""))
                confirmed_trade = execution_status in {
                    "opened_protected",
                    "opened_protection_check_required",
                    "opened_protection_failed",
                } and actual_qty_for_state > 0
                record_trade(
                    {
                        "record_type": "TRADE_OPEN" if confirmed_trade else "EXECUTION_ATTEMPT",
                        "trade_id": "TR_" + hashlib.sha256(str(event_id).encode("utf-8")).hexdigest()[:24].upper(),
                        "candidate_id": candidate_id,
                        "event_id": event_id,
                        "symbol": symbol,
                        "direction": direction,
                        "signal": {
                            "event_type": ev.get("event_type"),
                            "timeframe": ev.get("timeframe"),
                            "signal_price": price,
                            "score": score,
                            "detected_at_ts": ev.get("timestamps", {}).get("detected_at_ts"),
                            "event_fact": ev.get("event_fact", {}),
                        },
                        "execution": {
                            "requested_price": price,
                            "signal_price": price,
                            "pre_order_reference_price": ((execution_result.get("open_result") or {}).get("order_reference_price") if isinstance(execution_result.get("open_result"), dict) else None),
                            "actual_entry_price": actual_entry,
                            "actual_qty": actual_qty,
                            "order_id": execution_result.get("order_id"),
                            "status": execution_result.get("status"),
                            "slippage_pct": execution_quality.get("slippage_pct"),
                            "signal_to_fill_drift_pct": execution_quality.get("slippage_pct"),
                            "adverse_slippage_pct": execution_quality.get("adverse_slippage_pct"),
                            "signal_to_order_drift_pct": execution_quality.get("signal_to_order_drift_pct"),
                            "execution_slippage_pct": execution_quality.get("execution_slippage_pct"),
                            "adverse_execution_slippage_pct": execution_quality.get("adverse_execution_slippage_pct"),
                            "entry_notional_usdt": execution_result.get("notional_usdt"),
                            "leverage": execution_result.get("leverage"),
                            "planned_risk_usdt": execution_result.get("planned_risk_usdt"),
                            "contract_metadata": (
                                ((execution_result.get("open_result") or {}).get("contract_metadata") if isinstance(execution_result.get("open_result"), dict) else None)
                                or ((execution_result.get("setup_used_for_protection") or {}).get("contract_metadata") if isinstance(execution_result.get("setup_used_for_protection"), dict) else None)
                                or ((execution_result.get("tp_preflight") or {}).get("contract_metadata") if isinstance(execution_result.get("tp_preflight"), dict) else None)
                            ),
                            "tp_preflight": execution_result.get("tp_preflight") or (
                                (execution_result.get("open_result") or {}).get("tp_preflight") if isinstance(execution_result.get("open_result"), dict) else None
                            ),
                            "trigger_delay_min": ((setup.get("trigger") or {}).get("trigger_delay_min")),
                            "signal_to_trigger_drift_pct": ((setup.get("trigger") or {}).get("signal_to_trigger_drift_pct")),
                        },
                        "score": score,
                        "event_type": ev.get("event_type"),
                        "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
                        "result": execution_result,
                        # A confirmed TRADE_OPEN must preserve the exact setup
                        # recalculated from the actual fill, including effective
                        # TP mode/levels and any post-fill SR context. Rejected
                        # execution attempts keep the pre-order setup because no
                        # fill-derived setup exists.
                        "setup": (execution_result.get("setup_used_for_protection") or setup) if confirmed_trade else setup,
                        "planned_metrics": {
                            "target_rr": (execution_result.get("setup_used_for_protection") or setup).get("target_rr"),
                            "planned_weighted_rr": (execution_result.get("setup_used_for_protection") or setup).get("planned_weighted_rr"),
                            "effective_weighted_rr": (execution_result.get("setup_used_for_protection") or setup).get("effective_weighted_rr"),
                            "tp_mode": (execution_result.get("setup_used_for_protection") or setup).get("tp_mode"),
                            "effective_tp_levels": (execution_result.get("setup_used_for_protection") or setup).get("effective_tp_levels", []),
                            "realized_rr": None,
                        },
                    }
                )
    
                status = str(execution_result.get("status", ""))
                if status in {"opened_protected", "opened_protection_check_required", "opened_protection_failed"}:
                    if status in {"opened_protected", "opened_protection_check_required"} or actual_qty_for_state > 0:
                        stats["trades"] += 1
                        opened_trades_this_cycle += 1
    
                    try:
                        protection = execution_result.get("protection", {})
                        register_active_trade(
                            event_id=event_id,
                            symbol=symbol,
                            name=getattr(r, "name", None) or symbol,
                            direction=direction,
                            entry_price=float(execution_result.get("position", {}).get("avgPrice", price) or price),
                            qty=float(execution_result.get("position", {}).get("positionAmt", 0) or 0),
                            tp_orders=protection.get("tp_orders", []),
                            sl_result=protection.get("sl_result", {}),
                            event_type=ev.get("event_type", ""),
                            timeframe=ev.get("timeframe") or setup.get("event_timeframe") or setup.get("timeframe") or "1h",
                            coinalyze_row=r,
                            score=score,
                            setup=execution_result.get("setup_used_for_protection", setup),
                            requested_entry_price=_safe_float((execution_result.get("open_result") or {}).get("order_reference_price"), price) if isinstance(execution_result.get("open_result"), dict) else price,
                            entry_ts_ms=execution_result.get("fill_ts_ms"),
                            tp_repair_state=str(protection.get("tp_repair_state") or ("attempted" if protection.get("tp_orders") else "unknown")),
                            manual_exit_order_id=(
                                str((protection.get("emergency_close") or {}).get("order_id"))
                                if isinstance(protection.get("emergency_close"), dict)
                                and str((protection.get("emergency_close") or {}).get("status", "")).lower() == "closed"
                                and (protection.get("emergency_close") or {}).get("order_id") not in (None, "")
                                else None
                            ),
                        )
                    except Exception as exc:
                        log.error("[TRACKER] Registration error for %s: %s", symbol, exc)
            else:
                execution_result = {"status": "TRADE_LIMIT_REACHED", "mode": EXECUTION_MODE, "order_id": None}
                log.info("[EXECUTION] %s %s skipped: execution-attempt cycle limit reached (%d/%d).", direction, symbol, execution_attempts_this_cycle, MAX_TRADES)
    
        elif not EXECUTION_ENABLED:
            execution_result = {"status": "DISABLED", "mode": EXECUTION_MODE, "order_id": None}
            log.info("[EXECUTION] %s %s skipped: EXECUTION_ENABLED is false.", direction, symbol)

        _log_execution_skip(
            symbol=symbol,
            direction=direction,
            event_id=event_id,
            execution_result=execution_result,
            trigger_age_min=trigger_age_min,
            trigger_bar_ts=trigger_bar_ts,
        )

        telegram_setup = execution_result.get("setup_used_for_protection") if isinstance(execution_result, dict) else None
        if not isinstance(telegram_setup, dict):
            telegram_setup = setup
        msg = format_signal(
            ev,
            setup=telegram_setup,
            coinalyze_row=r,
            execution=execution_result,
            score=score,
        )

        is_real_execution = execution_result.get("status") in {
            "opened_protected",
            "opened",
            "opened_protection_check_required",
            "opened_protection_failed",
            "ALREADY_EXECUTED_WITH_POSITION",
        }

        telegram_already_sent = event_id in telegram_sent_event_ids
        sent = False
        if is_real_execution and not telegram_already_sent and event_id not in telegram_attempted_this_cycle:
            try:
                sent = bool(send_tg(msg))
            except Exception as exc:
                sent = False
                log.error("[TELEGRAM] Exception while sending %s %s (%s): %s", direction, symbol, event_id, exc)
            if sent:
                telegram_sent_event_ids.add(event_id)
                log.info("[TELEGRAM] Notification sent for %s %s (%s).", direction, symbol, event_id)
            else:
                log.error("[TELEGRAM] Notification NOT sent for %s %s (%s); will retry on a later cycle.", direction, symbol, event_id)

        record_action(
            _journal_safe({
                "record_type": "CANDIDATE_EXECUTION_RESULT",
                "candidate_id": candidate_id,
                "event_id": event_id,
                "symbol": symbol,
                "direction": direction,
                "score": score,
                "event_type": ev.get("event_type"),
                "timeframe": ev.get("timeframe"),
                "telegram_sent": bool(sent),
                "telegram_required": bool(is_real_execution),
                "telegram_attempted": bool(is_real_execution and event_id not in telegram_attempted_this_cycle),
                "execution_status": execution_result.get("status"),
                "error": execution_result.get("error"),
                "execution_quality": execution_result.get("execution_quality") if isinstance(execution_result.get("execution_quality"), dict) else None,
                "protection": execution_result.get("protection") if isinstance(execution_result.get("protection"), dict) else None,
                "entry_context": setup.get("entry_context") if isinstance(setup.get("entry_context"), dict) else None,
                "trigger": setup.get("trigger") if isinstance(setup.get("trigger"), dict) else None,
                "setup": setup,
                "sr_room": execution_result.get("sr_room") if isinstance(execution_result.get("sr_room"), dict) else None,
                "ts": int(pd.Timestamp.utcnow().timestamp() * 1000),
            })
        )
        _record_candidate_decision(
            candidate_id=candidate_id, event_id=event_id, symbol=symbol, direction=direction,
            event_type=str(ev.get("event_type", "")), timeframe=str(ev.get("timeframe", "")),
            stage="EXECUTION", decision="RESULT", reason=str(execution_result.get("status", "UNKNOWN")),
            evaluation_ts=int(pd.Timestamp.utcnow().timestamp() * 1000),
            execution_status=execution_result.get("status"), error=execution_result.get("error"),
            execution_quality=_journal_safe(execution_result.get("execution_quality")),
            protection=_journal_safe(execution_result.get("protection")),
        )

    # The initial cache snapshot is written before candidate evaluation so a
    # failed cycle can recover safely. Candidate processing can append new
    # EVENT_TERMINAL rows afterwards; commit the cleaned cache again so the
    # persisted derived state agrees with the durable terminal journal at rest.
    cached_count_before_cleanup = len(event_cache)
    event_cache = _persist_terminal_filtered_event_cache(event_cache, terminal_event_ids)
    removed_terminal_count = cached_count_before_cleanup - len(event_cache)
    if removed_terminal_count > 0:
        stats["cached_events"] = len(event_cache)
        log.info("[EVENT_CACHE] removed %d newly terminal event(s) from persisted cache", removed_terminal_count)

    try:
        append_shadow_health(events_path=EVENTS, health_path=HEALTH, trades_path=TRADES, divergence_shadow_path=DIVERGENCE_SHADOW_STATE, cycle_stats=stats)
    except Exception as exc:
        log.error("[SHADOW] Health snapshot error: %s", exc)

    for tf_name, tf_rec in sorted(stats.get("by_timeframe", {}).items()):
        log.info("[TF_STATS] %s %s", tf_name.upper(), " ".join(f"{k}={v}" for k, v in tf_rec.items()))

    log.info("[SUMMARY] [SCAN_ERRORS_BY_STAGE] %s", stats.get("scan_errors_by_stage", {}))
    log.info("[ADMISSION] SHORT_REVERSAL_C1_OR_C6 evaluations=%s", stats.get("admission_counts", {}))

    summary_str = " ".join(f"{k}={v}" for k, v in stats.items())
    log.info("[SUMMARY] [FORENSIC_SUMMARY] %s", summary_str)
    log.info("[SUMMARY] [ENGINE_SUMMARY] opened_trades_this_cycle=%d execution_attempts_this_cycle=%d %s", opened_trades_this_cycle, execution_attempts_this_cycle, summary_str)
    _finish_kline_request_cache_cycle()
    log.info("========== [ENGINE] CYCLE END: opened_trades_this_cycle=%d execution_attempts_this_cycle=%d ==========", opened_trades_this_cycle, execution_attempts_this_cycle)


if __name__ == "__main__":
    main()
