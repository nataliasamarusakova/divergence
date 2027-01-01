# bingx.py

from __future__ import annotations

from contextvars import ContextVar
import hashlib
import hmac
import json
import logging
import math
import os
import re
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from decimal import (
    Decimal,
    InvalidOperation,
    ROUND_DOWN,
    ROUND_FLOOR,
    ROUND_HALF_UP,
)
from typing import Any

from event_engine.paths import DATA_DIR
from urllib.parse import urlencode, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger("event_engine.bingx")


class BingXRateLimitError(RuntimeError):
    """A BingX rate-limit response that must not be blind-retried.

    ``retry_after_ms`` is the server-provided absolute retry timestamp when
    BingX includes one in the error message.
    """

    def __init__(self, message: str, *, code: int | str | None = None, retry_after_ms: int | None = None):
        super().__init__(message)
        self.code = code
        self.retry_after_ms = retry_after_ms

API_KEY = os.environ.get("BINGX_API_KEY", "").strip()
SECRET_KEY = os.environ.get("BINGX_SECRET_KEY", "").strip()
BASE_URL = os.environ.get("BINGX_BASE_URL", "https://open-api-vst.bingx.com").rstrip("/")
MARGIN_USDT = float(os.environ.get("BINGX_MARGIN_USDT", "1"))
REQUIRE_MULTI_TP = os.environ.get("REQUIRE_MULTI_TP", os.environ.get("REJECT_SINGLE_TP", "false")).strip().lower() == "true"
MIN_EFFECTIVE_WEIGHTED_RR = max(0.0, float(os.environ.get("MIN_EFFECTIVE_WEIGHTED_RR", "0.74")))
LEVERAGE = int(os.environ.get("BINGX_LEVERAGE", "10"))
MAX_LEVERAGE = int(os.environ.get("BINGX_MAX_LEVERAGE", "10"))

SYMBOL_MAP = {}
try:
    SYMBOL_MAP = json.loads(os.environ.get("BINGX_SYMBOL_MAP", "{}"))
except Exception:
    SYMBOL_MAP = {}

CONTRACTS_PATH = "/openApi/swap/v2/quote/contracts"
KLINE_PATH = "/openApi/swap/v3/quote/klines"
LIVE_PRICE_PATH = "/openApi/swap/v1/ticker/price"
ORDER_PATH = "/openApi/swap/v2/trade/order"
POSITION_PATH = os.environ.get("BINGX_POSITIONS_PATH", "/openApi/swap/v2/user/positions")
LEVERAGE_PATH = "/openApi/swap/v2/trade/leverage"
OPEN_ORDERS_PATH = "/openApi/swap/v2/trade/openOrders"
OPEN_ORDERS_COOLDOWN_STATE_PATH = Path(
    os.environ.get(
        "BINGX_OPEN_ORDERS_COOLDOWN_PATH",
        str(DATA_DIR / "bingx_open_orders_cooldown.json"),
    )
)
OPEN_ORDERS_COOLDOWN_FALLBACK_SEC = 900.0
_OPEN_ORDERS_COOLDOWN_UNTIL_MS = 0
_OPEN_ORDERS_COOLDOWN_REASON = ""
FILL_HISTORY_PATH = "/openApi/swap/v2/trade/fillHistory"
INCOME_HISTORY_PATH = "/openApi/swap/v2/user/income"
# BingX can return temporary service-busy errors inside an HTTP-200 envelope.
# Automatic replay is permitted only for signed GET requests, never order writes.
TRANSIENT_READ_API_CODES = frozenset({100500, 100503, 110500})

# 109500 is not a generic "retry now" error. BingX may attach an absolute
# unblock timestamp; keep independent per-endpoint-class deadlines so a busy
# cashflow/openOrders endpoint cannot suppress positions, order lookups, or protection.
_109500_READ_COOLDOWNS: dict[str, dict[str, Any]] = {}
_109500_COOLDOWNS_LOADED = False
_109500_COOLDOWN_STATE_PATH = Path(os.environ.get(
    "BINGX_109500_COOLDOWN_STATE_PATH", str(DATA_DIR / "bingx_109500_read_cooldowns.json")
))

def _load_109500_read_cooldowns() -> None:
    global _109500_COOLDOWNS_LOADED
    if _109500_COOLDOWNS_LOADED:
        return
    _109500_COOLDOWNS_LOADED = True
    try:
        if _109500_COOLDOWN_STATE_PATH.exists():
            state = json.loads(_109500_COOLDOWN_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(state, dict) and state.get("base_url", BASE_URL) == BASE_URL:
                rows = state.get("classes")
                if isinstance(rows, dict):
                    for key in ("positions", "protection", "order_lookup", "cashflow", "general"):
                        value = rows.get(key)
                        if isinstance(value, dict):
                            _109500_READ_COOLDOWNS[key] = {
                                "count": max(0, int(_safe_float(value.get("count"), 0))),
                                "until_ms": max(0, int(_safe_float(value.get("until_ms"), 0))),
                                "reason": str(value.get("reason") or "")[:300],
                            }
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        log.warning("[BINGX] Could not load persisted 109500 endpoint-class cooldown state")

def _persist_109500_read_cooldowns() -> None:
    try:
        path = _109500_COOLDOWN_STATE_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"base_url": BASE_URL, "classes": _109500_READ_COOLDOWNS}, ensure_ascii=False, indent=2)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        log.warning("[BINGX] Could not persist 109500 endpoint-class cooldown state: %s", exc)

def _read_api_class(path: str) -> str:
    if path == POSITION_PATH:
        return "positions"
    if path == OPEN_ORDERS_PATH:
        return "protection"
    if path == ORDER_PATH:
        return "order_lookup"
    if path in {INCOME_HISTORY_PATH, FILL_HISTORY_PATH}:
        return "cashflow"
    return "general"

def _retry_after_timestamp_ms(message: Any) -> int | None:
    match = re.search(r"can\s+retry\s+after\s+time\s*:\s*(\d{10,})", str(message or ""), re.IGNORECASE)
    if not match:
        return None
    try:
        value = int(match.group(1))
    except (TypeError, ValueError, OverflowError):
        return None
    if value < 100_000_000_000:
        value *= 1000
    return value if value > 0 else None

def _record_109500_read_failure(api_class: str, message: Any) -> int:
    now_ms = int(time.time() * 1000)
    state = _109500_READ_COOLDOWNS.setdefault(api_class, {"count": 0, "until_ms": 0, "reason": ""})
    state["count"] = int(state.get("count", 0)) + 1
    server_deadline = _retry_after_timestamp_ms(message)
    fallback_delay_ms = min(60_000, 1_000 * (2 ** min(state["count"] - 1, 6)))
    deadline = max(now_ms + 250, server_deadline or (now_ms + fallback_delay_ms))
    state["until_ms"] = deadline
    state["reason"] = str(message or "BingX 109500 service busy")[:300]
    _persist_109500_read_cooldowns()
    return deadline

def _clear_109500_read_failure(api_class: str) -> None:
    if _109500_READ_COOLDOWNS.pop(api_class, None) is not None:
        _persist_109500_read_cooldowns()

POSITION_MODE_PATH = "/openApi/swap/v1/positionSide/dual"
POSITION_MODE = os.environ.get("BINGX_POSITION_MODE", "HEDGE").strip().upper()

CACHE = {
    "ts": 0.0,
    "data": {},
    "by_display_name": {},
}
TTL = 3600
SERVER_TIME_OFFSET_MS = 0

# Provider aliases that are part of the bot's established market-data contract.
# Keep these shared by reconciliation and cashflow matching rather than letting
# the same instrument normalize differently in separate subsystems.
_KNOWN_CONTRACT_SYMBOL_ALIASES = {
    "LIT": "LIGHTER-USDT",
    "LITUSDT": "LIGHTER-USDT",
    "LIT-USDT": "LIGHTER-USDT",
}

# Live-price requests are used by the tracker and by execution sizing. A bad
# symbol must never be allowed to fan out into repeated invalid requests that
# trigger BingX's 109429 temporary restriction. Keep this protection local to
# the current process; a fresh engine cycle re-validates the live endpoint.
LIVE_PRICE_INVALID_SYMBOL_COOLDOWN_SEC = max(30.0, float(os.environ.get("BINGX_LIVE_PRICE_INVALID_SYMBOL_COOLDOWN_SEC", "900")))
LIVE_PRICE_RATE_LIMIT_FALLBACK_SEC = max(30.0, float(os.environ.get("BINGX_LIVE_PRICE_RATE_LIMIT_FALLBACK_SEC", "900")))
_LIVE_PRICE_INVALID_UNTIL: dict[str, float] = {}
_LIVE_PRICE_COOLDOWN_UNTIL = 0.0

SESSION = requests.Session()
# BingX traffic must remain direct. The Binance userspace WireProxy is deliberately
# scoped to BinanceMarketClient; inheriting HTTP(S)_PROXY/ALL_PROXY from the host
# would silently route signed exchange traffic through an unrelated proxy.
SESSION.trust_env = False
# Fast-fail session used by reconciliation/health-sensitive GETs. It deliberately
# has no urllib3 retry adapter so a single stalled request cannot consume several
# consecutive 10-second retry windows before the reconciliation loop can continue.
FAST_SESSION = requests.Session()
FAST_SESSION.trust_env = False

_adapter = HTTPAdapter(
    pool_connections=20,
    pool_maxsize=20,
    max_retries=Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    ),
)
SESSION.mount("https://", _adapter)
SESSION.mount("http://", _adapter)


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Parse a finite numeric value without allowing malformed API fields to raise.

    ``open_market`` uses this while resolving an acknowledgement whose order ID is
    missing. Keeping the helper local to the exchange client prevents a malformed
    executed-quantity field from raising NameError before the live-position safety
    path can run.
    """
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if math.isfinite(parsed) else default


def _sign(params: dict[str, Any]) -> str:
    qs = urlencode(params)
    return hmac.new(SECRET_KEY.encode(), qs.encode(), hashlib.sha256).hexdigest()


def _apply_request_timestamp(params: dict[str, Any]) -> None:
    params.pop("signature", None)
    params["timestamp"] = str(int(time.time() * 1000) + SERVER_TIME_OFFSET_MS)
    params["signature"] = _sign(params)


def _update_server_time_offset(response: requests.Response) -> bool:
    global SERVER_TIME_OFFSET_MS
    date_header = response.headers.get("Date")
    if not date_header:
        return False
    try:
        server_ms = int(parsedate_to_datetime(date_header).timestamp() * 1000)
    except (TypeError, ValueError, OverflowError):
        return False

    local_ms = int(time.time() * 1000)
    SERVER_TIME_OFFSET_MS = server_ms - local_ms
    log.warning("[BINGX] Time sync offset_ms=%d", SERVER_TIME_OFFSET_MS)
    return True


def _parse_open_orders_unblock_ms(message: object) -> int | None:
    """Parse BingX's absolute endpoint cooldown timestamp when supplied."""
    text = str(message or "")
    match = re.search(
        r"(?:unblocked\s+after|retry\s+after\s+time\s*:)[\s:=]*(\d{13})",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError, OverflowError):
        return None


def _read_open_orders_cooldown(now_ms: int | None = None) -> tuple[int, str] | None:
    """Load the openOrders cooldown; corrupt persistent state fails closed."""
    global _OPEN_ORDERS_COOLDOWN_UNTIL_MS, _OPEN_ORDERS_COOLDOWN_REASON
    now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    until_ms = int(_OPEN_ORDERS_COOLDOWN_UNTIL_MS or 0)
    reason = _OPEN_ORDERS_COOLDOWN_REASON
    path = OPEN_ORDERS_COOLDOWN_STATE_PATH
    if path.exists():
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(state, dict):
                raise ValueError(f"invalid_root_type:{type(state).__name__}")
            if state.get("base_url", BASE_URL) == BASE_URL:
                if "cooldown_until_ms" not in state:
                    raise ValueError("missing_cooldown_until_ms")
                raw_until = state.get("cooldown_until_ms", 0)
                if isinstance(raw_until, bool):
                    raise ValueError("invalid_cooldown_timestamp:boolean")
                stored_until = int(raw_until or 0)
                if stored_until < 0 or (raw_until not in (None, "", 0, "0") and str(stored_until) != str(raw_until)):
                    raise ValueError(f"invalid_cooldown_timestamp:{raw_until!r}")
                if stored_until > until_ms:
                    until_ms = stored_until
                    reason = str(state.get("reason") or reason or "BingX code 100410")
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, OverflowError) as exc:
            fallback_ms = now_ms + int(max(60.0, OPEN_ORDERS_COOLDOWN_FALLBACK_SEC) * 1000)
            backup = path.with_name(f"{path.name}.corrupt.{time.time_ns()}")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, backup)
                quarantined = True
            except OSError as quarantine_exc:
                quarantined = False
                log.critical("[BINGX] Corrupt openOrders cooldown could not be quarantined; fail-closed cooldown is process-local: %s", quarantine_exc)
            until_ms = max(until_ms, fallback_ms)
            reason = f"corrupt cooldown state; conservative fallback: {type(exc).__name__}: {exc}"
            _OPEN_ORDERS_COOLDOWN_UNTIL_MS = until_ms
            _OPEN_ORDERS_COOLDOWN_REASON = reason
            if quarantined:
                if _persist_open_orders_cooldown(until_ms, reason):
                    log.error("[BINGX] Corrupt openOrders cooldown quarantined at %s; endpoint blocked until %d", backup, until_ms)
                else:
                    try:
                        os.replace(backup, path)
                    except OSError as restore_exc:
                        log.critical("[BINGX] Could not restore corrupt cooldown after failed persistence; backup remains at %s: %s", backup, restore_exc)
    if until_ms > now_ms:
        _OPEN_ORDERS_COOLDOWN_UNTIL_MS = until_ms
        _OPEN_ORDERS_COOLDOWN_REASON = reason
        return until_ms, reason
    if until_ms:
        _OPEN_ORDERS_COOLDOWN_UNTIL_MS = 0
        _OPEN_ORDERS_COOLDOWN_REASON = ""
        try:
            state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            if not isinstance(state, dict) or state.get("base_url", BASE_URL) == BASE_URL:
                path.unlink(missing_ok=True)
        except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return None


def _persist_open_orders_cooldown(until_ms: int, reason: str) -> bool:
    """Persist a rate-limit deadline atomically so the next workflow run respects it."""
    global _OPEN_ORDERS_COOLDOWN_UNTIL_MS, _OPEN_ORDERS_COOLDOWN_REASON
    _OPEN_ORDERS_COOLDOWN_UNTIL_MS = max(int(until_ms), int(_OPEN_ORDERS_COOLDOWN_UNTIL_MS or 0))
    _OPEN_ORDERS_COOLDOWN_REASON = str(reason or "BingX code 100410")
    path = OPEN_ORDERS_COOLDOWN_STATE_PATH
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump({
                "base_url": BASE_URL,
                "endpoint": OPEN_ORDERS_PATH,
                "cooldown_until_ms": _OPEN_ORDERS_COOLDOWN_UNTIL_MS,
                "reason": _OPEN_ORDERS_COOLDOWN_REASON,
                "updated_at_ms": int(time.time() * 1000),
            }, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        try:
            directory_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
        return True
    except OSError as exc:
        log.warning("[BINGX] Could not persist openOrders rate-limit cooldown: %s", exc)
        return False


def _clear_open_orders_cooldown() -> None:
    global _OPEN_ORDERS_COOLDOWN_UNTIL_MS, _OPEN_ORDERS_COOLDOWN_REASON
    _OPEN_ORDERS_COOLDOWN_UNTIL_MS = 0
    _OPEN_ORDERS_COOLDOWN_REASON = ""
    try:
        state = json.loads(OPEN_ORDERS_COOLDOWN_STATE_PATH.read_text(encoding="utf-8")) if OPEN_ORDERS_COOLDOWN_STATE_PATH.exists() else {}
        if not isinstance(state, dict) or state.get("base_url", BASE_URL) == BASE_URL:
            OPEN_ORDERS_COOLDOWN_STATE_PATH.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass


# Scoped to execute_new_position; no deadline on protection or close orders.
entry_guard = ContextVar("entry_guard", default=None)


def _entry_expired():
    check = entry_guard.get()
    return check() if check is not None else None


def _request(
    method: str,
    path: str,
    params: dict[str, Any] | None = None,
    signed: bool = True,
    *,
    timeout_sec: float | None = None,
    retryable: bool = True,
    response_metadata: dict[str, Any] | None = None,
    close_connection: bool = False,
):
    is_open_orders = method.upper() == "GET" and path == OPEN_ORDERS_PATH
    if is_open_orders:
        cooldown = _read_open_orders_cooldown()
        if cooldown is not None:
            until_ms, reason = cooldown
            if isinstance(response_metadata, dict):
                response_metadata.clear()
                response_metadata.update({
                    "http_status": None, "endpoint": path, "method": method.upper(),
                    "transport": "local_cooldown", "local_cooldown": True,
                })
            return {
                "code": 100410,
                "msg": f"The endpoint trigger frequency limit rule is currently in the disabled period and will be unblocked after {until_ms}",
                "retry_after_ms": until_ms,
                "local_cooldown": True,
                "cooldown_reason": reason,
            }

    api_class = _read_api_class(path) if signed and method.upper() == "GET" else None
    if api_class:
        _load_109500_read_cooldowns()
        cooldown_state = _109500_READ_COOLDOWNS.get(api_class)
        if isinstance(cooldown_state, dict):
            until_ms = int(cooldown_state.get("until_ms", 0) or 0)
            now_ms = int(time.time() * 1000)
            if until_ms > now_ms:
                if isinstance(response_metadata, dict):
                    response_metadata.clear()
                    response_metadata.update({
                        "http_status": None, "endpoint": path, "method": method.upper(),
                        "transport": "local_109500_cooldown", "local_cooldown": True,
                        "api_class": api_class, "retry_after_ms": until_ms,
                    })
                return {
                    "code": 109500, "msg": "local endpoint-class cooldown active",
                    "retry_after_ms": until_ms, "local_cooldown": True,
                    "api_class": api_class, "cooldown_reason": cooldown_state.get("reason"),
                }
            # Deadline elapsed: permit exactly one normal request as the probe.
            cooldown_state["until_ms"] = 0

    base_params = dict(params or {})
    try:
        request_timeout = float(timeout_sec) if timeout_sec is not None else float(os.environ.get("BINGX_HTTP_TIMEOUT_SEC", "10"))
    except (TypeError, ValueError):
        request_timeout = 10.0
    request_timeout = max(1.0, min(request_timeout, 60.0))
    signed_retryable_get = bool(signed and method.upper() == "GET" and retryable)
    # urllib3 retries replay the original query string and therefore the same
    # timestamp/signature. Signed requests always use FAST_SESSION; safe GET
    # retries are performed below at the application layer with a fresh nonce.
    session = FAST_SESSION if signed or not retryable else SESSION
    headers = {"Connection": "close"} if close_connection else {}
    timestamp_retry_used = False
    http_retry_count = 0
    api_retry_count = 0
    api_retry_codes: list[int] = []
    max_signed_get_http_retries = 3
    max_signed_get_api_retries = 2

    if signed:
        if not API_KEY or not SECRET_KEY:
            return {"code": -1, "msg": "missing BingX credentials"}
        headers["X-BX-APIKEY"] = API_KEY

    while True:
        request_params = dict(base_params)
        if signed:
            _apply_request_timestamp(request_params)

        if (method.upper() == "POST" and path == ORDER_PATH
                and request_params.get("type") == "MARKET"
                and not request_params.get("reduceOnly") and entry_guard.get() is not None):
            blocked = _entry_expired()
            if blocked:
                return {"code": "LOCAL_TRIGGER_REJECTED", "msg": blocked}
        request_started = time.monotonic()
        response = None
        try:
            response = session.request(
                method=method,
                url=BASE_URL + path,
                params=request_params,
                headers=headers,
                timeout=request_timeout,
                # Signed requests contain an API key header and a signature in
                # the query string. Never let requests replay either at a host
                # selected by a 3xx Location response.
                allow_redirects=False,
            )
            status_raw = getattr(response, "status_code", None)
            try:
                status_code = int(status_raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("BingX response has no valid HTTP status") from exc
            is_http_success = 200 <= status_code < 300
            if isinstance(response_metadata, dict):
                response_metadata.clear()
                response_metadata.update({
                    "http_status": status_code,
                    "http_error": not is_http_success,
                    "endpoint": path,
                    "method": method.upper(),
                    "request_host": urlparse(BASE_URL).netloc,
                    "response_content_type": str(response.headers.get("Content-Type") or "")[:120],
                })
            payload = response.json()
            if isinstance(response_metadata, dict):
                response_metadata["request_elapsed_ms"] = int((time.monotonic() - request_started) * 1000)
                if api_retry_count:
                    response_metadata["transient_api_retry_count"] = api_retry_count
                    response_metadata["transient_api_retry_codes"] = list(api_retry_codes)
        except Exception as exc:
            # A proxy/gateway may return HTML or another non-JSON body for a
            # retryable HTTP response. That path must still use the bounded
            # signed-GET retry policy below; otherwise response.json() would
            # abort before a fresh timestamp/signature can be generated. Never
            # apply this retry to POST/DELETE or to a successful HTTP response
            # with malformed JSON.
            try:
                failed_status = int(getattr(response, "status_code", 0)) if response is not None else 0
            except (TypeError, ValueError, OverflowError):
                failed_status = 0
            # openOrders is an account-wide safety snapshot. Persist its cooldown
            # for every HTTP 429, including retryable=False readers and HTML
            # gateway responses. The cooldown must not depend on the generic
            # signed-GET retry policy because those callers intentionally disable
            # retries to avoid request fan-out during reconciliation.
            if is_open_orders and failed_status == 429:
                now_ms = int(time.time() * 1000)
                retry_after_ms = now_ms + int(OPEN_ORDERS_COOLDOWN_FALLBACK_SEC * 1000)
                _persist_open_orders_cooldown(
                    retry_after_ms,
                    "HTTP 429 from openOrders without a valid API envelope",
                )
                if isinstance(response_metadata, dict):
                    response_metadata.update({
                        "rate_limited": True,
                        "local_cooldown": True,
                        "retry_after_ms": retry_after_ms,
                        "response_parse_error": type(exc).__name__,
                    })
                return {
                    "code": -1,
                    "msg": "openOrders_http_429_without_valid_api_envelope",
                    "http_status": 429,
                    "rate_limited": True,
                    "local_cooldown": True,
                    "retry_after_ms": retry_after_ms,
                }
            if (
                signed_retryable_get
                and response is not None
                and http_retry_count < max_signed_get_http_retries
            ):
                if failed_status in {429, 500, 502, 503, 504}:
                    retry_after_raw = str(getattr(response, "headers", {}).get("Retry-After", "") or "").strip()
                    try:
                        retry_delay = max(0.0, float(retry_after_raw)) if retry_after_raw else 0.5 * (2 ** http_retry_count)
                    except (TypeError, ValueError, OverflowError):
                        retry_delay = 0.5 * (2 ** http_retry_count)
                    if retry_delay <= 4.0:
                        http_retry_count += 1
                        if retry_delay > 0:
                            time.sleep(retry_delay)
                        continue
            if isinstance(response_metadata, dict):
                if response is not None:
                    response_metadata["http_status"] = getattr(response, "status_code", None)
                    headers_obj = getattr(response, "headers", {})
                    response_metadata["response_content_type"] = str(headers_obj.get("Content-Type") or "")[:120]
                else:
                    response_metadata["http_status"] = None
                response_metadata.update({
                    "endpoint": path,
                    "method": method.upper(), "request_host": urlparse(BASE_URL).netloc,
                    "request_elapsed_ms": int((time.monotonic() - request_started) * 1000),
                    # requests exceptions may embed the fully signed URL. Keep
                    # the exception class only whenever diagnostics are enabled.
                    "transport_error": type(exc).__name__,
                })
                if api_retry_count:
                    response_metadata["transient_api_retry_count"] = api_retry_count
                    response_metadata["transient_api_retry_codes"] = list(api_retry_codes)
            # requests exceptions can include the complete URL, including the
            # signed query string. Never return raw exception text to callers:
            # most call sites log `msg` directly and do not request metadata.
            # The exception class is safe and still identifies the transport
            # failure category; richer diagnostics remain in redacted metadata.
            safe_message = type(exc).__name__
            failure = {"code": -1, "msg": safe_message}
            if response is not None:
                try:
                    failure["http_status"] = int(getattr(response, "status_code"))
                except (TypeError, ValueError, OverflowError, AttributeError):
                    pass
            return failure

        if not isinstance(payload, dict):
            if isinstance(response_metadata, dict):
                response_metadata["response_root_type"] = type(payload).__name__
            # openOrders is a safety-critical account-wide snapshot. A gateway
            # may return HTTP 429 with a valid JSON body whose root is an array,
            # string or scalar rather than an API envelope. Classify by the
            # transport status before returning the malformed-body error so the
            # same persistent cooldown protects both reconciliation callers.
            if is_open_orders and status_code == 429:
                now_ms = int(time.time() * 1000)
                retry_after_ms = now_ms + int(OPEN_ORDERS_COOLDOWN_FALLBACK_SEC * 1000)
                _persist_open_orders_cooldown(
                    retry_after_ms,
                    "HTTP 429 from openOrders with unexpected JSON root type",
                )
                if isinstance(response_metadata, dict):
                    response_metadata.update({
                        "rate_limited": True,
                        "local_cooldown": True,
                        "retry_after_ms": retry_after_ms,
                    })
                return {
                    "code": -1,
                    "msg": "openOrders_http_429_without_valid_api_envelope",
                    "http_status": 429,
                    "http_error": True,
                    "rate_limited": True,
                    "local_cooldown": True,
                    "retry_after_ms": retry_after_ms,
                }
            return {
                "code": -1,
                "msg": f"unexpected_response_root_type:{type(payload).__name__}",
                "http_status": status_code,
            }

        try:
            code = int(payload.get("code"))
        except (TypeError, ValueError, AttributeError):
            code = None

        if signed and method.upper() == "GET" and is_http_success and code == 109500:
            retry_after_ms = _record_109500_read_failure(api_class or "general", payload.get("msg"))
            payload = dict(payload)
            payload.update({"retry_after_ms": retry_after_ms, "rate_limited": True, "api_class": api_class or "general"})
            if isinstance(response_metadata, dict):
                response_metadata.update({
                    "rate_limited": True, "api_class": api_class or "general",
                    "retry_after_ms": retry_after_ms, "transient_api_retry_count": 0,
                    "transient_api_retry_codes": [109500],
                })
            return payload

        if signed and method.upper() == "GET" and is_http_success and code == 0 and api_class:
            _clear_109500_read_failure(api_class)

        if (
            signed_retryable_get
            and is_http_success
            and code in TRANSIENT_READ_API_CODES
            and api_retry_count < max_signed_get_api_retries
        ):
            # These errors arrive as a valid HTTP-200 JSON envelope, so the
            # transport retry path does not see them. Retry with a fresh signed
            # timestamp, using a short bounded backoff. If BingX remains busy,
            # return the final envelope and let the next engine cycle retry.
            retry_delay = 0.5 * (2 ** api_retry_count)
            api_retry_count += 1
            api_retry_codes.append(code)
            if isinstance(response_metadata, dict):
                response_metadata["transient_api_retry_count"] = api_retry_count
                response_metadata["transient_api_retry_code"] = code
                response_metadata["transient_api_retry_codes"] = list(api_retry_codes)
            time.sleep(retry_delay)
            continue

        if is_open_orders and (code == 100410 or status_code == 429):
            now_ms = int(time.time() * 1000)
            retry_after_ms = (
                _parse_open_orders_unblock_ms(payload.get("msg") if isinstance(payload, dict) else "")
                if code == 100410 else None
            )
            if retry_after_ms is None or retry_after_ms <= now_ms:
                retry_after_ms = now_ms + int(OPEN_ORDERS_COOLDOWN_FALLBACK_SEC * 1000)
            reason = str(payload.get("msg") or "BingX code 100410") if code == 100410 else "HTTP 429 from openOrders JSON response"
            _persist_open_orders_cooldown(retry_after_ms, reason)
            payload = dict(payload)
            payload["retry_after_ms"] = retry_after_ms
            payload["rate_limited"] = True
            payload["local_cooldown"] = True
            if isinstance(response_metadata, dict):
                response_metadata.update({
                    "rate_limited": True,
                    "local_cooldown": True,
                    "retry_after_ms": retry_after_ms,
                })
            # An HTTP 429 is never a successful snapshot, even if a proxy or
            # gateway accidentally wraps it in a JSON envelope with code=0.
            if status_code == 429 and code != 100410:
                return {
                    "code": -1,
                    "msg": str(payload.get("msg") or "openOrders HTTP 429 rate limited"),
                    "http_status": 429,
                    "http_error": True,
                    "rate_limited": True,
                    "local_cooldown": True,
                    "retry_after_ms": retry_after_ms,
                }
        elif is_open_orders and code == 0 and is_http_success:
            _clear_open_orders_cooldown()

        if signed and code == 109400 and not timestamp_retry_used and _update_server_time_offset(response):
            timestamp_retry_used = True
            continue

        if (
            signed_retryable_get
            and not is_http_success
            and not (is_open_orders and (code == 100410 or payload.get("rate_limited")))
            and status_code in {429, 500, 502, 503, 504}
            and http_retry_count < max_signed_get_http_retries
        ):
            retry_after_raw = str(getattr(response, "headers", {}).get("Retry-After", "") or "").strip()
            try:
                retry_delay = max(0.0, float(retry_after_raw)) if retry_after_raw else 0.5 * (2 ** http_retry_count)
            except (TypeError, ValueError, OverflowError):
                retry_delay = 0.5 * (2 ** http_retry_count)
            # Do not sleep past the exchange signing window in this job. For a
            # longer Retry-After, return the HTTP failure and let the next cycle
            # make a newly signed request instead of retrying too early.
            if retry_delay <= 4.0:
                http_retry_count += 1
                if retry_delay > 0:
                    time.sleep(retry_delay)
                continue

        # An API envelope cannot override the transport result. In particular,
        # HTTP 5xx + JSON code=0 is not an acknowledged order or successful read.
        # Preserve the documented openOrders 100410 cooldown envelope so the
        # caller can avoid retrying a rate-limited endpoint.
        if not is_http_success and not (is_open_orders and (code == 100410 or payload.get("rate_limited"))):
            return {
                "code": -1,
                "msg": f"http_status_error:{status_code}",
                "http_status": status_code,
                "http_error": True,
            }

        return payload


def refresh_contracts() -> dict[str, Any]:
    resp = _request("GET", CONTRACTS_PATH, signed=False)
    if resp.get("code") not in (0, "0"):
        raise RuntimeError(f"[BINGX] Contracts error: {resp.get('msg')}")

    contract_rows = resp.get("data")
    if not isinstance(contract_rows, list):
        # The contracts endpoint documents a collection. `data=None` is an
        # unknown/incomplete response, not a valid empty catalog; raising here
        # lets `contracts()` retain its last known-good cache.
        raise RuntimeError(
            f"[BINGX] Contracts response has unexpected data shape: {type(contract_rows).__name__}"
        )
    if not all(isinstance(row, dict) for row in contract_rows):
        raise RuntimeError("[BINGX] Contracts response contains a non-object contract row")

    if not contract_rows:
        raise RuntimeError("[BINGX] Contracts response contains an empty catalog; retaining last known-good cache")

    data = {}
    by_name = {}

    for index, c in enumerate(contract_rows):
        sym = str(c.get("symbol", "")).strip().upper()
        if not sym:
            raise RuntimeError(f"[BINGX] Contracts response row {index} has no symbol; retaining last known-good cache")
        name = str(c.get("displayName", "")).strip().upper()
        data[sym] = c
        if name:
            by_name[name] = c

    CACHE.update(ts=time.time(), data=data, by_display_name=by_name)
    log.info("[BINGX] Active contracts=%d", len(data))
    return data


def contracts(*, require_fresh: bool = False) -> dict[str, dict]:
    cache_fresh = bool(CACHE["data"]) and time.time() - CACHE["ts"] < TTL
    if cache_fresh and not require_fresh:
        return CACHE["data"]
    try:
        return refresh_contracts()
    except Exception:
        return {} if require_fresh else CACHE["data"]


def get_contract(symbol: str, *, require_fresh: bool = False) -> dict | None:
    s = (symbol or "").strip().upper().replace("_", "-").replace("/", "-")
    if not s:
        return None
    # Compact quote symbols (e.g. BTCUSDT) are common in logs and external data.
    # Normalize them before catalog lookup so fallback cannot form BTCUSDT-USDT.
    if "-" not in s and s.endswith("USDT") and len(s) > 4:
        s = f"{s[:-4]}-USDT"

    dashed_symbol = s if s.endswith("-USDT") else f"{s}-USDT"
    base_symbol = dashed_symbol[:-5] if dashed_symbol.endswith("-USDT") else dashed_symbol
    compact_symbol = dashed_symbol.replace("-", "")
    compact_base = base_symbol.replace("-", "")

    catalog = contracts(require_fresh=require_fresh)

    # Keep lookup precedence identical to canonical_contract_symbol(): an
    # explicit user override wins over built-in provider aliases such as LIT.
    configured = next((
        SYMBOL_MAP.get(key)
        for key in (dashed_symbol, base_symbol, compact_symbol, compact_base)
        if SYMBOL_MAP.get(key)
    ), None)
    if configured:
        mapped_symbol = str(configured).strip().upper().replace("_", "-").replace("/", "-")
        if "-" not in mapped_symbol and mapped_symbol.endswith("USDT") and len(mapped_symbol) > 4:
            mapped_symbol = f"{mapped_symbol[:-4]}-USDT"
        elif "-" not in mapped_symbol:
            mapped_symbol = f"{mapped_symbol}-USDT"
        # An explicit mapping is authoritative. Do not silently fall back to a
        # built-in alias when its configured destination is absent from catalog.
        return catalog.get(mapped_symbol)

    alias = (
        _KNOWN_CONTRACT_SYMBOL_ALIASES.get(dashed_symbol)
        or _KNOWN_CONTRACT_SYMBOL_ALIASES.get(compact_symbol)
        or _KNOWN_CONTRACT_SYMBOL_ALIASES.get(s)
    )
    if alias:
        s = alias

    direct = s if s.endswith("-USDT") else f"{s.replace('-', '')}-USDT"
    c = catalog.get(direct)
    if c:
        return c

    base = s.replace("-USDT", "").replace("-", "")
    for c in catalog.values():
        cs = str(c.get("symbol", "")).upper()
        if cs == f"{base}-USDT" or cs == base:
            return c

    norm_base = base.replace("-", "").replace("/", "").replace(" ", "")
    for c in catalog.values():
        name = str(c.get("displayName", "")).upper().replace("-", "").replace("/", "").replace(" ", "")
        if name == f"{norm_base}USDT" or name == norm_base:
            return c

    return {str(c.get("displayName", "")).strip().upper(): c for c in catalog.values() if c.get("displayName")}.get(f"{base}-USDT")



def to_bx_symbol(symbol: str) -> str | None:
    c = get_contract(symbol)
    if not c:
        return None
    return str(c.get("symbol", "")).upper()


def canonical_contract_symbol(symbol: Any) -> str:
    """Return the canonical BingX API symbol using the already-loaded catalog.

    This helper deliberately performs **no network I/O**.  It is intended for
    joining local journals with exchange position/order rows after the caller
    has loaded ``contracts()`` once for the current process.  A display name
    such as ``牛来`` can therefore resolve to ``NIULAI-USDT`` without treating
    the display name as a second instrument.

    Unknown or ambiguous names are preserved in normalized form.  Guessing a
    contract from a partial ticker could merge two real instruments and hide a
    position mismatch, so callers can still report an unresolved identity.
    """
    raw = str(symbol or "").strip().upper().replace("_", "-").replace("/", "-")
    if not raw:
        return ""
    raw = raw.replace("--", "-")
    if "-" not in raw:
        if raw.endswith("USDT") and len(raw) > 4:
            raw = f"{raw[:-4]}-USDT"
        else:
            raw = f"{raw}-USDT"

    base = raw[:-5] if raw.endswith("-USDT") else raw
    compact_raw = raw.replace("-", "")
    compact_base = base.replace("-", "")
    configured = next((
        SYMBOL_MAP.get(key) for key in (raw, base, compact_raw, compact_base)
        if SYMBOL_MAP.get(key)
    ), None)
    if configured:
        mapped = str(configured).strip().upper().replace("_", "-").replace("/", "-")
        if "-" not in mapped and mapped.endswith("USDT") and len(mapped) > 4:
            mapped = f"{mapped[:-4]}-USDT"
        elif "-" not in mapped:
            mapped = f"{mapped}-USDT"
        return mapped
    known = _KNOWN_CONTRACT_SYMBOL_ALIASES.get(raw) or _KNOWN_CONTRACT_SYMBOL_ALIASES.get(compact_raw)
    if known:
        return known

    catalog = CACHE.get("data", {}) if isinstance(CACHE, dict) else {}
    by_name = CACHE.get("by_display_name", {}) if isinstance(CACHE, dict) else {}
    if not isinstance(catalog, dict):
        catalog = {}
    if not isinstance(by_name, dict):
        by_name = {}

    # Exact API-symbol match wins immediately.
    if raw in catalog:
        return raw

    def compact(value: Any) -> str:
        return str(value or "").strip().upper().replace("-", "").replace("_", "").replace("/", "").replace(" ", "")

    aliases = (raw, base, compact(raw), compact(base), f"{base}USDT", f"{compact(base)}USDT")
    matches: set[str] = set()
    for alias in aliases:
        contract = by_name.get(alias)
        if isinstance(contract, dict):
            contract_symbol = str(contract.get("symbol") or "").strip().upper().replace("_", "-").replace("/", "-")
            if contract_symbol:
                matches.add(contract_symbol)

    # The display-name cache is useful for exact aliases.  A bounded scan of
    # the in-memory catalog also handles displayName values with/without USDT
    # suffixes (including non-Latin names such as 牛来).
    wanted = {compact(base), compact(raw)}
    for contract in catalog.values():
        if not isinstance(contract, dict):
            continue
        contract_symbol = str(contract.get("symbol") or "").strip().upper().replace("_", "-").replace("/", "-")
        display = str(contract.get("displayName") or "").strip().upper()
        display_compact = compact(display)
        if contract_symbol and display_compact in wanted:
            matches.add(contract_symbol)

    if len(matches) == 1:
        return next(iter(matches))
    return raw


def contract_exists(symbol: str) -> bool:
    c = get_contract(symbol)
    if not isinstance(c, dict):
        return False
    status_ok = str(c.get("status", "")).strip() in {"1", "1.0"}
    api_open = str(c.get("apiStateOpen", "")).strip().lower() == "true"
    return bool(status_ok and api_open)


def fetch_klines(
    symbol: str,
    interval: str,
    limit: int = 250,
    *,
    timeout_sec: float | None = None,
    retryable: bool = True,
) -> list[dict]:
    bx = to_bx_symbol(symbol)
    if not bx:
        raise ValueError(f"[BINGX] No contract found for {symbol}")

    resp = _request(
        "GET",
        KLINE_PATH,
        {"symbol": bx, "interval": interval, "limit": limit},
        signed=False,
        timeout_sec=timeout_sec,
        retryable=retryable,
    )
    code = resp.get("code")
    if code not in (0, "0"):
        msg = str(resp.get("msg") or "")
        try:
            code_int = int(code)
        except (TypeError, ValueError):
            code_int = None

        # BingX Kline limits can surface as a 109429 wrapper whose message
        # contains the backend 109415 counter (for example, ">5 ... requests
        # within 900000 ms"). Treat both forms as a hard cooldown condition.
        rate_limited = (
            code_int == 109429
            or ("109415" in msg and "requests within" in msg.lower())
        )
        if rate_limited:
            import re

            retry_after_ms = None
            match = re.search(r"retry\s+after\s+time\s*:\s*(\d{13})", msg, flags=re.IGNORECASE)
            if match:
                try:
                    retry_after_ms = int(match.group(1))
                except (TypeError, ValueError):
                    retry_after_ms = None
            raise BingXRateLimitError(
                f"[BINGX] Klines rate limited {bx}/{interval}: code={code} msg={msg}",
                code=code_int if code_int is not None else code,
                retry_after_ms=retry_after_ms,
            )

        raise RuntimeError(f"[BINGX] Klines error {bx}/{interval}: code={code} msg={msg}")

    rows = resp.get("data")
    if not isinstance(rows, list):
        # Kline data is documented as a candle array. Do not turn null or a
        # changed response envelope into a normal empty-history result.
        raise RuntimeError(
            f"[BINGX] Klines response has unexpected data shape: {type(rows).__name__}"
        )
    if not all(isinstance(row, (list, tuple, dict)) for row in rows):
        raise RuntimeError("[BINGX] Klines response contains an invalid candle row")

    out: list[dict] = []
    now_ms = int(time.time() * 1000) + SERVER_TIME_OFFSET_MS

    duration_ms = {
        "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
        "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000,
        "6h": 21_600_000, "12h": 43_200_000, "1d": 86_400_000,
    }.get(interval)

    for row in rows:
        if isinstance(row, (list, tuple)):
            if len(row) < 6:
                continue
            try:
                open_time = int(row[0])
                open_price = float(row[1])
                high = float(row[2])
                low = float(row[3])
                close = float(row[4])
                volume = float(row[5])
                close_time = int(row[6]) if (len(row) >= 7 and row[6] is not None) else (open_time + duration_ms - 1 if duration_ms else open_time)
                quote_volume = float(row[7]) if (len(row) >= 8 and row[7] is not None) else None
                taker_buy_base = float(row[9]) if (len(row) >= 10 and row[9] is not None) else None
                taker_buy_quote = float(row[10]) if (len(row) >= 11 and row[10] is not None) else None
            except (TypeError, ValueError, IndexError):
                continue
        elif isinstance(row, dict):
            def pick(*names):
                for name in names:
                    if name in row and row[name] is not None:
                        return row[name]
                return None
            try:
                open_time = int(pick("openTime", "open_time", "time"))
                open_price = float(pick("open"))
                high = float(pick("high"))
                low = float(pick("low"))
                close = float(pick("close"))
                volume = float(pick("volume"))
                raw_close_time = pick("closeTime", "close_time")
                close_time = int(raw_close_time) if raw_close_time is not None else (open_time + duration_ms - 1 if duration_ms else open_time)
                quote_volume_raw = pick("quoteAssetVolume", "quoteVolume", "quote_volume")
                taker_base_raw = pick("takerBuyBaseVolume", "taker_buy_base", "takerBuyBase", "buyVolume")
                taker_quote_raw = pick("takerBuyQuoteVolume", "taker_buy_quote", "takerBuyQuote", "buyQuoteVolume")
                quote_volume = float(quote_volume_raw) if quote_volume_raw is not None else None
                taker_buy_base = float(taker_base_raw) if taker_base_raw is not None else None
                taker_buy_quote = float(taker_quote_raw) if taker_quote_raw is not None else None
            except (TypeError, ValueError, KeyError):
                continue
        else:
            continue

        if open_time <= 0 or close_time < open_time:
            continue
        if duration_ms is not None and close_time != open_time + duration_ms - 1:
            # Reject malformed/shortened candles instead of passing them into
            # closed-bar scanners as complete intervals.
            continue
        if close_time > now_ms:
            continue
        # Comparisons with NaN are false and therefore cannot validate OHLCV
        # geometry. Require finite core candle values before constructing a
        # market-data row; Infinity is equally unusable for indicators/ratios.
        if not all(math.isfinite(value) for value in (open_price, high, low, close, volume)):
            continue
        if open_price <= 0 or high <= 0 or low <= 0 or close <= 0 or volume < 0:
            continue
        if high < low or high < open_price or high < close or low > open_price or low > close:
            continue

        # Optional quote/taker fields must never leak NaN/Inf downstream.
        # Invalid optional metrics invalidate taker-flow confirmation, but do
        # not discard an otherwise valid OHLCV candle.
        if quote_volume is not None and not math.isfinite(quote_volume):
            quote_volume = None
        if taker_buy_base is not None and not math.isfinite(taker_buy_base):
            taker_buy_base = None
        if taker_buy_quote is not None and not math.isfinite(taker_buy_quote):
            taker_buy_quote = None

        taker_flow_valid = (
            quote_volume is not None and taker_buy_base is not None and taker_buy_quote is not None
            and quote_volume >= 0 and taker_buy_base >= 0 and taker_buy_quote >= 0
            and taker_buy_base <= volume * 1.001 + 1e-8
            and taker_buy_quote <= quote_volume * 1.001 + 1e-8
        )
        bar_delta_usdt = 2.0 * taker_buy_quote - quote_volume if taker_flow_valid else None

        out.append(
            {
                "open_time": open_time,
                "close_time": close_time,
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "quote_volume": quote_volume,
                "taker_buy_base": taker_buy_base,
                "taker_buy_quote": taker_buy_quote,
                "taker_flow_valid": taker_flow_valid,
                "bar_delta_usdt": bar_delta_usdt,
            }
        )

    out.sort(key=lambda x: x["close_time"])
    deduped = []
    seen_close_times = set()

    for bar in out:
        ct = bar["close_time"]
        if ct in seen_close_times:
            continue
        seen_close_times.add(ct)
        deduped.append(bar)

    return deduped


def _set_leverage(bx_symbol: str, leverage: int, direction: str = "LONG") -> bool:
    d = direction.upper() if direction else "LONG"
    sides = (d, "BOTH") if d in {"LONG", "SHORT"} else ("BOTH",)

    for side in sides:
        resp = _request("POST", LEVERAGE_PATH, {"symbol": bx_symbol, "side": side, "leverage": str(leverage)})
        if resp.get("code") in (0, "0"):
            return True
    return False


def _extract_response_rows(
    resp: dict,
    *,
    collection_keys: tuple[str, ...],
    single_row_markers: tuple[str, ...],
    context: str,
) -> list[dict]:
    """Extract a documented collection shape without treating schema drift as empty.

    An empty list is accepted only when the response explicitly represents a
    collection. An unexpected ``data`` object, scalar, or malformed row raises
    so callers cannot mistake an unreadable API response for no positions/orders.
    """
    if not isinstance(resp, dict):
        raise ValueError(f"{context}: response is not an object")
    data = resp.get("data")
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = None
        for key in collection_keys:
            if key not in data:
                continue
            value = data.get(key)
            if isinstance(value, list):
                rows = value
                break
            if isinstance(value, dict):
                rows = [value]
                break
            raise ValueError(f"{context}: data.{key} is not a list/object")
        if rows is None and any(key in data for key in single_row_markers):
            rows = [data]
        if rows is None:
            raise ValueError(f"{context}: unrecognized data shape")
    else:
        raise ValueError(f"{context}: missing or invalid data collection")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{context}: collection contains non-object row")
    return rows


def _normalize_orders_list(resp: dict) -> list[dict]:
    """Compatibility wrapper; strict callers should handle malformed shapes."""
    return _extract_response_rows(
        resp,
        collection_keys=("orders", "order", "list", "rows"),
        single_row_markers=("orderId", "orderID", "clientOrderId", "type", "stopPrice"),
        context="openOrders",
    )


def get_positions(
    *, timeout_sec: float | None = None, retryable: bool = True,
    diagnostics: dict[str, Any] | None = None,
    close_connection: bool = False,
) -> list[dict]:
    """Fetch open positions and optionally expose a sanitized response envelope.

    An explicit empty collection is still a valid API response. Callers that
    compare it with an established non-empty local state must independently
    confirm that snapshot before treating all local positions as absent.
    """
    request_metadata: dict[str, Any] = diagnostics if isinstance(diagnostics, dict) else {}
    resp = _request(
        "GET",
        POSITION_PATH,
        {},
        signed=True,
        timeout_sec=timeout_sec,
        retryable=retryable,
        response_metadata=request_metadata,
        close_connection=close_connection,
    )
    if isinstance(diagnostics, dict):
        request_metadata = dict(diagnostics)
        data = resp.get("data") if isinstance(resp, dict) else None
        diagnostics.clear()
        diagnostics.update(request_metadata)
        diagnostics.update({
            "response_type": type(resp).__name__,
            "response_code": resp.get("code") if isinstance(resp, dict) else None,
            "response_msg": str(resp.get("msg") or "")[:240] if isinstance(resp, dict) else "",
            "response_keys": sorted(str(key) for key in resp.keys())[:40] if isinstance(resp, dict) else [],
            "response_data_type": type(data).__name__ if isinstance(resp, dict) and "data" in resp else "missing",
            "response_data_is_explicit": isinstance(resp, dict) and "data" in resp,
        })
    http_status = request_metadata.get("http_status")
    if http_status is not None:
        try:
            status_code = int(http_status)
        except (TypeError, ValueError, OverflowError):
            raise RuntimeError(f"[BINGX] get_positions has invalid HTTP status metadata: {http_status!r}")
        if not 200 <= status_code < 300:
            raise RuntimeError(f"[BINGX] get_positions failed: HTTP status={status_code}")
    if not isinstance(resp, dict) or isinstance(resp.get("code"), bool) or resp.get("code") not in (0, "0"):
        code = resp.get("code") if isinstance(resp, dict) else "invalid_response"
        msg = resp.get("msg") if isinstance(resp, dict) else repr(resp)
        raise RuntimeError(f"[BINGX] get_positions failed: code={code} msg={msg}")
    try:
        rows = _extract_response_rows(
            resp,
            collection_keys=("positions", "position", "list", "rows"),
            single_row_markers=("positionAmt", "positionSide", "avgPrice", "entryPrice"),
            context="get_positions",
        )
        for index, row in enumerate(rows):
            if not str(row.get("symbol") or "").strip():
                raise ValueError(f"get_positions: row {index} has no symbol")
            try:
                if isinstance(row.get("positionAmt"), bool):
                    raise ValueError("boolean position size")
                qty = float(row.get("positionAmt"))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"get_positions: row {index} has invalid positionAmt") from exc
            if not math.isfinite(qty):
                raise ValueError(f"get_positions: row {index} has non-finite positionAmt")
            if abs(qty) > 0 and str(row.get("positionSide") or "").upper() not in {"LONG", "SHORT", "BOTH"}:
                raise ValueError(f"get_positions: active row {index} has no valid positionSide")
        if isinstance(diagnostics, dict):
            diagnostics["api_rows"] = len(rows)
            diagnostics["active_position_rows"] = sum(
                1 for row in rows
                if abs(_safe_float(row.get("positionAmt"), 0.0)) > 1e-12
            )
            diagnostics["collection_shape"] = "list" if isinstance(data, list) else type(data).__name__
        return rows
    except ValueError as exc:
        raise RuntimeError(f"[BINGX] get_positions response is ambiguous: {exc}") from exc


def get_open_orders_snapshot(
    *, timeout_sec: float | None = None, retryable: bool = True,
    diagnostics: dict[str, Any] | None = None, close_connection: bool = False,
) -> dict:
    """Fetch one account-wide open-order snapshot for reconciliation.

    BingX documents ``symbol`` as optional on openOrders. This helper is stricter
    than the symbol-scoped reader: an unexpected response shape or an unidentifiable
    protection order is reported as an error so callers can fall back to the known
    per-symbol query rather than treating unknown data as missing protection.
    """
    request_metadata: dict[str, Any] = diagnostics if isinstance(diagnostics, dict) else {}
    try:
        resp = _request(
            "GET",
            OPEN_ORDERS_PATH,
            {},
            timeout_sec=timeout_sec,
            retryable=retryable,
            response_metadata=request_metadata,
            close_connection=close_connection,
        )
    except Exception as exc:
        if isinstance(diagnostics, dict):
            diagnostics.update(request_metadata)
            diagnostics["transport_error"] = type(exc).__name__
        return {"status": "error", "error": f"openOrders snapshot request failed: {type(exc).__name__}", "orders": [], **request_metadata}
    if isinstance(diagnostics, dict):
        diagnostics.update(request_metadata)
    diag = dict(request_metadata)
    diag.update(_response_envelope_diagnostics(resp, request_metadata))

    if not isinstance(resp, dict) or isinstance(resp.get("code"), bool) or resp.get("code") not in (0, "0"):
        error = resp.get("msg", "openOrders snapshot failed") if isinstance(resp, dict) else "invalid openOrders response"
        code = resp.get("code") if isinstance(resp, dict) else None
        try:
            code_int = int(code)
        except (TypeError, ValueError, OverflowError):
            code_int = None
        return {
            "status": "error", "error": f"openOrders snapshot failed: code={code} {error}", "orders": [],
            "code": code_int if code_int is not None else code,
            "retry_after_ms": resp.get("retry_after_ms") if isinstance(resp, dict) else None,
            "rate_limited": bool(isinstance(resp, dict) and (resp.get("rate_limited") or resp.get("local_cooldown") or code_int == 100410)),
            "local_cooldown": bool(isinstance(resp, dict) and resp.get("local_cooldown")),
            **diag,
        }

    data = resp.get("data")
    if isinstance(data, list):
        orders = data
    elif isinstance(data, dict) and isinstance(data.get("orders"), list):
        orders = data["orders"]
    else:
        return {"status": "error", "error": f"openOrders snapshot has unexpected data shape (data_type={type(data).__name__})", "orders": [], **diag}

    if not all(isinstance(order, dict) for order in orders):
        return {"status": "error", "error": "openOrders snapshot contains a non-object order", "orders": [], **diag}

    protection_types = {"TAKE_PROFIT", "TAKE_PROFIT_MARKET", "STOP", "STOP_MARKET"}
    for order in orders:
        order_type = str(order.get("type") or "").strip().upper()
        order_symbol = str(order.get("symbol") or "").strip()
        if not order_type or not order_symbol:
            return {
                "status": "error",
                "error": "openOrders snapshot has an unidentifiable protection/order row: missing type or symbol; protection state is unknown",
                "orders": [], **diag,
            }
        if order_type not in protection_types:
            continue
        evidence_error = protection_order_evidence_error(order)
        if evidence_error:
            return {
                "status": "error",
                "error": f"openOrders snapshot contains an unidentifiable protection order: {evidence_error}",
                "orders": [], **diag,
            }

    return {"status": "ok", "orders": [dict(order) for order in orders], "source": "account_open_orders_snapshot", **diag}


def _first_nonnegative_order_value(order: dict, keys: tuple[str, ...] | list[str]) -> Decimal | None:
    """Return the first positive order quantity across exchange aliases.

    BingX conditional-order payloads can expose a zero in an earlier alias
    (notably ``executedQty``) while a later cumulative/trigger alias contains
    the actual fill. Positive values therefore take precedence over zeros.
    Malformed-only evidence remains UNKNOWN (None), never a fabricated zero.
    """
    if not isinstance(order, dict):
        return None
    saw_zero = False
    saw_malformed = False
    for key in keys:
        if key not in order:
            continue
        raw = order.get(key)
        if raw in (None, ""):
            continue
        try:
            value = Decimal(str(raw))
        except (InvalidOperation, TypeError, ValueError):
            saw_malformed = True
            continue
        if not value.is_finite() or value < 0:
            saw_malformed = True
            continue
        try:
            finite_as_float = math.isfinite(float(value))
        except (OverflowError, ValueError):
            finite_as_float = False
        if not finite_as_float:
            saw_malformed = True
            continue
        if value > 0:
            return value
        saw_zero = True
    if saw_malformed:
        return None
    return Decimal("0") if saw_zero else None


def _normalize_bingx_order_status(value: Any) -> str:
    """Normalize documented BingX REST order states to internal spellings.

    REST uses PARTIALLYFILLED/CANCELLED, while the account WebSocket uses
    PARTIALLY_FILLED/CANCELED. FAILED is a terminal REST failure.
    """
    status = str(value or "").strip().upper()
    return {
        "PARTIALLYFILLED": "PARTIALLY_FILLED",
        "CANCELLED": "CANCELED",
        "FAILED": "REJECTED",
    }.get(status, status)


def _explicit_identity(row: dict, keys: tuple[str, ...]) -> str | None:
    """Explicit, non-conflicting exchange identity; never invent from request.

    IDs are strings or integers. A JSON float (especially a large order id)
    cannot guarantee exact identity and a boolean is not an ID.
    """
    values: set[str] = set()
    for key in keys:
        raw = row.get(key)
        if raw in (None, ""):
            continue
        if isinstance(raw, bool) or not isinstance(raw, (str, int)):
            return None
        value = str(raw).strip()
        if not value or value == "0":
            return None
        values.add(value)
    return next(iter(values)) if len(values) == 1 else None


def _query_order(
    symbol: str, *, order_id: str | int | None = None, client_order_id: str | None = None,
    timeout_sec: float | None = None,
) -> dict:
    bx = to_bx_symbol(symbol)
    if not bx:
        return {"status": "error", "error": "contract_not_found"}
    if order_id is None and not client_order_id:
        return {"status": "error", "error": "order identifier required"}

    params = {"symbol": bx}
    if order_id is not None:
        params["orderId"] = str(order_id)
    else:
        params["clientOrderId"] = str(client_order_id)

    # A single-order lookup is read-only and may be repeated safely with a new
    # signature when BingX returns a transient service-busy API code.
    request_options = {"retryable": True}
    if timeout_sec is not None:
        request_options["timeout_sec"] = timeout_sec
    resp = _request("GET", ORDER_PATH, params, signed=True, **request_options)
    if not isinstance(resp, dict):
        return {"status": "error", "error": "malformed_order_response_envelope", "code": None}
    try:
        response_code = int(str(resp.get("code")).strip())
    except (TypeError, ValueError, OverflowError):
        response_code = None
    if response_code == 109421:
        # BingX uses 109421 when this order identity is not present. Callers may
        # retry only the same clientOrderId; they must not infer an empty fill.
        return {
            "status": "absent", "error": str(resp.get("msg") or "order_not_found"),
            "code": response_code, "order_id": str(order_id or ""),
            "client_order_id": str(client_order_id or ""),
        }
    if response_code != 0:
        return {"status": "error", "error": resp.get("msg") or "order_query_api_error", "code": resp.get("code")}

    data = resp.get("data")
    if not isinstance(data, dict) or not data:
        return {"status": "error", "error": "order_response_unexpected_data_shape", "code": resp.get("code")}
    order = data.get("order", data)
    if not isinstance(order, dict) or not order:
        return {"status": "error", "error": "order response missing order object", "code": resp.get("code")}

    returned_symbol = str(order.get("symbol") or "").strip().upper().replace("_", "-").replace("/", "-")
    if not returned_symbol:
        return {"status": "error", "error": "order_response_missing_symbol"}
    if returned_symbol != bx:
        return {"status": "error", "error": "order_response_symbol_mismatch"}
    # Triggered child identity is the actual returned exchange order ID. The
    # caller's requested parent is only a lookup key, never execution proof.
    returned_id = _explicit_identity(order, ("orderId", "orderID"))
    parent_id = _explicit_identity(order, ("triggerOrderId",))
    if not returned_id:
        return {"status": "error", "error": "order_response_missing_or_conflicting_id"}
    if order.get("triggerOrderId") not in (None, "", 0, "0") and not parent_id:
        return {"status": "error", "error": "order_response_invalid_trigger_id"}
    if order_id is not None and str(order_id) not in (returned_id, parent_id):
        return {"status": "error", "error": "order_response_id_mismatch"}
    returned_client = _explicit_identity(order, ("clientOrderId", "clientOrderID"))
    if client_order_id:
        if not returned_client:
            return {"status": "error", "error": "order_response_missing_or_conflicting_client_id"}
        if returned_client.casefold() != str(client_order_id).casefold():
            return {"status": "error", "error": "order_response_client_id_mismatch"}

    def _first_float(*keys: str) -> float:
        for key in keys:
            raw = order.get(key)
            if raw in (None, ""):
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(value):
                return value
        return 0.0

    def _first_positive_float(*keys: str) -> float:
        for key in keys:
            raw = order.get(key)
            if raw in (None, ""):
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(value) and value > 0:
                return value
        return 0.0

    def _first_nonnegative_float(*keys: str) -> float | None:
        """Return positive alias evidence before explicit zero; malformed is UNKNOWN."""
        value = _first_nonnegative_order_value(order, keys)
        return float(value) if value is not None else None

    executed_qty = _first_nonnegative_float("executedQty", "cumQty", "stopExecutedQty", "executedQuantity", "cumulatedQuantity")
    avg_price = _first_positive_float("avgPrice", "avgFillPrice", "fillAvgPrice", "averagePrice", "executedAvgPrice")
    trigger_price = _first_float("stopPrice", "triggerPrice", "activationPrice")
    orig_qty = _first_positive_float("origQty", "quantity", "qty")

    return {
        "status": "ok",
        "order_id": returned_id,
        "requested_order_id": str(order_id) if order_id is not None else "",
        "trigger_order_id": parent_id or "",
        "order_status": _normalize_bingx_order_status(order.get("status")),
        "exchange_order_status": str(order.get("status", "")).strip().upper(),
        "avg_price": avg_price,
        "trigger_price": trigger_price,
        "executed_qty": executed_qty,
        "orig_qty": orig_qty,
        "client_order_id": returned_client or "",
        "raw_order": order,
    }


def get_order(symbol: str, order_id: str | int, *, timeout_sec: float | None = None) -> dict:
    return _query_order(symbol, order_id=order_id, timeout_sec=timeout_sec)


def get_order_by_client_order_id(symbol: str, client_order_id: str) -> dict:
    return _query_order(symbol, client_order_id=client_order_id)


def _extract_known_rows(
    payload: Any,
    row_keys: tuple[str, ...],
    *,
    depth: int = 0,
    recursive_wrapper_keys: set[str] | frozenset[str] | None = None,
) -> tuple[list[dict] | None, Any]:
    """Extract rows from explicitly named API wrappers; never guess arbitrary list keys.

    Callers can expand the wrapper set for one endpoint without changing parsing
    behavior for other endpoints that use this shared helper.
    """
    if isinstance(payload, list):
        if all(isinstance(row, dict) for row in payload):
            return payload, None
        return None, "non_object_row"
    if not isinstance(payload, dict) or depth > 4:
        return None, "unexpected_shape"
    if recursive_wrapper_keys is None:
        recursive_wrapper_keys = {"result", "data", "resultData", "response"}
    for key in row_keys:
        if key not in payload:
            continue
        value = payload.get(key)
        if isinstance(value, list):
            if all(isinstance(row, dict) for row in value):
                return value, payload.get("total")
            return None, "non_object_row"
        # Some gateway responses may nest fund-flow rows under these documented-
        # meaning names. Recurse only through this endpoint's named wrappers.
        if isinstance(value, dict) and key in recursive_wrapper_keys:
            rows, total = _extract_known_rows(
                value, row_keys, depth=depth + 1, recursive_wrapper_keys=recursive_wrapper_keys,
            )
            if rows is not None:
                return rows, total
    return None, "unexpected_shape"


def _shape_fingerprint(payload: Any) -> tuple[str, str]:
    """Return a stable, non-sensitive fingerprint and a brief shape description."""
    def shape(value: Any, depth: int = 0) -> Any:
        if isinstance(value, list):
            sample = shape(value[0], depth + 1) if value and depth < 3 else None
            return {"type": "list", "length": len(value), "sample": sample}
        if isinstance(value, dict):
            if depth >= 3:
                return {"type": "dict", "keys": sorted(map(str, value.keys()))[:30]}
            return {"type": "dict", "fields": {str(k): shape(v, depth + 1) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))[:30]}}
        return {"type": type(value).__name__}
    rendered = json.dumps(shape(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    fingerprint = hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:12]
    if isinstance(payload, dict):
        description = ",".join(f"{key}:{type(value).__name__}" for key, value in sorted(payload.items(), key=lambda kv: str(kv[0]))[:20])
    else:
        description = type(payload).__name__
    return fingerprint, description


def is_settlement_asset(value: Any) -> bool:
    """VST is the virtual USDT unit only on the explicit BingX demo endpoint."""
    asset = str(value or "").strip().upper()
    return asset == "USDT" or (
        asset == "VST" and BASE_URL.rstrip("/").lower() == "https://open-api-vst.bingx.com"
        and os.getenv("BINGX_ENV", "vst").strip().lower() in {"vst", "demo", "test", "simulated"}
        and os.getenv("EXECUTION_MODE", "vst").strip().lower() in {"vst", "demo", "test", "simulated"}
    )


def is_income_history_null_data_shape(response: Any) -> bool:
    """True only for a successful HTTP/API envelope with an unexpected null body.

    Do not use the account-wide fallback for an HTTP error, authentication,
    permission, rate-limit, or transport failure: another signed request could
    amplify the underlying outage or rate limiting.
    """
    if not (
        isinstance(response, dict)
        and response.get("status") == "error"
        and response.get("error") == "income_history_unexpected_data_shape"
        and response.get("response_code") in (0, "0")
        and response.get("response_data_type") == "NoneType"
        and ("response_keys" not in response or (isinstance(response["response_keys"], list) and "data" in response["response_keys"]))
    ):
        return False
    http_status = response.get("http_status")
    if http_status is None:
        # Compatibility for test/legacy result objects created before request
        # metadata was added. Live HTTP responses carry an explicit status.
        return True
    try:
        status_code = int(http_status)
    except (TypeError, ValueError, OverflowError):
        return False
    return 200 <= status_code < 300


def _response_envelope_diagnostics(
    response: Any, request_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return bounded, non-secret API envelope and transport diagnostics."""
    if not isinstance(response, dict):
        diagnostics = {
            "response_type": type(response).__name__,
            "response_keys": [],
            "response_code": None,
            "response_msg": None,
            "response_data_type": None,
        }
    else:
        message = response.get("msg")
        diagnostics = {
            "response_type": "dict",
            "response_keys": sorted(str(key) for key in response.keys())[:40],
            "response_code": response.get("code"),
            "response_msg": str(message)[:240] if message not in (None, "") else "",
            "response_data_type": type(response.get("data")).__name__ if "data" in response else "missing",
        }
    if isinstance(request_metadata, dict):
        for key in (
            "http_status", "endpoint", "method", "request_host",
            "response_content_type", "request_elapsed_ms", "transport_error",
            "transient_api_retry_count", "transient_api_retry_code",
        ):
            value = request_metadata.get(key)
            if value is None:
                continue
            if key in {"endpoint", "method", "request_host", "response_content_type", "transport_error"}:
                diagnostics[key] = str(value)[:240]
            else:
                try:
                    diagnostics[key] = int(value)
                except (TypeError, ValueError, OverflowError):
                    diagnostics[key] = str(value)[:80]
    return diagnostics


def _normalize_history_symbol(symbol: str) -> str | None:
    """Normalize base, dashed, and compact USDT symbols for history endpoints.

    History APIs are contract-scoped. A compact market symbol such as BTCUSDT
    must become BTC-USDT before contract lookup/fallback; appending another quote
    suffix would query the invalid BTCUSDT-USDT contract.
    """
    raw = str(symbol or "").strip().upper().replace("_", "-").replace("/", "-")
    if not raw:
        return None
    # A no-dash symbol ending in USDT is a compact quote symbol, not a base asset.
    if not raw.endswith("-USDT") and raw.endswith("USDT") and len(raw) > 4:
        raw = f"{raw[:-4]}-USDT"
    try:
        bx = to_bx_symbol(raw)
    except Exception:
        bx = None
    if bx:
        return str(bx).strip().upper().replace("_", "-").replace("/", "-")
    # Keep the legacy fallback for already contract-shaped symbols and bare base
    # tickers, but only after compact-quote normalization above.
    if raw.endswith("-USDT") and raw[:-5].replace("-", "").isalnum():
        return raw
    if raw.replace("-", "").isalnum() and 1 <= len(raw) <= 24:
        return raw.replace("-", "") + "-USDT"
    return None


def get_fill_history(
    symbol: str,
    start_ts: int,
    end_ts: int,
    *,
    order_id: str | int | None = None,
    page_index: int = 1,
    page_size: int = 1000,
    currency: str | None = None,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Query actual swap fills and normalize common BingX field aliases.

    Unknown payload shapes fail closed, with a shape fingerprint logged for
    diagnosis. A market/trigger price is never promoted to an execution price.
    """
    bx = _normalize_history_symbol(symbol)
    if not bx:
        return {"status": "error", "error": "invalid_or_unknown_historical_symbol", "fills": []}
    try:
        start_ts, end_ts = int(start_ts), int(end_ts)
        page_index, page_size = int(page_index), int(page_size)
    except (TypeError, ValueError):
        return {"status": "error", "error": "invalid_fill_history_parameters", "fills": []}
    if start_ts <= 0 or end_ts <= start_ts or page_index < 1 or page_size < 1:
        return {"status": "error", "error": "invalid_fill_history_range_or_pagination", "fills": []}
    page_size = min(page_size, 1000)
    params: dict[str, Any] = {
        "symbol": bx, "startTs": start_ts, "endTs": end_ts,
        "pageIndex": page_index, "pageSize": page_size,
    }
    if order_id not in (None, ""):
        params["orderId"] = str(order_id)
    requested_currency = str(currency or "").strip().upper()
    if requested_currency in {"USDT", "USDC"}:
        params["currency"] = requested_currency
    else:
        requested_currency = ""
    try:
        resp = _request("GET", FILL_HISTORY_PATH, params, signed=True, timeout_sec=timeout_sec, retryable=True)
    except Exception as exc:
        return {"status": "error", "error": f"request_exception:{type(exc).__name__}", "fills": []}
    # Some BingX VST environments reject the optional currency filter. Retry
    # once without that parameter; never infer a missing row fee asset from it.
    if isinstance(resp, dict) and str(resp.get("code")) == "109400" and "currency" in params:
        params.pop("currency", None)
        requested_currency = ""
        try:
            resp = _request("GET", FILL_HISTORY_PATH, params, signed=True, timeout_sec=timeout_sec, retryable=True)
        except Exception as exc:
            return {"status": "error", "error": f"request_exception_without_currency:{type(exc).__name__}", "fills": []}
    if not isinstance(resp, dict) or resp.get("code") not in (0, "0"):
        error = resp.get("msg", resp) if isinstance(resp, dict) else resp
        return {
            "status": "error", "error": str(error),
            "code": resp.get("code") if isinstance(resp, dict) else None,
            **_response_envelope_diagnostics(resp), "fills": [],
        }

    data = resp.get("data")
    row_keys = (
        # Observed BingX gateway response in production journals. Keep these
        # endpoint-specific names explicit: arbitrary list keys must still fail
        # closed rather than being mistaken for fill rows.
        "fill_history_orders", "fillHistoryOrders",
        "fill_orders", "fillOrders", "fills", "list", "orders", "rows", "records",
        "tradeFills", "trade_fills", "fillList", "fill_list", "result", "data",
        "resultData", "response",
    )
    rows, total = _extract_known_rows(data, row_keys)
    if rows is None:
        fingerprint, description = _shape_fingerprint(data)
        reason = "fill_history_non_object_row" if total == "non_object_row" else "fill_history_unexpected_data_shape"
        envelope = _response_envelope_diagnostics(resp)
        log.warning(
            "[BINGX] %s fingerprint=%s shape=%s response_code=%s response_msg=%s response_keys=%s",
            reason, fingerprint, description, envelope.get("response_code"),
            envelope.get("response_msg"), envelope.get("response_keys"),
        )
        return {
            "status": "error", "error": reason,
            "shape_fingerprint": fingerprint, "shape_summary": description,
            **envelope, "fills": [],
        }

    def first_number(row: dict, names: tuple[str, ...]) -> float | None:
        for key in names:
            value = row.get(key)
            if value in (None, ""):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(number):
                return number
        return None

    def first_text(row: dict, names: tuple[str, ...]) -> str:
        for key in names:
            value = row.get(key)
            if value not in (None, ""):
                return str(value)
        return ""

    fills: list[dict[str, Any]] = []
    for row in rows:
        fill_ts = first_number(row, (
            "time", "tradeTime", "trade_time", "fillTime", "closeTime", "tradeTimestamp",
            "timestamp", "transactTime", "ts", "createTime",
        ))
        if fill_ts is not None and 0 < fill_ts < 100_000_000_000:
            fill_ts *= 1000.0
        qty = first_number(row, (
            "qty", "quantity", "volume", "tradeVolume", "executedQty", "fillQty", "dealVolume",
        ))
        price = first_number(row, ("price", "tradePrice", "fillPrice", "avgPrice", "dealPrice"))
        reported_fee_asset = first_text(row, ("feeAsset", "commissionAsset", "feeCurrency", "currency", "asset")).upper()
        # Never infer the commission asset from a query filter: VST gateways
        # may reject that filter, and fee currency must be explicit or verified
        # separately from contract metadata.
        normalized_fee_asset = reported_fee_asset or None
        trade_id = _explicit_identity(row, ("tradeId", "tradeID", "trade_id", "fillId", "fillID", "fill_id", "id"))
        actual_order_id = _explicit_identity(row, ("orderId", "orderID", "order_id"))
        fill_symbol = first_text(row, ("symbol", "contract", "instrument"))
        fill_side = first_text(row, ("side", "tradeSide", "orderSide")).upper()
        position_side = first_text(row, ("positionSide", "positionSideName", "position_side")).upper()
        canonical_symbol = fill_symbol.strip().upper().replace("_", "-").replace("/", "-")
        # Query filters are not evidence. Keep malformed rows visible for the
        # forensic caller, but explicitly mark them unusable as fill proof.
        evidence_valid = bool(
            trade_id and actual_order_id and canonical_symbol == bx
            and fill_side in {"BUY", "SELL"} and position_side in {"LONG", "SHORT"}
            and qty is not None and qty > 0 and price is not None and price > 0
            and fill_ts is not None and fill_ts > 0
        )
        fills.append({
            "trade_id": trade_id or "",
            "order_id": actual_order_id or "",
            "symbol": fill_symbol,
            "side": fill_side,
            "position_side": position_side,
            "price": price,
            "qty": qty,
            "time": int(fill_ts) if fill_ts is not None else None,
            "evidence_valid": evidence_valid,
            "realized_pnl": first_number(row, (
                "realizedPnl", "realizedPNL", "realizedProfit", "realized_profit", "realized_pnl",
            )),
            "fee": first_number(row, (
                "fee", "commission", "tradingFee", "tradeFee", "fillFee", "commissionFee", "transactionFee",
            )),
            "fee_asset": normalized_fee_asset,
            "raw_fill": row,
        })
    # If the endpoint supplies a total record count, it is authoritative. A full
    # final page (returned == page_size == total) is complete, not truncated. When
    # total is absent/unparseable, retain the conservative full-page fallback.
    total_count = None
    if total not in (None, ""):
        try:
            parsed_total = float(total)
            if math.isfinite(parsed_total) and parsed_total >= 0:
                total_count = parsed_total
        except (TypeError, ValueError, OverflowError):
            total_count = None
    has_more = (page_index * page_size < total_count) if total_count is not None else (len(fills) >= page_size)
    return {
        "status": "ok", "fills": fills, "page_index": page_index,
        "page_size": page_size, "returned": len(fills), "total": total,
        "has_more": has_more,
    }


def get_income_history(
    symbol: str | None,
    start_ts: int,
    end_ts: int,
    *,
    limit: int = 1000,
    timeout_sec: float | None = 5.0,
    max_range_requests: int = 64,
) -> dict[str, Any]:
    """Read signed account cashflows (realized PnL, trading fees, funding fees).

    The endpoint returns actual account ledger amounts. Full-history completeness
    is required: a truncated response or an unknown row shape is an error, never
    treated as a zero cost. The API retains only a bounded recent history.
    """
    # BingX documents `symbol` as optional for user income history. A missing
    # symbol requests account-wide rows; callers must then filter by each row's
    # actual symbol before attributing any amount to a contract.
    bx = _normalize_history_symbol(symbol) if symbol not in (None, "") else None
    if symbol not in (None, "") and not bx:
        return {"status": "error", "error": "invalid_or_unknown_income_symbol", "records": [], "complete": False}
    try:
        start_ts, end_ts, limit = int(start_ts), int(end_ts), int(limit)
    except (TypeError, ValueError):
        return {"status": "error", "error": "invalid_income_history_parameters", "records": [], "complete": False}
    if start_ts <= 0 or end_ts <= start_ts or limit < 1:
        return {"status": "error", "error": "invalid_income_history_range_or_limit", "records": [], "complete": False}
    limit = min(limit, 1000)
    seen: dict[str, tuple] = {}
    request_count = 0
    last_shape_diagnostics: dict[str, Any] = {}
    # Bound recursive time-range splitting so a dense account history cannot
    # turn a single recovery into thousands of signed API requests. Callers
    # doing secondary/background reconciliation may choose a smaller budget;
    # exhausting it is an explicit incomplete-data error, never a partial total.
    try:
        max_range_requests = max(1, min(64, int(max_range_requests)))
    except (TypeError, ValueError, OverflowError):
        return {"status": "error", "error": "invalid_income_history_request_budget", "records": [], "complete": False}

    def fetch_range(lo: int, hi: int, depth: int = 0) -> tuple[list[dict] | None, str | None]:
        nonlocal request_count
        if request_count >= max_range_requests:
            return None, "income_history_query_budget_exhausted"
        request_count += 1
        params = {"startTime": lo, "endTime": hi, "limit": limit}
        if bx:
            params["symbol"] = bx
        request_metadata: dict[str, Any] = {}
        try:
            response = _request(
                "GET", INCOME_HISTORY_PATH, params, signed=True,
                timeout_sec=timeout_sec, retryable=True,
                response_metadata=request_metadata,
            )
        except Exception as exc:
            last_shape_diagnostics.update({
                "transport_error": type(exc).__name__,
                **_response_envelope_diagnostics(None, request_metadata),
            })
            return None, f"request_exception:{type(exc).__name__}"
        envelope = _response_envelope_diagnostics(response, request_metadata)
        http_status = request_metadata.get("http_status")
        if http_status is not None:
            try:
                parsed_http_status = int(http_status)
            except (TypeError, ValueError, OverflowError):
                parsed_http_status = 0
            if not 200 <= parsed_http_status < 300:
                last_shape_diagnostics.update(envelope)
                return None, f"income_history_http_status_error:{http_status}"
        if not isinstance(response, dict) or response.get("code") not in (0, "0"):
            err = response.get("msg", response) if isinstance(response, dict) else response
            last_shape_diagnostics.update(envelope)
            return None, str(err)
        data = response.get("data")
        income_row_keys = (
            "list", "rows", "records", "income", "incomeList", "income_list",
            "incomeRecords", "income_records", "incomeHistory", "income_history",
            "incomeData", "income_data", "incomeHistoryList", "income_history_list",
            "incomeRecordsList", "income_records_list", "dataList", "data_list",
            "result", "data", "resultData", "response",
        )
        income_recursive_wrappers = frozenset({
            "result", "data", "resultData", "response",
            "income", "incomeHistory", "income_history", "incomeData", "income_data",
            "incomeRecords", "income_records", "incomeList", "income_list",
            "incomeHistoryList", "income_history_list", "records", "rows",
            "dataList", "data_list", "incomeRecordsList", "income_records_list",
        })
        rows, meta = _extract_known_rows(
            data, income_row_keys, recursive_wrapper_keys=income_recursive_wrappers,
        )
        if rows is None:
            fp, desc = _shape_fingerprint(data)
            envelope = _response_envelope_diagnostics(response, request_metadata)
            log.warning(
                "[BINGX] income history unexpected shape fingerprint=%s shape=%s response_code=%s response_msg=%s response_keys=%s",
                fp, desc, envelope.get("response_code"), envelope.get("response_msg"), envelope.get("response_keys"),
            )
            # Keep the accounting result UNKNOWN, but propagate only structural
            # diagnostics (keys/types), never raw account values, to health/alerts.
            last_shape_diagnostics.update({
                "shape_fingerprint": fp, "shape_summary": desc,
                "data_type": type(data).__name__, **envelope,
            })
            return None, "income_history_unexpected_data_shape"
        if len(rows) < limit:
            return rows, None
        # `user/income` has no offset cursor. Split saturated ranges by time rather
        # than assuming the first limit rows represent the whole ledger.
        if depth >= 12 or hi - lo <= 1:
            return None, "income_history_range_still_truncated_after_time_split"
        mid = (lo + hi) // 2
        left, left_error = fetch_range(lo, mid, depth + 1)
        if left_error:
            return None, left_error
        right, right_error = fetch_range(mid + 1, hi, depth + 1)
        if right_error:
            return None, right_error
        return (left or []) + (right or []), None

    rows, error = fetch_range(start_ts, end_ts)
    if error or rows is None:
        result = {"status": "error", "error": error or "income_history_unavailable", "records": [], "complete": False}
        result.update(last_shape_diagnostics)
        return result

    records: list[dict[str, Any]] = []
    for row in rows:
        def first_number(names: tuple[str, ...]) -> float | None:
            for key in names:
                value = row.get(key)
                if value in (None, ""):
                    continue
                try:
                    number = float(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(number):
                    return number
            return None
        def first_text(names: tuple[str, ...]) -> str:
            for key in names:
                value = row.get(key)
                if value not in (None, ""):
                    return str(value)
            return ""
        amount = first_number(("income", "amount", "cashFlow", "cashflow"))
        timestamp = first_number(("time", "timestamp", "ts", "createTime", "transactTime"))
        if timestamp is not None and 0 < timestamp < 100_000_000_000:
            timestamp *= 1000.0
        if amount is None or timestamp is None or timestamp <= 0 or int(timestamp) != timestamp:
            return {"status": "error", "error": "income_history_record_missing_amount_or_time", "records": [], "complete": False}
        record = {
            "record_id": _explicit_identity(row, ("tranId", "transactionId", "transId", "id")) or "",
            "trade_id": _explicit_identity(row, ("tradeId", "tradeID", "trade_id")) or "",
            "order_id": _explicit_identity(row, ("orderId", "orderID", "order_id")) or "",
            # Do not infer a missing row symbol from the query filter; an unidentifiable
            # ledger row must not be silently attributed to the requested contract.
            "symbol": first_text(("symbol", "contract", "instrument")).upper(),
            "income_type": first_text(("incomeType", "income_type", "type")).upper(),
            "amount": amount,
            "asset": first_text(("asset", "currency")).upper(),
            "time": int(timestamp),
            "info": first_text(("info", "remark", "description")),
            "raw_income": row,
        }
        identity = record["record_id"]
        if not identity and record["income_type"] != "TRANSFER":
            return {"status": "error", "error": "income_history_record_missing_identity", "records": [], "complete": False}
        # Preserve exact amount evidence for duplicate comparison rather than
        # silently collapsing distinct decimals through binary float rounding.
        exact_amount = None
        for key in ("income", "amount", "cashFlow", "cashflow"):
            try:
                value = Decimal(str(row.get(key)))
            except (InvalidOperation, ValueError, TypeError):
                continue
            if value.is_finite():
                exact_amount = value
                break
        if exact_amount is None:
            return {"status": "error", "error": "income_history_record_missing_exact_amount", "records": [], "complete": False}
        signature = (record["symbol"], record["income_type"], exact_amount,
                     record["asset"], record["time"], record["trade_id"], record["order_id"])
        if identity:
            if identity in seen:
                if seen[identity] != signature:
                    return {"status": "error", "error": "income_history_conflicting_duplicate_identity", "records": [], "complete": False}
                continue
            seen[identity] = signature
        # Untied transfers are explicitly not a trade cashflow proof; do not
        # deduplicate them using a fabricated identity.
        records.append(record)
    records.sort(key=lambda item: (item["time"], item["record_id"]))
    return {
        "status": "ok", "records": records, "complete": True,
        "symbol": bx, "query_scope": "SYMBOL" if bx else "ACCOUNT_WIDE",
        "start_ts": start_ts, "end_ts": end_ts,
        "returned": len(records), "source": "BINGX_USER_INCOME", "query_count": request_count,
    }


def filter_income_history_by_symbol(response: dict[str, Any], symbol: str) -> dict[str, Any]:
    """Strictly filter a complete account-wide income response to one contract.

    Transfers without a contract symbol are irrelevant to position PnL and are
    skipped. Every other row must identify its own symbol; unknown rows make the
    result incomplete rather than being guessed into the requested contract.
    """
    if not isinstance(response, dict) or response.get("status") != "ok" or response.get("complete") is not True:
        return {"status": "error", "error": "account_wide_income_response_incomplete", "records": [], "complete": False}
    target = canonical_contract_symbol(symbol)
    if not target or not target.isascii():
        return {"status": "error", "error": "invalid_or_unresolved_income_symbol", "records": [], "complete": False}
    rows = response.get("records")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        return {"status": "error", "error": "account_wide_income_records_invalid", "records": [], "complete": False}
    filtered: list[dict] = []
    for row in rows:
        kind = str(row.get("income_type") or "").upper()
        row_symbol_raw = row.get("symbol")
        if not row_symbol_raw:
            if kind == "TRANSFER":
                continue
            return {
                "status": "error", "error": "account_wide_income_row_missing_symbol",
                "records": [], "complete": False,
            }
        row_symbol = canonical_contract_symbol(str(row_symbol_raw))
        if not row_symbol or not row_symbol.isascii():
            return {
                "status": "error", "error": "account_wide_income_row_symbol_unresolved",
                "records": [], "complete": False,
            }
        if row_symbol == target:
            filtered.append(row)
    result = dict(response)
    result.update({
        "records": filtered,
        "symbol": target,
        "query_scope": "ACCOUNT_WIDE_FILTERED_BY_ROW_SYMBOL",
        "returned": len(filtered),
        "account_wide_returned": len(rows),
    })
    return result

def cancel_order(symbol: str, order_id: str | int) -> dict:
    bx = to_bx_symbol(symbol)
    if not bx:
        return {"status": "error", "error": "contract_not_found"}

    return _request("DELETE", ORDER_PATH, {"symbol": bx, "orderId": str(order_id)}, signed=True)


def has_open_position(symbol: str, direction: str) -> bool:
    bx = to_bx_symbol(symbol)
    if not bx:
        return False

    want = "LONG" if direction.upper() == "LONG" else "SHORT"
    positions = get_positions()
    if not positions:
        # An account-wide empty snapshot is not enough to authorize a new entry:
        # VST has intermittently returned a false empty collection. Confirm the
        # requested direction through fresh symbol-scoped connections.
        first = get_position_directional(symbol, want, close_connection=True)
        first_status = str(first.get("status", "")).lower()
        if first_status == "found":
            return True
        if first_status != "not_found":
            raise RuntimeError(f"directional position state is unknown: {first.get('error') or first_status}")
        time.sleep(0.5)
        second = get_position_directional(symbol, want, close_connection=True)
        second_status = str(second.get("status", "")).lower()
        if second_status == "found":
            return True
        if second_status != "not_found":
            raise RuntimeError(f"directional position confirmation is unknown: {second.get('error') or second_status}")
        return False

    for p in positions:
        if str(p.get("symbol", "")).upper() != bx:
            continue
        position_side = str(p.get("positionSide", "")).strip().upper()
        try:
            amt = float(p.get("positionAmt", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            amt = 0.0

        if amt == 0:
            continue

        # In hedge mode, BingX reports positionAmt as a magnitude for both
        # LONG and SHORT positions. Trust a recognized positionSide instead of
        # inferring direction from the amount's sign. Fall back to signed amount
        # only for one-way/legacy payloads that do not expose LONG/SHORT.
        if position_side in {"LONG", "SHORT"}:
            if position_side == want:
                return True
            continue

        if (want == "LONG" and amt > 0) or (want == "SHORT" and amt < 0):
            return True
    return False


def _trade_digest(trade_id: str) -> str:
    return hashlib.sha256(str(trade_id).upper().encode()).hexdigest().upper()[:16]


def _new_open_client_order_id(bx_symbol: str, trade_id: str, retry_index: int = 0) -> str:
    # BingX clientOrderId is constrained to alphanumeric identifiers.
    # The first attempt keeps the historical deterministic ID; a retry is a
    # distinct deterministic ID so a confirmed CANCELED/EXPIRED order is never
    # reused as a new order.
    suffix = "" if retry_index <= 0 else f":RETRY:{int(retry_index)}"
    digest = hashlib.sha256(f"{bx_symbol}:{trade_id}{suffix}".encode()).hexdigest().upper()[:24]
    return f"EVTOPEN{digest}"


def _resolve_submitted_market_entry_order(
    symbol: str,
    direction: str,
    *,
    order_id: str | None = None,
    client_order_id: str,
    post_response: dict | None = None,
    pre_entry_position_absent: bool = False,
) -> dict:
    """Resolve a submitted MARKET entry to a terminal exchange order state.

    A successful POST acknowledgement or the presence of an order ID is not a
    fill confirmation. Active orders are canceled and queried until a terminal
    state is observed. Any unresolved state is returned as UNKNOWN and must not
    be retried as a new entry.
    """
    requested_order_id = str(order_id or "").strip()
    try:
        queried = (
            get_order(symbol, requested_order_id)
            if requested_order_id
            else get_order_by_client_order_id(symbol, client_order_id)
        )
    except Exception as exc:
        queried = {"status": "error", "error": f"order_lookup_exception:{type(exc).__name__}:{exc}"}

    # BingX may acknowledge a MARKET order as FILLED while the first orderId
    # lookup briefly returns 109421. Retry the *same* identity via clientOrderId
    # before considering a position-based fallback; never replay the POST.
    if isinstance(queried, dict) and queried.get("status") == "absent" and int(_safe_float(queried.get("code"), 0)) == 109421 and requested_order_id:
        time.sleep(0.2)
        try:
            client_lookup = get_order_by_client_order_id(symbol, client_order_id)
        except Exception as exc:
            client_lookup = {"status": "error", "error": f"client_order_lookup_exception:{type(exc).__name__}"}
        if isinstance(client_lookup, dict) and client_lookup.get("status") == "ok":
            queried = client_lookup
        elif isinstance(client_lookup, dict) and client_lookup.get("status") == "absent" and int(_safe_float(client_lookup.get("code"), 0)) == 109421:
            post_data = (post_response or {}).get("data") if isinstance(post_response, dict) else None
            post_order = post_data.get("order") if isinstance(post_data, dict) else None
            post_order = post_order if isinstance(post_order, dict) else (post_data if isinstance(post_data, dict) else {})
            post_status = str(post_order.get("status") or "").upper()
            post_qty = _safe_float(post_order.get("executedQty") or post_order.get("cumQty"), 0.0)
            post_avg = _safe_float(post_order.get("avgPrice") or post_order.get("avgFillPrice"), 0.0)
            if pre_entry_position_absent and post_status == "FILLED" and math.isfinite(post_qty) and post_qty > 0:
                time.sleep(0.25)
                try:
                    position_snapshot = get_position_directional(symbol, str(direction).upper(), close_connection=True)
                except Exception as exc:
                    position_snapshot = {"status": "error", "error": f"post_ack_position_lookup_exception:{type(exc).__name__}"}
                if isinstance(position_snapshot, dict) and str(position_snapshot.get("status", "")).lower() == "found":
                    position_qty = abs(_safe_float(position_snapshot.get("positionAmt"), 0.0))
                    position_avg = _safe_float(position_snapshot.get("avgPrice") or position_snapshot.get("entryPrice"), 0.0)
                    qty_tolerance = max(1e-8, post_qty * 0.01)
                    if (math.isfinite(position_qty) and position_qty > 0
                            and abs(position_qty - post_qty) <= qty_tolerance
                            and math.isfinite(position_avg) and position_avg > 0):
                        return {
                            "resolution": "filled", "order_id": requested_order_id,
                            "client_order_id": client_order_id, "order_status": "FILLED",
                            "executed_qty": position_qty, "avg_price": post_avg or position_avg,
                            "order_lookup": {"status": "absent", "code": 109421, "fallback": "post_filled_position_confirmed", "client_lookup": client_lookup},
                            "position_snapshot": position_snapshot,
                            "fill_confirmation_source": "POST_FILLED_PLUS_DIRECTIONAL_POSITION",
                        }
            queried = {"status": "absent", "error": "order_not_found_by_order_id_or_client_order_id", "code": 109421,
                       "order_id": requested_order_id, "client_order_id": client_order_id,
                       "client_lookup": client_lookup}
        else:
            queried = client_lookup

    if not isinstance(queried, dict) or queried.get("status") != "ok":
        return {
            "resolution": "unknown",
            "lookup_failed": True,
            "error": str((queried or {}).get("error") or "entry_order_lookup_failed") if isinstance(queried, dict) else "entry_order_lookup_invalid_response",
            "order_id": requested_order_id or None,
            "client_order_id": client_order_id,
            "order_lookup": queried,
        }

    resolved_order_id = str(queried.get("order_id") or requested_order_id or "").strip()
    if not resolved_order_id:
        return {
            "resolution": "unknown", "lookup_failed": True,
            "error": "entry_order_lookup_did_not_return_order_id",
            "order_id": None, "client_order_id": client_order_id,
            "order_lookup": queried,
        }
    if requested_order_id and resolved_order_id != requested_order_id:
        return {
            "resolution": "unknown", "lookup_failed": True,
            "error": "entry_order_lookup_order_id_mismatch",
            "order_id": requested_order_id, "resolved_order_id": resolved_order_id,
            "client_order_id": client_order_id, "order_lookup": queried,
        }
    queried_client_order_id = str(queried.get("client_order_id") or "").strip()
    if queried_client_order_id and client_order_id and queried_client_order_id.upper() != str(client_order_id).strip().upper():
        return {
            "resolution": "unknown", "lookup_failed": True,
            "error": "entry_order_lookup_client_order_id_mismatch",
            "order_id": resolved_order_id, "client_order_id": client_order_id,
            "resolved_client_order_id": queried_client_order_id, "order_lookup": queried,
        }

    terminal_states = {"FILLED", "CANCELED", "CANCELLED", "EXPIRED", "REJECTED", "FAILED"}
    active_states = {"NEW", "PENDING", "PARTIALLY_FILLED", "PARTIALLYFILLED"}
    order_status = str(queried.get("order_status") or "").strip().upper()
    raw_executed_qty = queried.get("executed_qty")
    try:
        executed_qty = float(raw_executed_qty) if raw_executed_qty is not None else None
    except (TypeError, ValueError, OverflowError):
        executed_qty = None
    if executed_qty is not None and (not math.isfinite(executed_qty) or executed_qty < 0):
        executed_qty = None
    avg_price = _safe_float(queried.get("avg_price"), 0.0)
    if not math.isfinite(avg_price) or avg_price < 0:
        avg_price = 0.0
    cancel_response = None

    if order_status in active_states:
        latest_query = queried
        for cancel_attempt in range(3):
            try:
                cancel_response = cancel_order(symbol, resolved_order_id)
            except Exception as exc:
                cancel_response = {"status": "error", "error": f"cancel_exception:{type(exc).__name__}:{exc}"}
            try:
                latest_query = get_order(symbol, resolved_order_id)
            except Exception as exc:
                latest_query = {"status": "error", "error": f"order_recheck_exception:{type(exc).__name__}:{exc}"}
            latest_status = str(latest_query.get("order_status") or "").strip().upper() if isinstance(latest_query, dict) else ""
            if isinstance(latest_query, dict) and latest_query.get("status") == "ok" and latest_status in terminal_states:
                queried = latest_query
                order_status = latest_status
                raw_executed_qty = queried.get("executed_qty")
                try:
                    executed_qty = float(raw_executed_qty) if raw_executed_qty is not None else None
                except (TypeError, ValueError, OverflowError):
                    executed_qty = None
                if executed_qty is not None and (not math.isfinite(executed_qty) or executed_qty < 0):
                    executed_qty = None
                avg_price = _safe_float(queried.get("avg_price"), 0.0)
                if not math.isfinite(avg_price) or avg_price < 0:
                    avg_price = 0.0
                break
            if cancel_attempt < 2:
                time.sleep(0.2 * (cancel_attempt + 1))
        else:
            try:
                position_snapshot = get_position_directional(symbol, str(direction).upper())
            except Exception as exc:
                position_snapshot = {"status": "error", "error": f"position_lookup_exception:{type(exc).__name__}:{exc}"}
            return {
                "resolution": "unknown",
                "cancel_unconfirmed": True,
                "error": "entry_order_remains_active_or_unresolved_after_cancel_attempts",
                "order_id": resolved_order_id,
                "client_order_id": client_order_id,
                "order_status": order_status or "UNKNOWN",
                "executed_qty": executed_qty,
                "avg_price": avg_price,
                "cancel_response": cancel_response,
                "order_lookup": latest_query,
                "position_snapshot": position_snapshot,
            }

    if order_status in terminal_states:
        if executed_qty is not None and executed_qty > 0:
            return {
                "resolution": "filled", "order_id": resolved_order_id,
                "client_order_id": client_order_id, "order_status": order_status,
                "executed_qty": executed_qty, "avg_price": avg_price,
                "order_lookup": queried, "cancel_response": cancel_response,
            }
        if order_status == "FILLED":
            # A terminal FILLED state with no usable executedQty is malformed for
            # sizing/protection. Accept only if the directional position snapshot
            # independently supplies a valid non-zero quantity and average price.
            try:
                position_snapshot = get_position_directional(symbol, str(direction).upper())
            except Exception as exc:
                position_snapshot = {"status": "error", "error": f"position_lookup_exception:{type(exc).__name__}:{exc}"}
            if isinstance(position_snapshot, dict) and str(position_snapshot.get("status", "")).lower() == "found":
                position_qty = abs(_safe_float(position_snapshot.get("positionAmt"), 0.0))
                position_avg = _safe_float(position_snapshot.get("avgPrice") or position_snapshot.get("entryPrice"), 0.0)
                if math.isfinite(position_qty) and position_qty > 0 and math.isfinite(position_avg) and position_avg > 0:
                    return {
                        "resolution": "filled", "order_id": resolved_order_id,
                        "client_order_id": client_order_id, "order_status": order_status,
                        "executed_qty": position_qty, "avg_price": position_avg,
                        "order_lookup": queried, "position_snapshot": position_snapshot,
                    }
            return {
                "resolution": "unknown", "error": "FILLED_entry_order_has_no_executed_quantity_or_confirmed_position",
                "order_id": resolved_order_id, "client_order_id": client_order_id,
                "order_status": order_status, "order_lookup": queried,
                "position_snapshot": position_snapshot,
            }
        if order_status in {"CANCELED", "CANCELLED", "EXPIRED", "REJECTED", "FAILED"}:
            if executed_qty is None:
                return {
                    "resolution": "unknown",
                    "error": f"{order_status}_entry_order_missing_trustworthy_executed_quantity",
                    "order_id": resolved_order_id,
                    "client_order_id": client_order_id,
                    "order_status": order_status,
                    "executed_qty": None,
                    "order_lookup": queried,
                }
            if executed_qty == 0:
                return {
                    "resolution": "retryable_zero_fill", "order_id": resolved_order_id,
                    "client_order_id": client_order_id, "order_status": order_status,
                    "executed_qty": 0.0, "order_lookup": queried,
                }

    return {
        "resolution": "unknown", "error": f"entry_order_has_unrecognized_or_nonterminal_status:{order_status or 'UNKNOWN'}",
        "order_id": resolved_order_id, "client_order_id": client_order_id,
        "order_status": order_status or "UNKNOWN", "executed_qty": executed_qty,
        "order_lookup": queried,
    }


def preflight_market_entry(
    symbol: str, direction: str, tp_levels: list[dict], stop_loss_pct: float,
    *, min_effective_weighted_rr: float | None = None, sizing_price: float | None = None,
) -> dict[str, Any]:
    """Size a new entry and prove its two TP legs are executable before MARKET."""
    stop_loss_pct = _safe_float(stop_loss_pct)
    if str(direction).upper() not in {"LONG", "SHORT"} or not 0 < stop_loss_pct < 100:
        return {"status": "rejected", "error": "invalid_direction_or_stop", "symbol": symbol}
    if not isinstance(tp_levels, list) or not tp_levels or any(
        not isinstance(x, dict) or _safe_float(x.get("close_fraction")) <= 0
        or _safe_float(x.get("pnl_pct")) <= 0
        or (str(direction).upper() == "SHORT" and _safe_float(x.get("pnl_pct")) >= 100)
        for x in tp_levels
    ):
        return {"status": "rejected", "error": "invalid_tp_levels", "symbol": symbol}
    bx = to_bx_symbol(symbol)
    contract = get_contract(symbol) or {}
    if not bx or not contract_exists(symbol):
        return {"status": "rejected", "error": "contract_unavailable", "symbol": bx}
    try:
        precision = int(contract.get("quantityPrecision") or 0)
        min_qty = float(contract.get("tradeMinQuantity") or contract.get("minQty") or 0)
        min_notional = float(contract.get("tradeMinUSDT") or contract.get("minNotional") or contract.get("minSizeUsd") or 0)
        max_leverage = int(contract.get("maxShortLeverage" if str(direction).upper() == "SHORT" else "maxLongLeverage") or contract.get("maxLeverage") or MAX_LEVERAGE)
    except (TypeError, ValueError, OverflowError) as exc:
        return {"status": "rejected", "error": f"invalid_contract_parameters:{exc}", "symbol": bx}
    if (precision < 0 or not math.isfinite(min_qty) or not math.isfinite(min_notional)
            or min_qty < 0 or min_notional < 0 or max_leverage <= 0):
        return {"status": "rejected", "error": "invalid_contract_minimums_or_precision", "symbol": bx}
    sizing_price = sizing_price if sizing_price is not None else _current_close_price(symbol)
    sizing_price = _safe_float(sizing_price)
    if sizing_price <= 0:
        return {"status": "rejected", "error": "live_sizing_price_unavailable", "symbol": bx}
    leverage = min(LEVERAGE, MAX_LEVERAGE, max_leverage)
    raw_qty = (MARGIN_USDT * leverage) / max(float(sizing_price), 1e-12)
    step = Decimal(1).scaleb(-precision)
    qty = float(Decimal(str(raw_qty)).quantize(step, rounding=ROUND_DOWN))
    metadata = {
        "quantityPrecision": contract.get("quantityPrecision"),
        "tradeMinQuantity": contract.get("tradeMinQuantity"),
        "size": contract.get("size"),
        "tradeMinUSDT": contract.get("tradeMinUSDT"),
    }
    base = {"symbol": bx, "contract_metadata": metadata, "qty": qty,
            "sizing_price": float(sizing_price), "leverage": leverage,
            "min_qty": min_qty, "min_notional": min_notional,
            "notional_usdt": qty * float(sizing_price), "quantity_precision": precision}
    if qty <= 0 or qty + 1e-12 < min_qty:
        return {"status": "rejected", **base, "error": f"qty={qty} below tradeMinQuantity={min_qty}"}
    if min_notional > 0 and qty * float(sizing_price) + 1e-12 < min_notional:
        return {"status": "rejected", **base, "error": f"notional={qty*float(sizing_price):.8g} below tradeMinUSDT={min_notional:.8g}"}
    levels = [dict(x) for x in tp_levels if isinstance(x, dict)]
    if REQUIRE_MULTI_TP and len(levels) != 2:
        return {"status": "rejected", **base, "error": f"REQUIRE_MULTI_TP requires exactly 2 TP levels; got {len(levels)}"}
    try:
        quantities = _allocate_tp_quantities(
            position_qty=qty, precision=precision, min_qty=min_qty,
            fractions=[float(x.get("close_fraction", 0)) for x in levels],
        )
        effective_levels = [
            {"leg": str(level.get("leg") or f"tp{i+1}"), "pnl_pct": float(level.get("pnl_pct", 0)),
             "close_fraction": q / qty, "qty": q}
            for i, (level, q) in enumerate(zip(levels, quantities))
        ]
    except (TypeError, ValueError, ArithmeticError) as exc:
        return {"status": "rejected", **base, "error": f"two_tp_preflight_failed:{exc}"}
    effective_rr = _effective_weighted_rr(effective_levels, float(stop_loss_pct))
    rr_floor = _safe_float(min_effective_weighted_rr, MIN_EFFECTIVE_WEIGHTED_RR) if min_effective_weighted_rr is not None else MIN_EFFECTIVE_WEIGHTED_RR
    # 0.01 RR tolerance accounts only for the final precision step; it does not
    # permit switching to a single TP or changing the target ladder.
    if effective_rr is None or not math.isfinite(effective_rr) or effective_rr + 0.01 < rr_floor:
        return {"status": "rejected", **base, "tp_quantities": quantities,
                "effective_weighted_rr": effective_rr, "minimum_effective_weighted_rr": rr_floor,
                "error": "effective_weighted_rr_below_preflight_floor"}
    return {"status": "ok", **base, "tp_quantities": quantities,
            "effective_tp_levels": effective_levels, "effective_weighted_rr": effective_rr,
            "minimum_effective_weighted_rr": rr_floor}


def open_market(symbol: str, direction: str, price: float, trade_id: str, *, pre_entry_position_absent: bool = False, preflight_result: dict | None = None) -> dict:
    direction = str(direction).upper()
    if direction not in {"LONG", "SHORT"}:
        return {"status": "error", "error": f"invalid direction={direction}"}
    if REQUIRE_MULTI_TP:
        if (not isinstance(preflight_result, dict) or preflight_result.get("status") != "ok"
                or len(preflight_result.get("tp_quantities") or []) != 2):
            return {"status": "error", "error": "required_two_tp_preflight_missing_or_invalid", "symbol": symbol}
        rr_value = _safe_float(preflight_result.get("effective_weighted_rr"), 0.0)
        rr_floor = max(MIN_EFFECTIVE_WEIGHTED_RR, _safe_float(preflight_result.get("minimum_effective_weighted_rr")))
        if rr_value <= 0 or rr_value + 0.01 < rr_floor:
            return {"status": "error", "error": "effective_weighted_rr_below_preflight_floor", "symbol": symbol,
                    "tp_preflight": preflight_result}

    bx = to_bx_symbol(symbol)
    if not bx:
        return {"status": "error", "error": "contract_not_found"}

    c = get_contract(symbol) or {}
    if not contract_exists(symbol):
        return {"status": "error", "error": "contract_unavailable", "symbol": bx}

    try:
        if has_open_position(symbol, direction):
            return {"status": "existing_position", "symbol": bx, "direction": direction}
    except Exception as exc:
        return {"status": "error", "error": f"position_check_failed: {exc}", "symbol": bx}

    try:
        prec = int(c.get("quantityPrecision") or 0)
        min_qty = float(c.get("tradeMinQuantity") or c.get("minQty") or 0)
        min_usdt = float(c.get("tradeMinUSDT") or c.get("minNotional") or c.get("minSizeUsd") or 0)
        max_lev = int(c.get("maxShortLeverage" if direction == "SHORT" else "maxLongLeverage") or c.get("maxLeverage") or MAX_LEVERAGE)
    except (TypeError, ValueError) as exc:
        return {"status": "error", "error": f"invalid contract parameters: {exc}", "symbol": bx}
    if prec < 0:
        return {"status": "error", "error": "invalid negative quantity precision", "symbol": bx}

    contract_metadata = {
        "quantityPrecision": c.get("quantityPrecision"), "tradeMinQuantity": c.get("tradeMinQuantity"),
        "size": c.get("size"), "tradeMinUSDT": c.get("tradeMinUSDT"),
    }
    if isinstance(preflight_result, dict):
        if preflight_result.get("status") != "ok":
            return {"status": "error", "error": str(preflight_result.get("error") or "TP preflight rejected"),
                    "symbol": bx, "tp_preflight": preflight_result}
        if (int(_safe_float(preflight_result.get("quantity_precision"), -1)) != prec
                or abs(_safe_float(preflight_result.get("min_qty"), -1)-min_qty) > 1e-12
                or abs(_safe_float(preflight_result.get("min_notional"), -1)-min_usdt) > 1e-12):
            return {"status": "error", "error": "contract_metadata_changed_after_tp_preflight", "symbol": bx,
                    "tp_preflight": preflight_result}
        sizing_price = _safe_float(preflight_result.get("sizing_price"), 0.0)
        qty = _safe_float(preflight_result.get("qty"), 0.0)
        leverage = int(_safe_float(preflight_result.get("leverage"), 0))
        if sizing_price <= 0 or qty <= 0 or leverage <= 0:
            return {"status": "error", "error": "invalid_tp_preflight_result", "symbol": bx}
    else:
        sizing_price = _current_close_price(symbol)
        if sizing_price is None or sizing_price <= 0:
            return {"status": "error", "error": "live sizing price unavailable", "symbol": bx}
        leverage = min(LEVERAGE, MAX_LEVERAGE, max_lev)
        # Contract ``size`` remains informational; do not multiply base quantity by it.
        target_notional_usdt = MARGIN_USDT * leverage
        qty = target_notional_usdt / max(sizing_price, 1e-12)
        q = Decimal(str(qty)).quantize(Decimal(1).scaleb(-prec), rounding=ROUND_DOWN)
        qty = float(q)

    # The preflight snapshot supplies the intended two-leg allocation. The
    # confirmed fill is still checked independently by ensure_directional_protection;
    # strict new-entry mode rolls back instead of downgrading to a single TP.

    if qty <= 0 or qty < min_qty:
        return {
            "status": "error",
            "error": f"qty={qty} < min_qty={min_qty} at configured leverage={leverage}",
            "symbol": bx, "qty": qty, "min_qty": min_qty,
            "leverage": leverage, "sizing_price": sizing_price,
        }

    notional_usdt = qty * sizing_price
    if min_usdt > 0 and notional_usdt + 1e-12 < min_usdt:
        return {
            "status": "error",
            "error": f"notional={notional_usdt:.8g} < min_notional={min_usdt:.8g} at configured leverage={leverage}",
            "symbol": bx, "qty": qty, "min_qty": min_qty,
            "min_notional": min_usdt, "notional_usdt": notional_usdt,
            "leverage": leverage, "sizing_price": sizing_price,
        }

    if not _set_leverage(bx, leverage, direction):
        return {"status": "error", "error": f"failed to set leverage={leverage} for {direction}", "symbol": bx, "leverage": leverage}

    side = "BUY" if direction == "LONG" else "SELL"
    client_order_id = _new_open_client_order_id(bx, trade_id)

    params = {
        "symbol": bx,
        "side": side,
        "positionSide": direction,
        "type": "MARKET",
        "quantity": f"{qty:.{prec}f}",
        "clientOrderId": client_order_id,
    }

    # Every accepted acknowledgement is resolved against the exchange order
    # endpoint. An orderId alone is not proof of a fill. Only a terminal order
    # with a confirmed executed quantity may enter the protection workflow.
    def _opened_result(resolved: dict, *, idempotency: str | None = None, source_response: dict | None = None) -> dict:
        executed_qty = _safe_float(resolved.get("executed_qty"), 0.0)
        avg_price = _safe_float(resolved.get("avg_price"), 0.0)
        result = {
            "status": "opened",
            "symbol": bx,
            "qty": executed_qty,
            "executed_qty": executed_qty,
            "avg_price": avg_price if avg_price > 0 else None,
            "leverage": leverage,
            "sizing_price": sizing_price,
            "signal_price": float(price),
            "order_reference_price": sizing_price,
            "order_id": resolved.get("order_id"),
            "client_order_id": client_order_id,
            "order_status": str(resolved.get("order_status") or "UNKNOWN").upper(),
            "order_lookup": resolved.get("order_lookup"),
            "response": source_response,
            "open_attempt": open_attempt + 1,
            "contract_metadata": contract_metadata,
            "tp_preflight": preflight_result,
        }
        if idempotency:
            result["idempotency"] = idempotency
        if isinstance(resolved.get("position_snapshot"), dict):
            result["entry_position_snapshot"] = resolved["position_snapshot"]
        if resolved.get("cancel_response") is not None:
            result["entry_cancel_response"] = resolved.get("cancel_response")
        return result

    def _retry_with_fresh_client_order_id(resolved: dict) -> bool:
        nonlocal client_order_id
        if open_attempt != 0:
            return False
        retry_client_order_id = _new_open_client_order_id(bx, trade_id, retry_index=1)
        log.warning(
            "[BINGX] Entry order %s is %s with verified zero fills; retrying once with fresh clientOrderId=%s.",
            resolved.get("order_id") or client_order_id, resolved.get("order_status"), retry_client_order_id,
        )
        client_order_id = retry_client_order_id
        params["clientOrderId"] = client_order_id
        return True

    for open_attempt in range(2):
        blocked = _entry_expired()
        if blocked:
            return {"status": "error", "error": blocked, "symbol": bx, "local_trigger_status": blocked}
        response = _request("POST", ORDER_PATH, params)
        if isinstance(response, dict) and response.get("code") == "LOCAL_TRIGGER_REJECTED":
            return {"status": "error", "error": response["msg"], "symbol": bx, "local_trigger_status": response["msg"]}
        transport_error = (
            isinstance(response, dict)
            and response.get("code") == -1
            and "missing bingx credentials" not in str(response.get("msg", "")).lower()
        )
        if isinstance(response, dict) and response.get("code") not in (0, "0") and not transport_error:
            return {
                "status": "error", "error": str(response.get("msg", "")),
                "symbol": bx, "clientOrderId": client_order_id, "response": response,
            }

        ack_order_id = None
        linked_client_order_id = client_order_id
        if not transport_error:
            raw_data = response.get("data") if isinstance(response, dict) else None
            data = raw_data if isinstance(raw_data, dict) else {}
            raw_order = data.get("order")
            order = raw_order if isinstance(raw_order, dict) else {}
            ack_order_id = (
                order.get("orderId") or order.get("orderID")
                or data.get("orderId") or data.get("orderID")
            )
            linked_client_order_id = str(order.get("clientOrderId") or client_order_id)

        log_method = "[BINGX] Resolving MARKET entry %s for %s (%s)..."
        log.warning(log_method, client_order_id, bx, "transport error" if transport_error else "POST acknowledgement")
        resolved = _resolve_submitted_market_entry_order(
            symbol, direction, order_id=str(ack_order_id) if ack_order_id else None,
            client_order_id=linked_client_order_id,
            post_response=response if isinstance(response, dict) else None,
            pre_entry_position_absent=pre_entry_position_absent,
        )
        resolution = str(resolved.get("resolution") or "unknown")

        if resolution == "filled":
            return _opened_result(
                resolved,
                idempotency="order_queried_after_transport_error" if transport_error else None,
                source_response=response if isinstance(response, dict) else None,
            )

        if resolution == "retryable_zero_fill":
            if _retry_with_fresh_client_order_id(resolved):
                continue
            return {
                "status": "unknown",
                "error": "market entry retry exhausted after terminal zero-fill order; event must not be retried blindly",
                "symbol": bx, "order_id": resolved.get("order_id"),
                "client_order_id": client_order_id,
                "order_status": resolved.get("order_status"),
                "executed_qty": 0.0, "retry_exhausted": True,
                "response": response if isinstance(response, dict) else None,
                "order_lookup": resolved.get("order_lookup"),
            }

        # Preserve the existing lost-ACK recovery for a confirmed directional
        # position when the order lookup itself failed and no order identity was
        # supplied by the POST response. A known active order whose cancellation
        # was not verified is never promoted to OPENED.
        if transport_error and resolved.get("lookup_failed") and not resolved.get("cancel_unconfirmed"):
            try:
                live_position = get_position_directional(symbol, direction)
            except Exception as exc:
                live_position = {"status": "error", "error": str(exc)}
            if isinstance(live_position, dict) and str(live_position.get("status", "")).lower() == "found":
                live_qty = abs(_safe_float(live_position.get("positionAmt"), 0.0))
                live_avg = _safe_float(live_position.get("avgPrice") or live_position.get("entryPrice"), 0.0)
                if math.isfinite(live_qty) and live_qty > 0 and math.isfinite(live_avg) and live_avg > 0:
                    return {
                        "status": "opened", "symbol": bx, "qty": live_qty,
                        "executed_qty": live_qty, "avg_price": live_avg,
                        "leverage": leverage, "sizing_price": sizing_price,
                        "signal_price": float(price), "order_reference_price": sizing_price,
                        "order_id": None, "client_order_id": linked_client_order_id,
                        "order_status": "POSITION_CONFIRMED",
                        "entry_ack_missing_order_id": True,
                        "entry_position_snapshot": live_position,
                        "idempotency": "position_verified_after_transport_error",
                        "response": response, "order_lookup": resolved.get("order_lookup"),
                    }

        if not transport_error and not ack_order_id and resolved.get("lookup_failed"):
            # A success envelope without an order ID is still recoverable only
            # when a live directional position is independently visible.
            try:
                live_position = get_position_directional(symbol, direction)
            except Exception as exc:
                live_position = {"status": "error", "error": str(exc)}
            if isinstance(live_position, dict) and str(live_position.get("status", "")).lower() == "found":
                live_qty = abs(_safe_float(live_position.get("positionAmt"), 0.0))
                live_avg = _safe_float(live_position.get("avgPrice") or live_position.get("entryPrice"), 0.0)
                if math.isfinite(live_qty) and live_qty > 0 and math.isfinite(live_avg) and live_avg > 0:
                    return {
                        "status": "opened", "symbol": bx, "qty": live_qty,
                        "executed_qty": live_qty, "avg_price": live_avg,
                        "leverage": leverage, "sizing_price": sizing_price,
                        "signal_price": float(price), "order_reference_price": sizing_price,
                        "order_id": None, "client_order_id": linked_client_order_id,
                        "order_status": "POSITION_CONFIRMED",
                        "entry_ack_missing_order_id": True,
                        "entry_position_snapshot": live_position,
                        "response": response, "order_lookup": resolved.get("order_lookup"),
                    }

        return {
            "status": "unknown",
            "error": str(resolved.get("error") or "market order outcome is not confirmed terminal"),
            "symbol": bx, "qty": qty, "leverage": leverage,
            "sizing_price": sizing_price, "signal_price": float(price),
            "order_reference_price": sizing_price,
            "order_id": resolved.get("order_id") or (str(ack_order_id) if ack_order_id else None),
            "client_order_id": linked_client_order_id,
            "order_status": resolved.get("order_status") or "UNKNOWN",
            "executed_qty": resolved.get("executed_qty", 0.0),
            "entry_ack_missing_order_id": not bool(ack_order_id),
            "entry_order_cancel_unconfirmed": bool(resolved.get("cancel_unconfirmed")),
            "entry_order_resolution_required": not bool(resolved.get("retry_exhausted")),
            "entry_position_snapshot": resolved.get("position_snapshot"),
            "order_lookup": resolved.get("order_lookup"),
            "cancel_response": resolved.get("cancel_response"),
            "response": response if isinstance(response, dict) else None,
            "retry_exhausted": bool(resolved.get("retry_exhausted")),
            "escalation_required": True,
        }

    return {
        "status": "error",
        "error": "market entry retry exhausted",
        "symbol": bx,
        "clientOrderId": client_order_id,
        "retry_exhausted": True,
    }


def emergency_close_position(
    symbol: str,
    direction: str,
    qty: float | None = None,
    reason_token: str | None = None,
    *,
    require_live_position: bool = False,
    require_unprotected_position: bool = False,
    expected_sl_price: float | None = None,
) -> dict:
    """Fail-safe close used when a freshly opened position cannot be protected.

    It never blindly retries the same MARKET request. After each POST we query
    the live directional position and, when necessary, close only the remaining
    quantity with a fresh clientOrderId. This keeps the emergency path idempotent
    even when the exchange acknowledgement is lost.

    ``require_live_position`` is used after an entry order was independently
    confirmed FILLED. In that case, two ``not_found`` position reads are not
    proof that the position was closed: the position endpoint may be lagging.
    The function returns UNKNOWN and submits no close order until the directional
    position becomes visible, allowing the caller to retain quarantine.

    ``require_unprotected_position`` is reserved for protection reconciliation.
    Immediately before a MARKET POST, the function re-reads open protection and
    the directional position. A valid SL for the stable live quantity aborts the
    close; an unavailable/unstable read also aborts it. The caller must provide
    the expected SL price so the guard verifies the exact intended protection.
    """
    direction = str(direction).upper()
    if direction not in {"LONG", "SHORT"}:
        return {"status": "error", "error": f"invalid direction={direction}"}
    # This engine only supports Hedge Mode. BingX explicitly rejects reduceOnly
    # in Hedge Mode; never add it and never retry a failed close with that flag
    # removed. A mismatched configured mode is a hard error before any POST.
    if POSITION_MODE != "HEDGE":
        return {"status": "error", "error": f"unsupported_position_mode_for_directional_close:{POSITION_MODE}", "escalation_required": True}
    actual_mode = get_position_mode()
    if actual_mode.get("status") != "ok":
        return {"status": "error", "error": actual_mode.get("error", "position_mode_unknown"), "escalation_required": True}
    if actual_mode.get("mode") != "HEDGE":
        return {"status": "error", "error": f"exchange_position_mode_mismatch_for_directional_close:{actual_mode.get('mode')}", "escalation_required": True}
    bx_symbol = to_bx_symbol(symbol)
    contract = get_contract(symbol)
    if not bx_symbol or not contract:
        return {"status": "error", "error": "contract_not_found"}
    if require_unprotected_position:
        try:
            expected_sl_price = float(expected_sl_price)
        except (TypeError, ValueError, OverflowError):
            return {"status": "error", "error": "expected_sl_price_required_for_unprotected_close_guard"}
        if not math.isfinite(expected_sl_price) or expected_sl_price <= 0:
            return {"status": "error", "error": "invalid_expected_sl_price_for_unprotected_close_guard"}
    try:
        precision = int(contract.get("quantityPrecision") or 0)
        requested_qty = abs(float(qty)) if qty is not None else 0.0
    except (TypeError, ValueError) as exc:
        return {"status": "error", "error": f"invalid close parameters: {exc}"}

    client_order_id = "EVTCLOSE" + hashlib.sha256(
        f"{reason_token or 'EMERGENCY'}:{bx_symbol}:{direction}".upper().encode()
    ).hexdigest().upper()[:24]

    def _confirm_absence(first_state: dict | None = None) -> dict:
        """Require a second explicit not_found response before declaring flat."""
        state = first_state
        if not isinstance(state, dict):
            try:
                state = get_position_directional(symbol, direction)
            except Exception as exc:
                return {"status": "error", "error": f"position_read_exception:{exc}"}
        if str(state.get("status", "")).lower() != "not_found":
            return state
        time.sleep(0.25)
        try:
            confirmed = get_position_directional(symbol, direction)
        except Exception as exc:
            return {"status": "error", "error": f"position_absence_confirmation_exception:{exc}"}
        if str(confirmed.get("status", "")).lower() == "not_found":
            return {"status": "not_found", "symbol": bx_symbol, "positionSide": direction, "absence_reads": 2}
        return confirmed

    def _poll_after_filled_close() -> dict:
        """Re-read a lagging position view before declaring a filled close unresolved.

        This function is read-only. It never submits an order. A confirmed flat
        state requires the existing two-read absence check; a residual is only
        considered stable after two consecutive positive position reads agree
        within the contract's quantity precision.
        """
        observations: list[tuple[float, dict]] = []
        errors: list[str] = []
        # Position snapshots can lag behind a FILLED MARKET order. Keep these
        # GET-only polls bounded (~5.25s sleep total) before raising an operator
        # alert; do not assume stale quantity is flat and do not blind-retry it.
        poll_delays = (0.25, 0.50, 1.00, 1.50, 2.00)
        qty_tolerance = max(1e-9, 0.5 * (10.0 ** (-max(0, precision))))
        for delay in poll_delays:
            time.sleep(delay)
            try:
                state = get_position_directional(symbol, direction)
            except Exception as exc:
                errors.append(f"{type(exc).__name__}:{exc}")
                continue
            status = str(state.get("status", "")).lower() if isinstance(state, dict) else "unknown"
            if status == "not_found":
                state = _confirm_absence(state)
                status = str(state.get("status", "")).lower() if isinstance(state, dict) else "unknown"
                if status == "not_found":
                    return {
                        "status": "closed", "verification": "two_not_found_reads_after_filled_order",
                        "poll_count": len(observations) + len(errors) + 1,
                    }
            if status == "found":
                try:
                    value = abs(float(state.get("positionAmt", 0) or 0))
                except (TypeError, ValueError, OverflowError):
                    value = 0.0
                if math.isfinite(value) and value > 0:
                    observations.append((value, state))
                else:
                    errors.append("position_read_found_with_invalid_quantity")
            else:
                errors.append(str(state.get("error") or status or "unknown_position_state") if isinstance(state, dict) else "invalid_position_response")

        if observations:
            residual_qty, last_state = observations[-1]
            stable = len(observations) >= 2 and abs(observations[-1][0] - observations[-2][0]) <= qty_tolerance
            return {
                "status": "found", "position": last_state, "remaining_qty": residual_qty,
                "stable": stable, "poll_count": len(observations) + len(errors),
                "observed_quantities": [round(value, max(0, precision) + 2) for value, _ in observations],
                "last_error": errors[-1] if errors else None,
            }
        return {
            "status": "unknown", "error": errors[-1] if errors else "no_position_state_returned_during_post_fill_polls",
            "poll_count": len(errors),
        }

    def _resolve_close_order_terminal(order_info: dict) -> tuple[dict | None, str | None]:
        """Cancel and re-query any active close order before another MARKET POST.

        A PARTIALLY_FILLED MARKET order is still live until BingX confirms a
        terminal state. Seeing a smaller position snapshot alone is not enough
        to mint a new clientOrderId: the original order could continue filling.
        """
        latest = dict(order_info) if isinstance(order_info, dict) else {}
        status = str(latest.get("order_status") or "").strip().upper()
        terminal_states = {"FILLED", "CANCELED", "CANCELLED", "EXPIRED", "REJECTED", "FAILED"}
        active_states = {"NEW", "PENDING", "PARTIALLY_FILLED", "PARTIALLYFILLED"}
        if status in terminal_states:
            return latest, None
        if status not in active_states:
            return None, f"close_order_status_not_resolvable:{status or 'UNKNOWN'}"

        order_id = str(latest.get("order_id") or "").strip()
        if not order_id:
            return None, "active_close_order_missing_order_id"

        last_error = None
        for cancel_attempt in range(3):
            try:
                cancel_order(symbol, order_id)
            except Exception as exc:
                last_error = f"cancel_exception:{type(exc).__name__}:{exc}"
            time.sleep(0.2 * (cancel_attempt + 1))
            try:
                refreshed = get_order_by_client_order_id(symbol, client_order_id)
            except Exception as exc:
                refreshed = {"status": "error", "error": f"order_recheck_exception:{type(exc).__name__}:{exc}"}
            if not isinstance(refreshed, dict) or str(refreshed.get("status", "")).lower() != "ok":
                last_error = str(refreshed.get("error") or "close_order_recheck_failed") if isinstance(refreshed, dict) else "invalid_close_order_recheck"
                continue
            refreshed_status = str(refreshed.get("order_status") or "").strip().upper()
            if refreshed_status in terminal_states:
                return refreshed, None
            if refreshed_status not in active_states:
                return None, f"close_order_entered_unknown_state:{refreshed_status or 'UNKNOWN'}"
            latest = refreshed
            order_id = str(refreshed.get("order_id") or order_id).strip()

        return None, f"close_order_cancel_unconfirmed:{last_error or status}"

    def _classify_terminal_close(
        order_info: dict, *, pre_order_qty: float, attempt: int,
    ) -> dict:
        """Return closed/retry/unknown only from a terminal order + position evidence."""
        order_status = str(order_info.get("order_status") or "").strip().upper()
        raw_executed = order_info.get("executed_qty")
        try:
            executed_qty = float(raw_executed) if raw_executed is not None else None
        except (TypeError, ValueError, OverflowError):
            executed_qty = None
        if executed_qty is None or not math.isfinite(executed_qty) or executed_qty < 0:
            return {"status": "unknown", "error": "terminal_close_order_missing_trustworthy_executed_qty"}

        cancel_terminal = order_status in {"CANCELED", "CANCELLED", "EXPIRED", "REJECTED", "FAILED"}
        if order_status == "FILLED" and executed_qty <= 1e-12:
            return {
                "status": "unknown",
                "error": "filled_close_order_has_zero_executed_qty",
            }
        if cancel_terminal and executed_qty <= 1e-12:
            return {"status": "retry", "reason": "terminal_zero_fill"}
        if order_status != "FILLED" and not (cancel_terminal and executed_qty > 0):
            return {
                "status": "unknown",
                "error": f"close_order_terminal_state_not_retryable:{order_status or 'UNKNOWN'}",
            }

        post_fill = _poll_after_filled_close()
        if post_fill.get("status") == "closed":
            return {
                "status": "closed", "verification": post_fill.get("verification"),
                "position_poll_count": post_fill.get("poll_count"),
            }
        if post_fill.get("status") != "found":
            return {
                "status": "unknown",
                "error": "terminal_close_order_but_position_verification_unknown",
                "position_poll_error": post_fill.get("error"),
            }

        residual_qty = float(post_fill.get("remaining_qty") or 0.0)
        qty_tolerance = max(1e-9, 0.5 * (10.0 ** (-max(0, precision))))
        if (
            post_fill.get("stable") is True
            and math.isfinite(residual_qty)
            and residual_qty > 0
            and residual_qty < pre_order_qty - qty_tolerance
            and attempt + 1 < 2
        ):
            return {
                "status": "retry", "reason": "confirmed_stable_residual",
                "remaining_qty": residual_qty,
            }
        return {
            "status": "unknown",
            "error": (
                "terminal close order left an unverified or unchanged residual; refusing another MARKET "
                f"(status={order_status}; executed_qty={executed_qty}; residual_qty={residual_qty}; "
                f"stable={post_fill.get('stable')}; observed_qty={post_fill.get('observed_quantities', [])})"
            ),
            "remaining_qty": residual_qty,
            "position_poll_count": post_fill.get("poll_count"),
            "position_poll_stable": post_fill.get("stable"),
            "position_poll_quantities": post_fill.get("observed_quantities", []),
        }

    for attempt in range(2):
        try:
            live = get_position_directional(symbol, direction)
        except Exception as exc:
            return {"status": "error", "error": f"position verification failed before emergency close: {exc}"}
        live_status = str(live.get("status", "")).lower()
        if live_status == "not_found":
            live = _confirm_absence(live)
            live_status = str(live.get("status", "")).lower()
            if live_status == "not_found":
                if require_live_position:
                    return {
                        "status": "unknown",
                        "error": "entry_fill_was_confirmed_but_directional_position_is_not_visible; refusing to claim rollback complete",
                        "symbol": bx_symbol,
                        "direction": direction,
                        "attempts": attempt,
                        "verification": "two_not_found_reads_after_confirmed_entry",
                        "entry_fill_confirmed": True,
                        "close_order_submitted": False,
                        "escalation_required": True,
                    }
                return {"status": "closed", "symbol": bx_symbol, "direction": direction, "attempts": attempt, "verification": "two_not_found_reads"}
        if live_status != "found":
            return {
                "status": "unknown", "error": f"position state is not safe to close: {live.get('error', live_status or 'unknown')}",
                "symbol": bx_symbol, "direction": direction, "attempts": attempt, "escalation_required": True,
            }

        try:
            live_qty = abs(float(live.get("positionAmt", 0) or 0))
            live_avg = float(live.get("avgPrice") or live.get("entryPrice") or 0)
        except (TypeError, ValueError, OverflowError):
            live_qty, live_avg = 0.0, 0.0
        if not math.isfinite(live_qty) or live_qty <= 0:
            return {
                "status": "unknown", "error": "live position quantity is not confirmed; refusing emergency close POST",
                "symbol": bx_symbol, "direction": direction, "attempts": attempt, "escalation_required": True,
            }

        if require_unprotected_position:
            try:
                live_protection = get_open_protection_directional(
                    symbol, direction, timeout_sec=5.0, retryable=False,
                )
            except Exception as exc:
                return {
                    "status": "unknown", "error": f"protection recheck failed before emergency close: {exc}",
                    "symbol": bx_symbol, "direction": direction, "close_order_submitted": False,
                    "escalation_required": True,
                }
            if not isinstance(live_protection, dict) or str(live_protection.get("status", "")).lower() != "ok":
                return {
                    "status": "unknown", "error": "protection state unavailable before emergency close",
                    "symbol": bx_symbol, "direction": direction, "close_order_submitted": False,
                    "protection_response": live_protection if isinstance(live_protection, dict) else None,
                    "escalation_required": True,
                }
            try:
                confirmed_live = get_position_directional(symbol, direction)
            except Exception as exc:
                return {
                    "status": "unknown", "error": f"position recheck failed before emergency close: {exc}",
                    "symbol": bx_symbol, "direction": direction, "close_order_submitted": False,
                    "escalation_required": True,
                }
            confirmed_status = str(confirmed_live.get("status", "")).lower() if isinstance(confirmed_live, dict) else "unknown"
            if confirmed_status != "found":
                return {
                    "status": "unknown", "error": f"position state {confirmed_status} during final protection guard",
                    "symbol": bx_symbol, "direction": direction, "close_order_submitted": False,
                    "escalation_required": True,
                }
            try:
                confirmed_qty = abs(float(confirmed_live.get("positionAmt", 0) or 0))
                confirmed_avg = float(confirmed_live.get("avgPrice") or confirmed_live.get("entryPrice") or 0)
            except (TypeError, ValueError, OverflowError):
                confirmed_qty, confirmed_avg = 0.0, 0.0
            qty_tolerance = max(1e-8, max(live_qty, confirmed_qty) * 1e-6)
            avg_tolerance = max(1e-12, max(live_avg, confirmed_avg) * 1e-6)
            if (
                not math.isfinite(confirmed_qty) or confirmed_qty <= 0
                or not math.isfinite(live_avg) or live_avg <= 0
                or not math.isfinite(confirmed_avg) or confirmed_avg <= 0
                or abs(confirmed_qty - live_qty) > qty_tolerance
                or abs(confirmed_avg - live_avg) > avg_tolerance
            ):
                if attempt == 0:
                    continue
                return {
                    "status": "unknown", "error": "position changed during final protection guard; refusing MARKET close",
                    "symbol": bx_symbol, "direction": direction,
                    "observed_qty_before": live_qty, "observed_qty_after": confirmed_qty,
                    "observed_avg_before": live_avg, "observed_avg_after": confirmed_avg,
                    "close_order_submitted": False, "escalation_required": True,
                }
            sl_valid, sl_audit = _audit_exact_single_sl(
                live_protection, direction=direction, avg_price=confirmed_avg,
                expected_price=expected_sl_price, expected_qty=confirmed_qty,
            )
            if sl_valid:
                return {
                    "status": "protected", "symbol": bx_symbol, "direction": direction,
                    "remaining_qty": confirmed_qty, "close_order_submitted": False,
                    "verification": "fresh_position_and_open_orders_confirm_valid_sl",
                    "protection_audit": sl_audit,
                }
            live = confirmed_live
            live_qty = confirmed_qty

        close_qty = _round_qty(live_qty, precision)
        if close_qty <= 0:
            return {"status": "unknown", "error": "emergency close quantity rounds to zero", "symbol": bx_symbol, "escalation_required": True}

        side = "SELL" if direction == "LONG" else "BUY"
        params = {
            "symbol": bx_symbol,
            "side": side,
            "positionSide": direction,
            "type": "MARKET",
            "quantity": _format_qty(close_qty, precision),
            "clientOrderId": client_order_id,
        }
        response = _request("POST", ORDER_PATH, params)
        code = response.get("code") if isinstance(response, dict) else None
        if code not in (0, "0", -1, "-1"):
            last_error = str(response.get("msg", "emergency close failed")) if isinstance(response, dict) else str(response)
            if attempt == 1:
                return {"status": "error", "error": last_error, "symbol": bx_symbol, "client_order_id": client_order_id}
            continue

        if code in (-1, "-1"):
            try:
                queried = get_order_by_client_order_id(symbol, client_order_id)
            except Exception as exc:
                queried = {"status": "error", "error": str(exc)}

            if queried.get("status") == "ok":
                terminal_order, terminal_error = _resolve_close_order_terminal(queried)
                if terminal_order is None:
                    return {
                        "status": "unknown",
                        "error": terminal_error or "close_order_terminal_state_unconfirmed_after_transport_error",
                        "symbol": bx_symbol, "direction": direction,
                        "client_order_id": client_order_id, "escalation_required": True,
                    }
                outcome = _classify_terminal_close(
                    terminal_order, pre_order_qty=live_qty, attempt=attempt,
                )
                if outcome.get("status") == "closed":
                    return {
                        "status": "closed", "symbol": bx_symbol, "direction": direction,
                        "client_order_id": client_order_id,
                        "order_id": terminal_order.get("order_id"),
                        "execution_price": terminal_order.get("avg_price") or None,
                        "idempotency": "order_queried_after_transport_error",
                        "verification": outcome.get("verification"),
                        "position_poll_count": outcome.get("position_poll_count"),
                    }
                if outcome.get("status") == "retry":
                    digest = hashlib.sha256(
                        f"{reason_token or 'EMERGENCY'}:{bx_symbol}:{direction}:TRANSPORT_RECOVERY:{attempt}:{outcome.get('reason')}".upper().encode()
                    ).hexdigest().upper()[:24]
                    client_order_id = f"EVTCLOSE{digest}"
                    continue
                return {
                    "status": "unknown", "error": outcome.get("error", "close_order_recovery_unresolved"),
                    "symbol": bx_symbol, "direction": direction,
                    "client_order_id": client_order_id,
                    "remaining_qty": outcome.get("remaining_qty"),
                    "position_poll_count": outcome.get("position_poll_count"),
                    "position_poll_stable": outcome.get("position_poll_stable"),
                    "position_poll_quantities": outcome.get("position_poll_quantities", []),
                    "escalation_required": True,
                }

            if queried.get("status") == "absent":
                # A proven-absent order may be safely retried with the SAME
                # clientOrderId. If the first POST was accepted but the query
                # lags, the exchange's idempotency key prevents a second order.
                if attempt + 1 < 2:
                    time.sleep(0.25)
                    continue
                continue

            return {
                "status": "unknown",
                "error": f"MARKET close transport outcome unknown; order lookup failed: {queried.get('error', 'unknown')}",
                "symbol": bx_symbol, "direction": direction,
                "client_order_id": client_order_id,
                "escalation_required": True,
            }

        # A successful HTTP acknowledgement is not proof of execution. Query the
        # exchange order first; never infer a successful close from a temporarily
        # absent position while the MARKET order may still be NEW or partial.
        time.sleep(0.25)
        try:
            verified_order = get_order_by_client_order_id(symbol, client_order_id)
        except Exception as exc:
            verified_order = {"status": "error", "error": str(exc)}

        if verified_order.get("status") != "ok":
            # Reusing the same clientOrderId is idempotent. Do not mint a new ID
            # while the accepted order's state is unknown.
            if attempt + 1 < 2:
                time.sleep(0.25)
                continue
            return {
                "status": "unknown",
                "error": f"emergency close acknowledged but order state is unknown: {verified_order.get('error', 'unknown')}",
                "symbol": bx_symbol, "direction": direction,
                "client_order_id": client_order_id, "escalation_required": True,
            }

        terminal_order, terminal_error = _resolve_close_order_terminal(verified_order)
        if terminal_order is None:
            return {
                "status": "unknown",
                "error": terminal_error or "close_order_terminal_state_unconfirmed_after_ack",
                "symbol": bx_symbol, "direction": direction,
                "client_order_id": client_order_id, "escalation_required": True,
            }

        outcome = _classify_terminal_close(
            terminal_order, pre_order_qty=live_qty, attempt=attempt,
        )
        if outcome.get("status") == "closed":
            return {
                "status": "closed", "symbol": bx_symbol, "direction": direction,
                "client_order_id": client_order_id,
                "order_id": terminal_order.get("order_id"),
                "execution_price": terminal_order.get("avg_price") or None,
                "verification": outcome.get("verification"),
                "position_poll_count": outcome.get("position_poll_count"),
            }
        if outcome.get("status") == "retry":
            digest = hashlib.sha256(
                f"{reason_token or 'EMERGENCY'}:{bx_symbol}:{direction}:ACK_RESIDUAL:{attempt}:{outcome.get('reason')}".upper().encode()
            ).hexdigest().upper()[:24]
            client_order_id = f"EVTCLOSE{digest}"
            continue
        return {
            "status": "unknown", "error": outcome.get("error", "emergency_close_unresolved"),
            "symbol": bx_symbol, "direction": direction,
            "client_order_id": client_order_id,
            "remaining_qty": outcome.get("remaining_qty"),
            "position_poll_count": outcome.get("position_poll_count"),
            "position_poll_stable": outcome.get("position_poll_stable"),
            "position_poll_quantities": outcome.get("position_poll_quantities", []),
            "escalation_required": True,
        }

    # Two verified close attempts are the automatic safety limit. Do one final
    # read-only position check and surface an explicit unresolved state rather
    # than silently collapsing it into a generic error. The caller can then
    # trigger its existing rollback/alert path without a blind third POST.
    try:
        final_state = get_position_directional(symbol, direction)
    except Exception as exc:
        log.critical(
            "[EMERGENCY_CLOSE] position state unknown after two attempts: %s %s: %s",
            bx_symbol, direction, exc,
        )
        return {
            "status": "unknown",
            "error": "emergency close final verification failed after two attempts",
            "symbol": bx_symbol, "direction": direction, "attempts": 2,
            "escalation_required": True,
        }

    final_status = str(final_state.get("status", "")).lower()
    if final_status == "not_found":
        final_state = _confirm_absence(final_state)
        final_status = str(final_state.get("status", "")).lower()
    if final_status == "found":
        try:
            remaining_qty = abs(float(final_state.get("positionAmt", 0) or 0))
        except (TypeError, ValueError):
            remaining_qty = None
        log.critical(
            "[EMERGENCY_CLOSE] UNFLATTENED after two attempts: %s %s remaining_qty=%s",
            bx_symbol, direction, remaining_qty,
        )
        return {
            "status": "UNFLATTENED",
            "error": "emergency close did not flatten position after two attempts",
            "symbol": bx_symbol, "direction": direction, "attempts": 2,
            "remaining_qty": remaining_qty, "escalation_required": True,
        }

    if final_status == "not_found":
        return {
            "status": "closed", "symbol": bx_symbol, "direction": direction, "attempts": 2,
            "verification": "final_two_not_found_reads",
        }
    return {
        "status": "unknown",
        "error": f"emergency close final position state is unknown: {final_state.get('error', final_status or 'unknown')}",
        "symbol": bx_symbol, "direction": direction, "attempts": 2,
        "escalation_required": True,
    }


def get_position_mode() -> dict[str, Any]:
    """Return the exchange-reported position mode; unknown is not treated as Hedge."""
    try:
        response = _request("GET", POSITION_MODE_PATH, {}, signed=True, retryable=False)
    except Exception as exc:
        return {"status": "error", "error": f"position_mode_request_exception:{exc}"}
    if not isinstance(response, dict) or response.get("code") not in (0, "0"):
        error = response.get("msg", response) if isinstance(response, dict) else response
        return {"status": "error", "error": f"position_mode_query_failed:{error}"}
    data = response.get("data")
    if not isinstance(data, dict) or "dualSidePosition" not in data:
        return {"status": "error", "error": "position_mode_response_missing_dualSidePosition"}
    value = data.get("dualSidePosition")
    if isinstance(value, bool):
        hedge = value
    elif isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        hedge = value.strip().lower() == "true"
    else:
        return {"status": "error", "error": "position_mode_response_invalid_dualSidePosition"}
    return {"status": "ok", "mode": "HEDGE" if hedge else "ONE_WAY", "dualSidePosition": hedge}


def get_position_directional(symbol: str, direction: str, *, close_connection: bool = False) -> dict:
    """Read one directional position without confusing unknown data with flat state.

    Only a valid, recognized response with no matching nonzero position can
    produce ``not_found``. API errors, schema drift, malformed quantities, and
    an active position without a usable side remain ``error`` / ``found``.
    """
    bx_symbol = to_bx_symbol(symbol)
    direction = str(direction).upper()
    if not bx_symbol or direction not in {"LONG", "SHORT"}:
        return {"status": "error", "error": "invalid_position_query", "symbol": bx_symbol}

    try:
        resp = _request("GET", POSITION_PATH, {"symbol": bx_symbol}, close_connection=close_connection)
    except Exception as exc:
        return {"status": "error", "error": f"position_request_exception:{exc}", "symbol": bx_symbol}
    if not isinstance(resp, dict) or isinstance(resp.get("code"), bool) or resp.get("code") not in (0, "0"):
        error = resp.get("msg", resp) if isinstance(resp, dict) else resp
        return {"status": "error", "error": f"get_position failed: {error}", "symbol": bx_symbol}

    data = resp.get("data")
    if isinstance(data, list):
        positions = data
    elif isinstance(data, dict):
        positions = None
        for key in ("positions", "position", "list", "rows"):
            value = data.get(key)
            if isinstance(value, list):
                positions = value
                break
            if isinstance(value, dict):
                positions = [value]
                break
        if positions is None and any(k in data for k in ("positionAmt", "positionSide", "avgPrice", "entryPrice")):
            positions = [data]
        if positions is None:
            return {"status": "error", "error": "position_response_unrecognized_data_shape", "symbol": bx_symbol}
    else:
        return {"status": "error", "error": "position_response_missing_or_invalid_data", "symbol": bx_symbol}

    if not all(isinstance(row, dict) for row in positions):
        return {"status": "error", "error": "position_response_contains_non_object_row", "symbol": bx_symbol}

    matched_symbol = False
    for position in positions:
        row_symbol = str(position.get("symbol") or bx_symbol).upper().replace("_", "-").replace("/", "-")
        if row_symbol != bx_symbol:
            continue

        raw_side = str(position.get("positionSide", "")).upper().strip()
        matched_symbol = True
        raw_qty = position.get("positionAmt")
        if isinstance(raw_qty, bool):
            return {"status": "error", "error": "position_response_invalid_positionAmt", "symbol": bx_symbol}
        try:
            qty_signed = float(raw_qty)
        except (TypeError, ValueError, OverflowError):
            # If this row has directional information but its quantity cannot
            # be read, absence cannot be proven.
            if raw_side in {direction, "BOTH"}:
                return {"status": "error", "error": "position_response_invalid_positionAmt", "symbol": bx_symbol}
            if raw_side in {"LONG", "SHORT"} and raw_side != direction:
                continue
            return {"status": "error", "error": "position_response_missing_position_side_or_quantity", "symbol": bx_symbol}
        if not math.isfinite(qty_signed):
            return {"status": "error", "error": "position_response_non_finite_positionAmt", "symbol": bx_symbol}
        if abs(qty_signed) <= 0:
            continue

        if raw_side not in {"LONG", "SHORT", "BOTH"}:
            return {"status": "error", "error": "position_response_active_row_missing_valid_positionSide", "symbol": bx_symbol}
        if raw_side == "BOTH":
            if direction == "LONG" and qty_signed < 0:
                continue
            if direction == "SHORT" and qty_signed > 0:
                continue
        elif raw_side != direction:
            continue

        def _positive_price(*keys: str) -> float:
            for key in keys:
                try:
                    value = float(position.get(key) or 0)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(value) and value > 0:
                    return value
            return 0.0

        avg_price = _positive_price("avgPrice", "entryPrice", "avgEntryPrice", "averagePrice")
        # Quantity and direction prove the position exists even if a newly
        # observed API response omits the average price. Keep it found so no
        # lifecycle path can mistake it for a closed position.
        return {
            "status": "found",
            "symbol": row_symbol,
            "positionSide": direction,
            "avgPrice": avg_price,
            "entryPrice": _positive_price("entryPrice") or avg_price,
            "positionAmt": abs(qty_signed),
            "price_status": "confirmed" if avg_price > 0 else "unknown",
        }

    if positions and not matched_symbol:
        return {"status": "error", "error": "position_response_symbol_mismatch", "symbol": bx_symbol}
    return {"status": "not_found", "symbol": bx_symbol, "positionSide": direction}


def wait_for_position_fill_directional(symbol: str, direction: str, timeout_sec: int = 30, poll_interval: float = 0.5) -> dict:
    started = time.time()
    while time.time() - started < timeout_sec:
        pos = get_position_directional(symbol, direction)
        if pos.get("status") in {"found", "error"}:
            return pos
        time.sleep(poll_interval)

    return {"status": "timeout", "symbol": to_bx_symbol(symbol), "positionSide": str(direction).upper()}


_PROTECTION_TYPES = {"TAKE_PROFIT", "TAKE_PROFIT_MARKET", "STOP", "STOP_MARKET"}
_STOP_TYPES = {"STOP", "STOP_MARKET"}


def _protection_positive_value(order: dict, keys: tuple[str, ...]) -> Decimal | None:
    """Positive, explicitly present alias values; contradictory values are unknown."""
    values: list[Decimal] = []
    for key in keys:
        raw = order.get(key)
        if raw in (None, ""):
            continue
        if isinstance(raw, bool):
            return None
        try:
            value = Decimal(str(raw))
        except (InvalidOperation, TypeError, ValueError):
            return None
        if not value.is_finite() or value <= 0:
            return None
        values.append(value)
    if not values or any(value != values[0] for value in values[1:]):
        return None
    try:
        return values[0] if math.isfinite(float(values[0])) and float(values[0]) > 0 else None
    except (OverflowError, ValueError):
        return None


def protection_order_evidence_error(
    order: dict, *, expected_symbol: str | None = None, expected_direction: str | None = None,
) -> str | None:
    """Validate a raw protective row before ownership/classification.

    This engine remains HEDGE-only. A conditional opening order is not a
    protective closing order even if its positionSide matches the local trade.
    STOPs are submitted with MARK_PRICE; the readback must confirm it. Existing
    TP requests intentionally omit workingType, so only a contradictory/invalid
    explicit TP field is rejected, not an omitted default.
    """
    if not isinstance(order, dict):
        return "protective_open_order_invalid_object"
    order_type = str(order.get("type") or "").strip().upper()
    if order_type not in _PROTECTION_TYPES:
        return "protective_open_order_invalid_type"
    symbol = str(order.get("symbol") or "").strip().upper().replace("_", "-").replace("/", "-")
    if not symbol:
        return "protective_open_order_missing_symbol"
    if expected_symbol:
        target = str(expected_symbol).strip().upper().replace("_", "-").replace("/", "-")
        try:
            symbol = canonical_contract_symbol(symbol)
            target = canonical_contract_symbol(target)
        except Exception:
            pass
        if symbol.replace("-", "") != target.replace("-", ""):
            return "protective_open_order_symbol_mismatch"
    if not _explicit_identity(order, ("orderId", "orderID")):
        return "protective_open_order_missing_or_conflicting_id"
    position_side = str(order.get("positionSide") or "").strip().upper()
    if position_side not in {"LONG", "SHORT"}:
        return "protective_open_order_invalid_hedge_position_side"
    if expected_direction and position_side != str(expected_direction).strip().upper():
        return "protective_open_order_position_side_mismatch"
    expected_side = "SELL" if position_side == "LONG" else "BUY"
    if str(order.get("side") or "").strip().upper() != expected_side:
        return "protective_open_order_wrong_or_missing_close_side"
    if _protection_positive_value(order, ("origQty", "quantity", "qty")) is None:
        return "protective_open_order_missing_or_invalid_qty"
    # A limit order price is not proof of the trigger price.
    if _protection_positive_value(order, ("stopPrice", "triggerPrice")) is None:
        return "protective_open_order_missing_or_invalid_trigger_price"
    working_type = str(order.get("workingType") or "").strip().upper()
    if order_type in _STOP_TYPES and working_type != "MARK_PRICE":
        return "protective_stop_working_type_not_verified_mark_price"
    if order_type not in _STOP_TYPES and working_type and working_type not in {"MARK_PRICE", "CONTRACT_PRICE", "INDEX_PRICE"}:
        return "protective_tp_working_type_invalid"
    return None


def get_open_protection_directional(
    symbol: str,
    direction: str,
    *,
    timeout_sec: float | None = None,
    retryable: bool = True,
) -> dict:
    bx_symbol = to_bx_symbol(symbol)
    direction = str(direction).strip().upper()
    if direction not in {"LONG", "SHORT"}:
        return {"status": "error", "error": "invalid_protection_direction", "tp_orders": [], "sl_orders": []}
    if not bx_symbol:
        return {"status": "error", "error": "contract_not_found", "tp_orders": [], "sl_orders": []}

    resp = _request(
        "GET",
        OPEN_ORDERS_PATH,
        {"symbol": bx_symbol},
        timeout_sec=timeout_sec,
        retryable=retryable,
    )
    if not isinstance(resp, dict):
        return {"status": "error", "error": "malformed_open_orders_response", "tp_orders": [], "sl_orders": []}
    if resp.get("code") not in (0, "0"):
        try:
            code_int = int(resp.get("code"))
        except (TypeError, ValueError, OverflowError):
            code_int = None
        return {
            "status": "error", "error": f"openOrders failed: code={resp.get('code')}:{resp.get('msg')}",
            "tp_orders": [], "sl_orders": [], "code": code_int if code_int is not None else resp.get("code"),
            "retry_after_ms": resp.get("retry_after_ms"),
            "rate_limited": bool(resp.get("rate_limited") or resp.get("local_cooldown") or code_int == 100410),
            "local_cooldown": bool(resp.get("local_cooldown")),
        }

    try:
        orders = _normalize_orders_list(resp)
    except ValueError as exc:
        return {
            "status": "error", "error": f"openOrders response is ambiguous: {exc}",
            "symbol": bx_symbol, "positionSide": direction, "tp_orders": [], "sl_orders": [],
        }

    tp_orders = []
    sl_orders = []

    for order in orders:
        order_type = str(order.get("type", "")).strip().upper()
        if not order_type:
            return {
                "status": "error", "error": "openOrders row is missing order type; protection state is unknown",
                "symbol": bx_symbol, "positionSide": direction, "tp_orders": [], "sl_orders": [],
            }
        row_symbol = str(order.get("symbol") or "").strip()
        has_order_identity = any(str(order.get(key) or "").strip() for key in ("orderId", "orderID", "clientOrderId"))
        protective_type = order_type in {"TAKE_PROFIT", "TAKE_PROFIT_MARKET", "STOP", "STOP_MARKET"}
        if protective_type and not row_symbol:
            # An order ID proves that an order exists, not which contract it
            # protects. Do not attribute a symbol-less conditional to this symbol.
            return {
                "status": "error", "error": "protective openOrders row is missing symbol; protection ownership is unknown",
                "symbol": bx_symbol, "positionSide": direction, "tp_orders": [], "sl_orders": [],
            }
        if not row_symbol and not has_order_identity:
            return {
                "status": "error", "error": "openOrders row is not identifiable by symbol or order id",
                "symbol": bx_symbol, "positionSide": direction, "tp_orders": [], "sl_orders": [],
            }
        if row_symbol:
            normalized_symbol = row_symbol.upper().replace("_", "-").replace("/", "-")
            # Contract aliases (e.g. LIT -> LIGHTER on BingX derivatives) must
            # be resolved to the exchange's canonical symbol before comparison.
            try:
                normalized_symbol = str(to_bx_symbol(normalized_symbol) or normalized_symbol).upper()
            except Exception:
                pass
            if normalized_symbol != bx_symbol:
                continue
        position_side = str(order.get("positionSide", "")).strip().upper()
        if not protective_type:
            continue
        if position_side not in {"LONG", "SHORT"}:
            return {
                "status": "error", "error": "protective openOrders row has missing/invalid hedge positionSide",
                "symbol": bx_symbol, "positionSide": direction, "tp_orders": [], "sl_orders": [],
            }
        if position_side != direction:
            continue
        evidence_error = protection_order_evidence_error(order, expected_symbol=bx_symbol, expected_direction=direction)
        if evidence_error:
            return {"status": "error", "error": evidence_error, "symbol": bx_symbol,
                    "positionSide": direction, "tp_orders": [], "sl_orders": []}

        if order_type in {"TAKE_PROFIT", "TAKE_PROFIT_MARKET"}:
            tp_orders.append(order)
        elif order_type in {"STOP", "STOP_MARKET"}:
            sl_orders.append(order)

    return {"status": "ok", "symbol": bx_symbol, "positionSide": direction, "tp_orders": tp_orders, "sl_orders": sl_orders}


def _round_qty(qty: float, precision: int) -> float:
    if precision < 0:
        return float(qty)
    return float(Decimal(str(qty)).quantize(Decimal(1).scaleb(-precision), rounding=ROUND_DOWN))


def _format_qty(qty: float, precision: int) -> str:
    return f"{qty:.{precision}f}"


def _format_price(price: float, precision: int) -> str:
    return f"{price:.{precision}f}"


def build_tp_client_order_id(leg: str, trade_id: str | None = None) -> str:
    leg_u = str(leg).upper().replace("_", "")
    if leg_u not in {"TP1", "TP2", "TP3"}:
        leg_u = "TP" + "".join(ch for ch in leg_u if ch.isdigit())[:1] or "1"
    if trade_id:
        return f"EVTTP{leg_u[-1]}{_trade_digest(trade_id)}"
    return f"EVT{leg_u}"


def build_sl_client_order_id(trade_id: str | None = None) -> str:
    if trade_id:
        return f"EVTSL{_trade_digest(trade_id)}"
    return "EVTSL"


def _select_supported_tp_levels(tp_levels_norm: list[dict], position_qty: float, precision: int, min_qty: float) -> list[dict]:
    """Select an executable TP profile without changing persisted leg identity.

    Explicit quantities are used during reconciliation after partial fills. In
    that mode every leg quantity must be present, valid and sum to the current
    live position; otherwise protection repair fails closed. For new positions
    without explicit quantities, retain the historical fraction-based allocator
    and its micro-position fallback to the nearest target.
    """
    if not tp_levels_norm or position_qty <= 0:
        return []

    try:
        precision_i = int(precision)
        min_qty_f = max(float(min_qty or 0.0), 0.0)
        position = float(position_qty)
        if not math.isfinite(position) or position <= 0 or not math.isfinite(min_qty_f):
            return []
    except (TypeError, ValueError, ArithmeticError):
        return []

    available_levels = [dict(x) for x in tp_levels_norm if isinstance(x, dict)]
    if not available_levels:
        return []

    has_fixed_qty = ["qty" in level for level in available_levels]
    if any(has_fixed_qty):
        # Do not drop/relabel a persisted leg or redistribute its remaining
        # quantity: that would change TP semantics after a partial execution.
        if not all(has_fixed_qty) or len(available_levels) > 2:
            return []
        try:
            _allocate_tp_quantities(
                position_qty=position,
                precision=precision_i,
                min_qty=min_qty_f,
                fractions=[x["close_fraction"] for x in available_levels],
                fixed_quantities=[x["qty"] for x in available_levels],
            )
        except (TypeError, ValueError, ArithmeticError):
            return []
        return available_levels

    if len(available_levels) > 2:
        # Keep the early partial and final target, remove the former middle TP.
        final_level = dict(available_levels[-1])
        final_level["leg"] = "tp2"
        available_levels = [available_levels[0], final_level]

    # Try the largest executable profile first. If a new small position cannot
    # support both legs, place the nearest target for its full quantity. Preserve
    # the actual label of an explicitly single remaining target (e.g. TP2 after
    # TP1 has already been hit during restart reconciliation).
    for candidate_count in range(len(available_levels), 0, -1):
        if candidate_count == 1:
            candidate = [dict(available_levels[0])]
            candidate[0]["close_fraction"] = 1.0
        else:
            candidate = [dict(x) for x in available_levels[:candidate_count]]
        try:
            _allocate_tp_quantities(
                position_qty=position,
                precision=precision_i,
                min_qty=min_qty_f,
                fractions=[x["close_fraction"] for x in candidate],
            )
        except (TypeError, ValueError, ArithmeticError):
            continue
        return candidate

    return []


def _allocate_tp_quantities(
    position_qty: float, precision: int, min_qty: float, fractions: list[float],
    fixed_quantities: list[float] | None = None,
) -> list[float]:
    if position_qty <= 0:
        raise ValueError("position_qty must be > 0")
    if not fractions or any(f <= 0 for f in fractions):
        raise ValueError("fractions must be positive")

    step = Decimal(1).scaleb(-precision) if precision >= 0 else Decimal("1")

    def _snap_float_dust(value: Decimal) -> Decimal:
        """Snap only IEEE-754 representation dust to the nearest exchange step."""
        nearest = value.quantize(step, rounding=ROUND_HALF_UP)
        try:
            ulp_tolerance = Decimal(str(math.ulp(float(value)))) * Decimal("2")
        except (OverflowError, ValueError):
            ulp_tolerance = Decimal("0")
        tolerance = max(step * Decimal("1e-9"), ulp_tolerance)
        if abs(value - nearest) <= tolerance:
            return nearest
        return value

    pos = _snap_float_dust(Decimal(str(position_qty)))
    min_q = Decimal(str(max(min_qty, 0.0)))
    min_leg = max(step, min_q)

    if fixed_quantities is not None:
        if len(fixed_quantities) != len(fractions):
            raise ValueError("fixed TP quantities must match TP legs")
        fixed: list[Decimal] = []
        for raw_qty in fixed_quantities:
            try:
                value = Decimal(str(raw_qty))
            except (InvalidOperation, TypeError, ValueError):
                raise ValueError("invalid fixed TP quantity")
            if not value.is_finite():
                raise ValueError("fixed TP quantity is non-finite or below exchange minimum")
            value = _snap_float_dust(value)
            if value < min_leg:
                raise ValueError("fixed TP quantity is non-finite or below exchange minimum")
            if value != value.quantize(step, rounding=ROUND_DOWN):
                raise ValueError("fixed TP quantity exceeds exchange quantity precision")
            fixed.append(value)
        if sum(fixed) != pos:
            raise ValueError("fixed TP quantities do not equal current position quantity")
        return [float(value) for value in fixed]

    k = len(fractions)
    if pos < min_leg * k:
        raise ValueError(f"position_qty={position_qty} cannot support {k} TP legs with min_leg={min_leg}")

    total_fraction = sum(Decimal(str(f)) for f in fractions)
    normalized = [Decimal(str(f)) / total_fraction for f in fractions]
    raw_targets = [pos * f for f in normalized]

    quantities = []
    for raw in raw_targets:
        q_step = (raw / step).to_integral_value(rounding=ROUND_FLOOR) * step
        quantities.append(max(q_step, min_leg))

    while sum(quantities) > pos:
        best_reduce = max(range(k), key=lambda i: (quantities[i] - min_leg, quantities[i] - raw_targets[i]))
        if quantities[best_reduce] <= min_leg:
            raise ValueError("Cannot reduce leg below min_leg")
        quantities[best_reduce] -= step

    while sum(quantities) < pos:
        best_add = max(range(k), key=lambda i: raw_targets[i] - quantities[i])
        quantities[best_add] += step

    remainder = pos - sum(quantities)
    if remainder != 0:
        quantities[-1] += remainder
        quantities[-1] = quantities[-1].quantize(step)

    return [float(q) for q in quantities]


def _normalize_tp_levels(tp_levels: list) -> list[dict]:
    normalized = []
    for tp in (tp_levels or []):
        if not isinstance(tp, dict):
            continue
        leg = str(tp.get("leg", f"tp{len(normalized) + 1}"))
        try:
            pnl_pct = float(tp.get("pnl_pct", 0))
            fraction = float(tp.get("close_fraction", 0))
        except (TypeError, ValueError, OverflowError):
            continue

        if not math.isfinite(pnl_pct) or not math.isfinite(fraction) or pnl_pct <= 0 or fraction <= 0:
            continue
        row = {"leg": leg, "pnl_pct": pnl_pct, "close_fraction": fraction}
        if "qty" in tp:
            try:
                fixed_qty = float(tp.get("qty"))
            except (TypeError, ValueError, OverflowError):
                return []
            if not math.isfinite(fixed_qty) or fixed_qty <= 0:
                return []
            row["qty"] = fixed_qty
        normalized.append(row)

    if not normalized:
        normalized = [{"leg": "tp1", "pnl_pct": 2.0, "close_fraction": 1.0}]

    total = sum(x["close_fraction"] for x in normalized)
    for x in normalized:
        x["close_fraction"] /= total
    return normalized

def _tp_leg_from_order(
    order: dict, expected_leg: str, expected_price: float, price_precision: int,
    trade_id: str | None = None, *, direction: str,
) -> bool:
    order_type = str(order.get("type", "")).upper()
    if order_type not in {"TAKE_PROFIT", "TAKE_PROFIT_MARKET"}:
        return False
    expected_side = "SELL" if str(direction).upper() == "LONG" else "BUY" if str(direction).upper() == "SHORT" else None
    actual_side = str(order.get("side") or "").strip().upper()
    if expected_side is None or actual_side != expected_side:
        return False

    try:
        actual_price = float(order.get("stopPrice", 0) or order.get("price", 0) or 0)
    except (TypeError, ValueError):
        return False

    if actual_price <= 0:
        return False

    expected_leg = str(expected_leg).upper()
    client_id = str(order.get("clientOrderId", "")).upper()

    unit = 10 ** (-max(0, int(price_precision)))
    price_tolerance = max(unit * 0.51, 1e-12)
    def _price_matches() -> bool:
        return abs(actual_price - expected_price) <= price_tolerance

    expected_formatted = _format_price(expected_price, price_precision)
    actual_formatted = _format_price(actual_price, price_precision)

    # When a client id explicitly identifies a TP leg, that identity is
    # authoritative. Do not fall back to trigger-price matching for a different
    # leg, otherwise one order can be assigned to multiple TP legs when prices
    # happen to coincide. Current conditional BingX orders may have no
    # clientOrderId at all, so price matching remains the fallback for that case.
    declared_leg_num = None
    if client_id.startswith("EVTTP") and len(client_id) > len("EVTTP") and client_id[len("EVTTP")].isdigit():
        declared_leg_num = client_id[len("EVTTP")]
    else:
        marker = "_TP"
        marker_pos = client_id.rfind(marker)
        if marker_pos >= 0 and marker_pos + len(marker) < len(client_id) and client_id[marker_pos + len(marker)].isdigit():
            declared_leg_num = client_id[marker_pos + len(marker)]

    expected_leg_num = "".join(ch for ch in expected_leg if ch.isdigit())[:1]
    if declared_leg_num is not None:
        if declared_leg_num != expected_leg_num:
            return False

    # Prefer the legacy/deterministic client id when it is present. New
    # conditional BingX protection orders do not support clientOrderId, so for
    # those orders the trigger price becomes the stable leg identity.
    if trade_id and client_id:
        digest = _trade_digest(trade_id)
        if client_id == f"EVTTP{expected_leg_num}{digest}":
            return _price_matches()
        # Backward compatibility for protection orders created before the
        # alphanumeric clientOrderId hardening.
        if client_id == f"EVT_{digest}_{expected_leg}":
            return _price_matches()

    if client_id:
        if f"_{expected_leg}_" in f"_{client_id}_":
            return _price_matches()
        if client_id.startswith(f"EVTTP{expected_leg_num}"):
            return _price_matches()

    # Current BingX conditional protection orders: identify the leg by the
    # expected trigger price when no clientOrderId is available.
    return _price_matches()


def _parse_retry_after_ms(message: object) -> int | None:
    import re

    text = str(message or "")
    match = re.search(r"retry\s+after\s+time\s*:\s*(\d{13})", text, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def _live_price_in_cooldown(bx_symbol: str, now: float) -> bool:
    global _LIVE_PRICE_INVALID_UNTIL, _LIVE_PRICE_COOLDOWN_UNTIL

    if _LIVE_PRICE_COOLDOWN_UNTIL > now:
        return True
    until = float(_LIVE_PRICE_INVALID_UNTIL.get(bx_symbol, 0.0))
    if until > now:
        return True
    if until:
        _LIVE_PRICE_INVALID_UNTIL.pop(bx_symbol, None)
    return False


def get_live_price(symbol: str) -> float | None:
    """Return the current BingX live ticker price, failing closed on errors.

    A 109425 response triggers one fresh contract-catalog lookup and one ticker
    retry when BingX still exposes a valid contract. Confirmed-invalid symbols are
    quarantined locally. There is no global invalid-symbol breaker, so an
    unrelated bad contract cannot disable all valid live-price requests.
    """
    bx_symbol = to_bx_symbol(symbol)
    if not bx_symbol:
        log.warning("[BINGX] Live price unavailable: unknown symbol=%s", symbol)
        return None

    now = time.time()
    if _live_price_in_cooldown(bx_symbol, now):
        return None

    global _LIVE_PRICE_COOLDOWN_UNTIL
    for attempt in range(2):
        try:
            resp = _request("GET", LIVE_PRICE_PATH, {"symbol": bx_symbol}, signed=False, retryable=False)
        except Exception as exc:
            log.warning("[BINGX] Failed to read live price for %s: %s", bx_symbol, exc)
            return None

        try:
            code = int(resp.get("code"))
        except (TypeError, ValueError, AttributeError):
            log.warning("[BINGX] Malformed live-price response for %s: %r", bx_symbol, resp)
            return None

        if code == 109425:
            # A contract can disappear between the cycle-level catalog refresh and
            # this ticker request. Re-resolve once from a fresh catalog; if BingX
            # maps the logical symbol to a different active contract, retry it once.
            if attempt == 0:
                try:
                    # Refresh separately from lookup so a transport/API failure is
                    # distinguishable from a successful catalog that omits the symbol.
                    refresh_contracts()
                    fresh_contract = get_contract(symbol)
                except Exception as exc:
                    log.warning(
                        "[BINGX] Fresh contract catalog unavailable for %s after 109425: %s; "
                        "do not quarantine on an unverified catalog",
                        bx_symbol, type(exc).__name__,
                    )
                    return None
                fresh_symbol = str((fresh_contract or {}).get("symbol", "")).strip().upper()
                if fresh_symbol and fresh_symbol != bx_symbol:
                    bx_symbol = fresh_symbol
                elif fresh_symbol == bx_symbol:
                    pass
                else:
                    _LIVE_PRICE_INVALID_UNTIL[bx_symbol] = now + LIVE_PRICE_INVALID_SYMBOL_COOLDOWN_SEC
                    log.warning("[BINGX] Live-price symbol unsupported after fresh catalog check: %s (109425); symbol quarantined %.0fs", bx_symbol, LIVE_PRICE_INVALID_SYMBOL_COOLDOWN_SEC)
                    return None
                continue
            _LIVE_PRICE_INVALID_UNTIL[bx_symbol] = now + LIVE_PRICE_INVALID_SYMBOL_COOLDOWN_SEC
            log.warning("[BINGX] Live-price symbol unsupported: %s (109425); symbol quarantined %.0fs", bx_symbol, LIVE_PRICE_INVALID_SYMBOL_COOLDOWN_SEC)
            return None

        if code == 109429:
            retry_after_ms = _parse_retry_after_ms(resp.get("msg"))
            retry_until = (retry_after_ms / 1000.0) if retry_after_ms else (now + LIVE_PRICE_RATE_LIMIT_FALLBACK_SEC)
            _LIVE_PRICE_COOLDOWN_UNTIL = max(_LIVE_PRICE_COOLDOWN_UNTIL, retry_until)
            log.error("[BINGX] Live-price API temporarily restricted (109429) for %s; live-price HTTP requests paused until %.0f.", bx_symbol, _LIVE_PRICE_COOLDOWN_UNTIL)
            return None

        if code != 0:
            log.warning("[BINGX] Live-price API error for %s: code=%s msg=%s", bx_symbol, code, resp.get("msg"))
            return None

        data = resp.get("data")
        if isinstance(data, list):
            # A symbol-filtered endpoint may still return a list. Never fall back
            # to its first row: that row may belong to another contract.
            matching_rows = [
                item for item in data
                if isinstance(item, dict)
                and str(item.get("symbol", "")).strip().upper().replace("_", "-").replace("/", "-") == bx_symbol
            ]
            row = matching_rows[0] if len(matching_rows) == 1 else None
            if len(matching_rows) > 1:
                log.warning("[BINGX] Live-price response contains duplicate rows for %s", bx_symbol)
                return None
        elif isinstance(data, dict):
            row = data
        else:
            row = None
        if not isinstance(row, dict):
            log.warning("[BINGX] Live-price response has no unambiguous row for %s", bx_symbol)
            return None
        row_symbol = str(row.get("symbol") or "").strip().upper().replace("_", "-").replace("/", "-")
        if row_symbol != bx_symbol:
            log.error(
                "[BINGX] Refusing live price for %s: response symbol is %r",
                bx_symbol, row.get("symbol"),
            )
            return None
        try:
            price = float(row.get("price"))
        except (TypeError, ValueError):
            log.warning("[BINGX] Invalid live price for %s: %r", bx_symbol, row.get("price"))
            return None
        if not math.isfinite(price) or price <= 0:
            log.warning("[BINGX] Non-positive live price for %s: %r", bx_symbol, row.get("price"))
            return None
        return price
    return None

def _current_close_price(symbol: str) -> float | None:
    """Backward-compatible name for the live execution/reference price."""
    return get_live_price(symbol)



def _qty_matches_position(order_qty: float, position_qty: float) -> bool:
    if order_qty <= 0 or position_qty <= 0:
        return False
    return abs(order_qty - position_qty) <= max(position_qty * 1e-6, 1e-12)


def _effective_weighted_rr(levels: list[dict], stop_loss_pct: float) -> float | None:
    if stop_loss_pct <= 0 or not levels:
        return None
    total = 0.0
    weighted = 0.0
    for level in levels:
        try:
            pnl = float(level.get("pnl_pct", 0))
            weight = float(level.get("qty", 0) or level.get("close_fraction", 0))
        except (TypeError, ValueError):
            continue
        if pnl > 0 and weight > 0:
            total += weight
            weighted += weight * (pnl / stop_loss_pct)
    return weighted / total if total > 0 else None


def _protection_order_matches_params(order: dict, params: dict) -> bool:
    """Match an uncertain conditional-order POST against an open order by shape.

    Conditional BingX orders do not support clientOrderId according to the current
    swap-trade API contract, so transport recovery must rely on immutable order
    attributes instead of a client id.
    """
    if not isinstance(order, dict) or not isinstance(params, dict):
        return False
    if protection_order_evidence_error(order, expected_symbol=params.get("symbol"), expected_direction=params.get("positionSide")):
        return False
    if params.get("workingType") and str(order.get("workingType") or "").upper() != str(params["workingType"]).upper():
        return False
    if str(order.get("type", "")).upper() != str(params.get("type", "")).upper():
        return False
    if str(order.get("positionSide", "")).upper() != str(params.get("positionSide", "")).upper():
        return False
    if str(order.get("side", "")).upper() != str(params.get("side", "")).upper():
        return False

    def _num(value):
        try:
            x = float(value)
            return x if math.isfinite(x) else None
        except (TypeError, ValueError):
            return None

    expected_qty = _num(params.get("quantity"))
    actual_qty = _num(_protection_positive_value(order, ("origQty", "quantity", "qty")))
    if expected_qty is not None and actual_qty is not None:
        if not _qty_matches_position(actual_qty, expected_qty):
            return False
    elif expected_qty is not None:
        return False

    order_type = str(params.get("type", "")).upper()
    if order_type in {"STOP", "STOP_MARKET", "TAKE_PROFIT", "TAKE_PROFIT_MARKET"}:
        expected_stop = _num(params.get("stopPrice"))
        actual_stop = _num(_protection_positive_value(order, ("stopPrice", "triggerPrice")))
        if expected_stop is None or actual_stop is None:
            return False
        if order_type in {"STOP", "STOP_MARKET"}:
            price_matches = _sl_price_matches(actual_stop, expected_stop)
        else:
            price_matches = abs(actual_stop - expected_stop) / max(expected_stop, 1e-12) <= 0.002
        if not price_matches:
            return False
    return True


def _find_open_order_by_client_id(symbol: str, direction: str, client_order_id: str) -> tuple[str, dict | None]:
    """Legacy-compatible client-id lookup; MARKET/LIMIT orders may use this."""
    if not client_order_id:
        return "absent", None
    try:
        prot = get_open_protection_directional(symbol, direction, retryable=False)
    except Exception as exc:
        log.warning("[BINGX] Protection verification failed for %s %s: %s", symbol, direction, exc)
        return "unknown", None
    if prot.get("status") != "ok":
        return "unknown", None
    wanted = str(client_order_id).upper()
    candidates = [order for order in list(prot.get("sl_orders", [])) + list(prot.get("tp_orders", []))
                  if str(order.get("clientOrderId", "")).upper() == wanted]
    if len(candidates) > 1:
        return "unknown", None
    if len(candidates) == 1:
        return "found", candidates[0]
    return "absent", None


def _find_open_order_for_post(symbol: str, direction: str, params: dict, client_order_id: str | None = None) -> tuple[str, dict | None]:
    """Return (found/absent/unknown, order) for an uncertain POST outcome."""
    try:
        prot = get_open_protection_directional(symbol, direction, retryable=False)
    except Exception as exc:
        log.warning("[BINGX] Protection verification failed for %s %s: %s", symbol, direction, exc)
        return "unknown", None
    if prot.get("status") != "ok":
        return "unknown", None

    orders = list(prot.get("sl_orders", [])) + list(prot.get("tp_orders", []))
    if client_order_id:
        wanted = str(client_order_id).upper()
        candidates = [order for order in orders if str(order.get("clientOrderId", "")).upper() == wanted]
        if candidates:
            if len(candidates) != 1 or not _protection_order_matches_params(candidates[0], params):
                return "unknown", None
            return "found", candidates[0]

    candidates = [order for order in orders if _protection_order_matches_params(order, params)]
    if len(candidates) > 1:
        return "unknown", None
    if len(candidates) == 1:
        return "found", candidates[0]
    return "absent", None


def _post_protection_order_verified(
    symbol: str, direction: str, params: dict, client_order_id: str | None = None,
    *, max_attempts: int = 2, retry_delay: float = 0.25,
) -> dict:
    """POST protection order with safe recovery when the POST outcome is unknown.

    For conditional protection orders, current BingX docs do not support
    clientOrderId, so recovery matches the open order by order shape. When state
    cannot be proven, never issue a blind duplicate; reconciliation repairs it later.
    """
    last_resp: dict = {"code": -1, "msg": "protection request not attempted"}
    order_type = str(params.get("type", "")).upper()
    conditional = order_type in {"STOP", "STOP_MARKET", "TAKE_PROFIT", "TAKE_PROFIT_MARKET"}

    request_params = dict(params)
    if not conditional and client_order_id and not request_params.get("clientOrderId"):
        request_params["clientOrderId"] = str(client_order_id)

    for attempt in range(max_attempts):
        try:
            resp = _request("POST", ORDER_PATH, request_params)
        except Exception as exc:
            resp = {"code": -1, "msg": str(exc)}
        if isinstance(resp, dict) and resp.get("code") in (0, "0"):
            data = resp.get("data") or {}
            order = data.get("order") if isinstance(data, dict) else None
            if not isinstance(order, dict):
                order = data if isinstance(data, dict) else {}
            order_id = _explicit_identity(order, ("orderId", "orderID"))
            mismatch = False
            if order.get("symbol") not in (None, "") and request_params.get("symbol"):
                mismatch = canonical_contract_symbol(order["symbol"]) != canonical_contract_symbol(request_params["symbol"])
            for field in ("side", "positionSide", "type", "workingType"):
                if order.get(field) not in (None, "") and request_params.get(field) not in (None, ""):
                    mismatch |= str(order[field]).strip().upper() != str(request_params[field]).strip().upper()
            if any(order.get(f) not in (None, "") for f in ("origQty", "quantity", "qty")) and request_params.get("quantity") not in (None, ""):
                actual_qty = _protection_positive_value(order, ("origQty", "quantity", "qty"))
                try:
                    mismatch |= actual_qty is None or not _qty_matches_position(float(actual_qty), float(request_params["quantity"]))
                except (TypeError, ValueError, OverflowError):
                    mismatch = True
            if not order_id or order.get("orderId") in (None, "") or mismatch:
                return {
                    "code": -1,
                    "msg": "successful protection response is missing orderId or contains contradictory order evidence",
                    "protection_state_unknown": True,
                    "malformed_success_response": True,
                }
            return resp

        last_resp = resp if isinstance(resp, dict) else {"code": -1, "msg": str(resp)}
        is_transport = last_resp.get("code") == -1 and "missing bingx credentials" not in str(last_resp.get("msg", "")).lower()
        if not is_transport:
            return last_resp

        state, found = _find_open_order_for_post(symbol, direction, params, client_order_id)
        if state == "found" and found is not None:
            return {
                "code": 0,
                "data": {"order": found},
                "recovered": True,
                "recovery": "open_order_verified_after_transport_error",
            }
        if state != "absent":
            return {
                "code": -1,
                "msg": f"{last_resp.get('msg', 'transport error')}; protection state unknown after POST",
                "protection_state_unknown": True,
            }

        # For a conditional order we cannot prove that the POST was lost if the
        # order is not open anymore: it may have immediately triggered/filled.
        # Never send a duplicate in that state; the next reconciliation cycle
        # will inspect the live position and repair what is actually missing.
        if conditional:
            # Distinguish a genuinely disappeared position from a still-open
            # position, but never infer that the conditional POST was lost. It
            # may already have triggered/filled between the POST and verification.
            try:
                live_pos = get_position_directional(symbol, direction)
                live_status = str(live_pos.get("status", "")).lower()
                live_qty = abs(float(live_pos.get("positionAmt", 0) or 0)) if live_status == "found" else 0.0
            except Exception as exc:
                return {
                    "code": -1,
                    "msg": f"{last_resp.get('msg', 'transport error')}; conditional protection verification failed: {exc}",
                    "protection_state_unknown": True,
                }
            if live_status == "not_found":
                return {
                    "code": -1,
                    "msg": f"{last_resp.get('msg', 'transport error')}; position absence confirmed by position endpoint",
                    "protection_state_unknown": True,
                    "position_gone": True,
                }
            if live_status != "found" or live_qty <= 0:
                return {
                    "code": -1,
                    "msg": f"{last_resp.get('msg', 'transport error')}; position state remains unknown after conditional-order timeout: {live_pos.get('error', live_status)}",
                    "protection_state_unknown": True,
                    "position_gone": False,
                }
            return {
                "code": -1,
                "msg": f"{last_resp.get('msg', 'transport error')}; conditional protection outcome unknown; no blind retry",
                "protection_state_unknown": True,
            }

        try:
            live_pos = get_position_directional(symbol, direction)
            live_status = str(live_pos.get("status", "")).lower()
            live_qty = abs(float(live_pos.get("positionAmt", 0) or 0)) if live_status == "found" else 0.0
        except Exception as exc:
            return {
                "code": -1,
                "msg": f"{last_resp.get('msg', 'transport error')}; live position verification failed: {exc}",
                "protection_state_unknown": True,
            }
        if live_status == "not_found":
            return {
                "code": -1,
                "msg": f"{last_resp.get('msg', 'transport error')}; position absence confirmed by position endpoint",
                "protection_state_unknown": True,
                "position_gone": True,
            }
        if live_status != "found" or live_qty <= 0:
            return {
                "code": -1,
                "msg": f"{last_resp.get('msg', 'transport error')}; position state remains unknown after timeout: {live_pos.get('error', live_status)}",
                "protection_state_unknown": True,
                "position_gone": False,
            }

        # MARKET TP/close can fill between POST and verification. Never recreate.
        if order_type == "MARKET":
            return {
                "code": -1,
                "msg": f"{last_resp.get('msg', 'transport error')}; MARKET outcome unknown after timeout; no blind retry",
                "protection_state_unknown": True,
            }

        # Kept for any future non-conditional, non-MARKET order type.
        params = dict(params)
        try:
            precision = int((get_contract(symbol) or {}).get("quantityPrecision") or 0)
            params["quantity"] = _format_qty(_round_qty(live_qty, precision), precision)
        except Exception:
            pass

        if attempt + 1 < max_attempts:
            time.sleep(retry_delay)
            continue
        return last_resp

    return last_resp

def _sl_price_matches(actual_price: float, expected_price: float, tolerance: float = 0.002) -> bool:
    return actual_price > 0 and expected_price > 0 and abs(actual_price - expected_price) / max(expected_price, 1e-12) <= tolerance




def _cancel_protection_order_verified(symbol: str, direction: str, order: dict, *, max_attempts: int = 3) -> tuple[bool, str]:
    order_id = str(order.get("orderId", ""))
    if not order_id:
        return False, "missing orderId"
    last = ""
    for attempt in range(max_attempts):
        try:
            resp = cancel_order(symbol, order_id)
        except Exception as exc:
            resp = {"code": -1, "msg": str(exc)}
        if isinstance(resp, dict) and resp.get("code") in (0, "0"):
            try:
                latest = get_open_protection_directional(symbol, direction)
                if latest.get("status") == "ok":
                    open_ids = {str(o.get("orderId", "")) for o in (latest.get("sl_orders", []) + latest.get("tp_orders", []))}
                    if order_id not in open_ids:
                        return True, "cancelled_and_verified"
                    last = "cancel acknowledged but order is still visible"
                else:
                    last = "cancel acknowledged but openOrders verification failed"
            except Exception as exc:
                last = f"cancel acknowledged but verification failed: {exc}"
        else:
            last = str(resp.get("msg", resp)) if isinstance(resp, dict) else str(resp)
        try:
            latest = get_open_protection_directional(symbol, direction)
            if latest.get("status") == "ok":
                open_ids = {str(o.get("orderId", "")) for o in (latest.get("sl_orders", []) + latest.get("tp_orders", []))}
                if order_id not in open_ids:
                    return True, "already_gone"
        except Exception:
            pass
        if attempt + 1 < max_attempts:
            time.sleep(0.25 * (attempt + 1))
    return False, last or "cancel failed"


def cleanup_directional_protection_after_close(
    symbol: str, direction: str, *, confirm_reads: int = 2, retry_delay: float = 0.15
) -> dict:
    """Remove and verify every conditional order only after closure is confirmed.

    Rollback entries are not normal tracked trades, so the tracker cannot clean
    their SL/TP later unless this explicit cleanup succeeds or is queued by the
    caller. Two fresh NOT_FOUND reads prevent cancelling protection for a position
    that is still open or whose state is merely unavailable.
    """
    direction = str(direction or "").upper()
    if direction not in {"LONG", "SHORT"} or not to_bx_symbol(symbol):
        return {"status": "error", "error": "invalid_symbol_or_direction"}

    confirmed_absent = 0
    last_position: dict = {}
    for read_index in range(max(2, int(confirm_reads))):
        try:
            last_position = get_position_directional(symbol, direction)
        except Exception as exc:
            return {"status": "pending", "error": f"position_confirmation_exception:{exc}", "cancelled_order_ids": []}
        pos_status = str((last_position or {}).get("status", "")).lower()
        if pos_status == "found" and abs(float((last_position or {}).get("positionAmt", 0) or 0)) > 1e-12:
            return {"status": "position_still_open", "error": "refusing to cancel protection while position is open", "position": last_position, "cancelled_order_ids": []}
        if pos_status != "not_found":
            return {"status": "pending", "error": f"position_state_not_confirmed:{pos_status or 'unknown'}", "cancelled_order_ids": []}
        confirmed_absent += 1
        if read_index + 1 < max(2, int(confirm_reads)):
            time.sleep(max(0.0, retry_delay))
    if confirmed_absent < 2:
        return {"status": "pending", "error": "position_absence_not_confirmed_twice", "cancelled_order_ids": []}

    try:
        snapshot = get_open_protection_directional(symbol, direction, retryable=False)
    except Exception as exc:
        return {"status": "pending", "error": f"open_protection_read_exception:{exc}", "cancelled_order_ids": []}
    if not isinstance(snapshot, dict) or snapshot.get("status") != "ok":
        return {"status": "pending", "error": str((snapshot or {}).get("error", "open_protection_state_unknown")) if isinstance(snapshot, dict) else "malformed_open_protection_snapshot", "cancelled_order_ids": []}

    orders = list(snapshot.get("sl_orders", [])) + list(snapshot.get("tp_orders", []))
    cancelled: list[str] = []
    failures: list[str] = []
    seen: set[str] = set()
    for order in orders:
        if not isinstance(order, dict):
            failures.append("non_object_protection_order")
            continue
        order_id = str(order.get("orderId") or order.get("orderID") or "").strip()
        if not order_id:
            failures.append("protection_order_missing_order_id")
            continue
        if order_id in seen:
            continue
        seen.add(order_id)
        try:
            ok, note = _cancel_protection_order_verified(symbol, direction, order, max_attempts=3)
        except Exception as exc:
            ok, note = False, str(exc)
        if ok:
            cancelled.append(order_id)
        else:
            failures.append(f"{order_id}:{note}")

    try:
        final_snapshot = get_open_protection_directional(symbol, direction, retryable=False)
    except Exception as exc:
        return {"status": "pending", "error": f"final_protection_verification_exception:{exc}", "cancelled_order_ids": cancelled}
    if not isinstance(final_snapshot, dict) or final_snapshot.get("status") != "ok":
        return {"status": "pending", "error": str((final_snapshot or {}).get("error", "final_protection_state_unknown")) if isinstance(final_snapshot, dict) else "malformed_final_protection_snapshot", "cancelled_order_ids": cancelled}
    remaining = list(final_snapshot.get("sl_orders", [])) + list(final_snapshot.get("tp_orders", []))
    if remaining:
        failures.append("protection_orders_remain_after_cleanup")
    return {
        "status": "cleaned" if not failures else "pending",
        "error": None if not failures else "; ".join(failures),
        "cancelled_order_ids": cancelled,
        "remaining_order_ids": [str(o.get("orderId") or o.get("orderID") or "") for o in remaining if isinstance(o, dict)],
    }


def ensure_directional_protection(
    symbol: str, direction: str, avg_price: float, qty: float,
    stop_loss_pct: float, tp_levels: list, trade_id: str | None = None,
    stop_loss_price: float | None = None,
    require_two_tp: bool = False,
) -> dict:
    direction = str(direction).upper()
    if direction not in {"LONG", "SHORT"}:
        return {"status": "error", "error": f"invalid direction={direction}"}

    try:
        avg_price = float(avg_price)
        qty = abs(float(qty))
        stop_loss_pct = float(stop_loss_pct)
    except (TypeError, ValueError) as exc:
        return {"status": "error", "error": str(exc)}

    if not math.isfinite(avg_price) or not math.isfinite(qty) or not math.isfinite(stop_loss_pct) or avg_price <= 0 or qty <= 0 or not (0 < stop_loss_pct <= 25):
        return {"status": "error", "error": "invalid protection parameters"}

    bx_symbol = to_bx_symbol(symbol)
    contract = get_contract(symbol)
    if not bx_symbol or not contract:
        return {"status": "error", "error": f"contract not found: {bx_symbol}"}

    try:
        precision = int(contract.get("quantityPrecision") or 0)
        price_precision = int(contract["pricePrecision"] if contract.get("pricePrecision") not in (None, "") else 4)
        min_qty = float(contract.get("tradeMinQuantity") or contract.get("minQty") or 0)
    except (TypeError, ValueError) as exc:
        return {"status": "error", "error": f"invalid contract parameters: {exc}"}
    if precision < 0 or price_precision < 0:
        return {"status": "error", "error": "invalid negative contract precision"}

    position_qty = _round_qty(qty, precision)
    if position_qty <= 0 or (min_qty > 0 and position_qty < min_qty):
        return {"status": "error", "error": f"qty={position_qty} < minQty={min_qty}"}

    existing = get_open_protection_directional(symbol, direction)
    if existing.get("status") != "ok":
        return {
            "status": "PROTECTION_FAILED",
            "error": existing.get("error", "openOrders unavailable"),
            "protection_audit": {
                "open_orders_status": existing.get("status"),
                "open_orders_error": existing.get("error"),
                "audit_reason": "OPEN_ORDERS_UNVERIFIABLE",
                "sl_count": None, "tp_count": None,
                "expected_position_qty": position_qty,
            },
        }

    existing_tp = list(existing.get("tp_orders", []))
    existing_sl = list(existing.get("sl_orders", []))
    tp_levels_norm = _normalize_tp_levels(tp_levels)

    if stop_loss_price is not None:
        try:
            explicit_sl_price = float(stop_loss_price)
        except (TypeError, ValueError):
            return {"status": "error", "error": "invalid explicit stop_loss_price"}
        if not math.isfinite(explicit_sl_price) or explicit_sl_price <= 0:
            return {"status": "error", "error": "invalid explicit stop_loss_price"}
        if direction == "LONG" and explicit_sl_price > avg_price:
            if not (avg_price <= explicit_sl_price <= avg_price * 1.003):
                return {"status": "error", "error": "LONG stop_loss_price is above the recognized BE/profit-lock band"}
        if direction == "SHORT" and explicit_sl_price < avg_price:
            if not (avg_price * 0.997 <= explicit_sl_price <= avg_price):
                return {"status": "error", "error": "SHORT stop_loss_price is below the recognized BE/profit-lock band"}
        desired_sl_price = explicit_sl_price
    else:
        desired_sl_price = avg_price * (1.0 - stop_loss_pct / 100.0) if direction == "LONG" else avg_price * (1.0 + stop_loss_pct / 100.0)
    valid_existing_sl = None
    for sl in existing_sl:
        if _validate_sl_order_for_position(
            sl, direction, avg_price,
            expected_price=desired_sl_price, expected_qty=position_qty,
        ):
            valid_existing_sl = sl
            break

    if valid_existing_sl is not None:
        # Keep exactly one current SL; remove duplicate/stale SL orders first.
        stale_sls = [o for o in existing_sl if str(o.get("orderId", "")) != str(valid_existing_sl.get("orderId", ""))]
        for stale in stale_sls:
            ok, note = _cancel_protection_order_verified(symbol, direction, stale)
            if not ok:
                return {"status": "PROTECTION_FAILED", "error": f"stale SL cancel failed: {note}"}
        sl = valid_existing_sl
        sl_result = {
            "status": "already_exists",
            "order_id": str(sl.get("orderId", "")),
            "client_order_id": str(sl.get("clientOrderId", "")),
            "stop_price": float(sl.get("stopPrice", 0) or sl.get("price", 0) or 0),
            "qty": float(sl.get("origQty", 0) or sl.get("quantity", 0) or position_qty),
        }
    else:
        # Never create a new SL while an old/wrong SL is still live.
        for stale in existing_sl:
            ok, note = _cancel_protection_order_verified(symbol, direction, stale)
            if not ok:
                return {"status": "PROTECTION_FAILED", "error": f"old SL cancel failed: {note}; refusing to create a second SL"}
        sl_price = desired_sl_price
        client_order_id = build_sl_client_order_id(trade_id)
        params = {
            "symbol": bx_symbol,
            "side": "SELL" if direction == "LONG" else "BUY",
            "positionSide": direction,
            "type": "STOP_MARKET",
            "workingType": "MARK_PRICE",
            "stopPrice": _format_price(sl_price, price_precision),
            "quantity": _format_qty(position_qty, precision),
        }

        resp = _post_protection_order_verified(symbol, direction, params, client_order_id)
        if resp.get("code") not in (0, "0"):
            log.error("[BINGX] SL failed: code=%s msg=%s", resp.get("code"), resp.get("msg"))
            rollback = emergency_close_position(
                symbol, direction, position_qty,
                reason_token=f"SLFAIL:{trade_id or bx_symbol}",
                require_live_position=True,
            )
            return {
                "status": "PROTECTION_FAILED",
                "error": f"SL failed: {resp.get('msg')}; emergency_close={rollback.get('status')}",
                "sl_result": {"status": "error", "error": resp.get("msg")},
                "tp_orders": [],
                "tp_repair_state": "not_attempted",
                "rolled_back": rollback.get("status") == "closed",
                "emergency_close": rollback,
            }

        order = (resp.get("data") or {}).get("order") or resp.get("data") or {}
        sl_result = {
            "status": "created",
            "order_id": str(order.get("orderId", "")),
            "client_order_id": order.get("clientOrderId") or None,
            "stop_price": sl_price,
            "submitted_trigger": params["stopPrice"],
            "qty": position_qty,
        }

    verified = get_open_protection_directional(symbol, direction)
    verified_sl_valid, protection_audit = _audit_exact_single_sl(
        verified, direction=direction, avg_price=avg_price,
        expected_price=desired_sl_price, expected_qty=position_qty,
    )

    if not verified_sl_valid:
        # Preserve the existing fail-safe post-entry policy: if the exchange
        # confirms missing/duplicate/mismatched protection, try to flatten the
        # just-opened residual. A query error is explicitly identified as UNKNOWN
        # in the journal payload rather than described as proof that SL is absent.
        rollback = emergency_close_position(
            symbol, direction, position_qty,
            reason_token=f"SLVERIFY:{trade_id or bx_symbol}",
            require_live_position=True,
        )
        return {
            "status": "SL_UNVERIFIED",
            "symbol": symbol,
            "bx_symbol": bx_symbol,
            "direction": direction,
            "avg_price": avg_price,
            "qty": position_qty,
            "sl_result": sl_result,
            "tp_orders": [],
            "tp_repair_state": "not_attempted",
            "protection_audit": protection_audit,
            "error": f"SL invariant failed after placement: {protection_audit.get('audit_reason')}",
            "rolled_back": rollback.get("status") == "closed",
            "emergency_close": rollback,
        }

    # Adapt the TP profile to the confirmed exchange position size. Legacy
    # reconciliation retains its single-TP fallback; strict new-entry mode
    # rejects that downgrade after the full-position SL has been installed.
    tp_levels_norm = _select_supported_tp_levels(
        tp_levels_norm, position_qty=position_qty, precision=precision, min_qty=min_qty
    )
    if require_two_tp and len(tp_levels_norm) != 2:
        return {
            "status": "PROTECTION_FAILED", "symbol": symbol, "bx_symbol": bx_symbol,
            "direction": direction, "avg_price": avg_price, "qty": position_qty,
            "sl_result": sl_result, "tp_orders": [], "tp_repair_state": "not_attempted",
            "tp_mode": "unavailable", "error": "post_fill_quantity_cannot_support_two_tp_legs",
            "protection_audit": protection_audit,
        }
    if not tp_levels_norm:
        return {
            "status": "PROTECTION_FAILED",
            "symbol": symbol,
            "bx_symbol": bx_symbol,
            "direction": direction,
            "avg_price": avg_price,
            "qty": position_qty,
            "sl_result": sl_result,
            "tp_orders": [],
            "tp_repair_state": "not_attempted",
            "error": "no TP profile can be supported by the filled position quantity",
            "protection_audit": protection_audit,
            "rolled_back": False,
        }
    tp_mode = "single_tp" if len(tp_levels_norm) == 1 else "two_tp"
    log.info(
        "[BINGX] %s %s TP profile selected: mode=%s legs=%s qty=%s min_qty=%s",
        symbol, direction, tp_mode, ",".join(str(x.get("leg", "")).upper() for x in tp_levels_norm),
        _format_qty(position_qty, precision), _format_qty(min_qty, precision) if min_qty > 0 else "0",
    )

    try:
        desired_qtys = _allocate_tp_quantities(
            position_qty=position_qty,
            precision=precision,
            min_qty=min_qty,
            fractions=[x["close_fraction"] for x in tp_levels_norm],
            fixed_quantities=(
                [x["qty"] for x in tp_levels_norm]
                if all("qty" in x for x in tp_levels_norm) else None
            ),
        )
    except ValueError as exc:
        return {
            "status": "PROTECTION_FAILED",
            "symbol": symbol,
            "bx_symbol": bx_symbol,
            "direction": direction,
            "avg_price": avg_price,
            "qty": position_qty,
            "sl_result": sl_result,
            "tp_orders": [],
            "tp_repair_state": "not_attempted",
            "error": str(exc),
            "protection_audit": protection_audit,
        }

    tp_results = []
    market_tp_attempts = []
    market_tp_unresolved = False
    stale_tp_cancellations = []
    # Covers failures both when replacing a wrong-quantity TP for a desired leg
    # and when removing an unclaimed stale TP after creating desired protection.
    # A failed cancellation means an unexpected live TP may remain on the exchange.
    stale_tp_cleanup_failed = False
    handled_existing_tp_ids: set[str] = set()
    current_price = None
    current_price_checked = False

    for level, tp_qty in zip(tp_levels_norm, desired_qtys):
        leg = str(level["leg"])
        pnl_pct = float(level["pnl_pct"])
        tp_price = avg_price * (1.0 + pnl_pct / 100.0) if direction == "LONG" else avg_price * (1.0 - pnl_pct / 100.0)

        existing_leg = None
        for order in existing_tp:
            existing_order_id = str(order.get("orderId", ""))
            if existing_order_id and existing_order_id in handled_existing_tp_ids:
                continue
            if _tp_leg_from_order(order, leg, tp_price, price_precision, trade_id, direction=direction):
                existing_leg = order
                break

        if existing_leg:
            existing_order_id = str(existing_leg.get("orderId", ""))
            if existing_order_id:
                handled_existing_tp_ids.add(existing_order_id)
            existing_qty = float(existing_leg.get("origQty", 0) or existing_leg.get("quantity", 0) or 0)
            # An existing TP is reusable only when both price and quantity match
            # the current desired leg. Reusing a smaller/older order can leave
            # part of the position unprotected; reusing a larger one can over-close.
            qty_matches = abs(existing_qty - tp_qty) <= max(tp_qty * 1e-6, 1e-12)
            if qty_matches:
                tp_results.append(
                    {
                        "leg": leg,
                        "status": "already_exists",
                        "order_id": str(existing_leg.get("orderId", "")),
                        "client_order_id": str(existing_leg.get("clientOrderId", "")),
                        "price": float(existing_leg.get("stopPrice", 0) or existing_leg.get("price", 0) or 0),
                        "qty": existing_qty,
                        "pnl_pct": pnl_pct,
                    }
                )
                continue

            old_order_id = str(existing_leg.get("orderId", ""))
            if old_order_id:
                cancel_ok, cancel_note = _cancel_protection_order_verified(symbol, direction, existing_leg)
                if not cancel_ok:
                    stale_tp_cleanup_failed = True
                    stale_tp_cancellations.append({
                        "order_id": old_order_id,
                        "leg": leg,
                        "status": "error",
                        "error": cancel_note,
                    })
                    tp_results.append({
                        "leg": leg,
                        "status": "error",
                        "order_id": old_order_id,
                        "error": f"stale TP cancel failed: {cancel_note}",
                        "qty": tp_qty,
                        "pnl_pct": pnl_pct,
                    })
                    continue

        if not current_price_checked:
            current_price = _current_close_price(symbol)
            current_price_checked = True

        if current_price is None:
            tp_results.append({"leg": leg, "status": "deferred", "reason": "current_price_unavailable", "price": tp_price, "qty": tp_qty, "pnl_pct": pnl_pct})
            continue

        trigger_invalid = (direction == "LONG" and tp_price <= current_price) or (direction == "SHORT" and tp_price >= current_price)

        if trigger_invalid:
            log.warning("[BINGX] TP market execution for %s %s: price=%s current=%s (trigger crossed)", symbol, leg, _format_price(tp_price, price_precision), _format_price(current_price, price_precision))
            client_order_id = build_tp_client_order_id(leg, trade_id)
            market_params = {
                "symbol": bx_symbol,
                "side": "SELL" if direction == "LONG" else "BUY",
                "positionSide": direction,
                "type": "MARKET",
                "quantity": _format_qty(tp_qty, precision),
            }

            resp = _post_protection_order_verified(symbol, direction, market_params, client_order_id, max_attempts=2, retry_delay=0.25)
            if resp.get("code") not in (0, "0"):
                log.error("[BINGX] TP market close failed: %s msg=%s", leg, resp.get("msg"))
                uncertain = bool(resp.get("protection_state_unknown"))
                market_tp_unresolved = market_tp_unresolved or uncertain
                if uncertain:
                    market_tp_attempts.append({"leg": leg, "order_id": None, "unresolved": True, "error": resp.get("msg")})
                tp_results.append({"leg": leg, "status": "error", "error": f"code={resp.get('code')} msg={resp.get('msg')}", "protection_state_unknown": uncertain, "qty": tp_qty, "pnl_pct": pnl_pct, "immediate_market": True})
            else:
                order = (resp.get("data") or {}).get("order") or resp.get("data") or {}
                market_order_id = str(order.get("orderId", "") or "").strip()
                if not market_order_id:
                    market_tp_unresolved = True
                    market_tp_attempts.append({"leg": leg, "order_id": None, "unresolved": True, "error": "market_tp_ack_missing_order_id"})
                    tp_results.append({
                        "leg": leg, "status": "error", "immediate_market": True,
                        "error": "market_tp_ack_missing_order_id",
                        "protection_state_unknown": True, "qty": tp_qty, "pnl_pct": pnl_pct,
                    })
                    break
                try:
                    market_state = get_order(symbol, market_order_id)
                except Exception as exc:
                    market_state = {"status": "error", "error": f"market_tp_order_lookup_exception:{type(exc).__name__}:{exc}"}
                terminal_states = {"FILLED", "CANCELED", "CANCELLED", "EXPIRED", "REJECTED", "FAILED"}
                active_states = {"NEW", "PENDING", "PARTIALLY_FILLED", "PARTIALLYFILLED"}
                market_status = str(market_state.get("order_status") or "").strip().upper() if isinstance(market_state, dict) else ""
                # A partially-filled MARKET order may still be live. Cancel and
                # re-query the same order identity before reading the residual
                # position or allowing another TP order to be submitted.
                for cancel_attempt in range(3):
                    if market_status in terminal_states:
                        break
                    if market_status not in active_states:
                        break
                    try:
                        cancel_order(symbol, market_order_id)
                    except Exception as exc:
                        log.warning("[BINGX] MARKET TP cancel attempt %s failed for %s: %s", cancel_attempt + 1, market_order_id, type(exc).__name__)
                    time.sleep(0.2 * (cancel_attempt + 1))
                    try:
                        refreshed_market_state = get_order(symbol, market_order_id)
                    except Exception as exc:
                        refreshed_market_state = {"status": "error", "error": f"market_tp_terminal_recheck:{type(exc).__name__}"}
                    if isinstance(refreshed_market_state, dict) and refreshed_market_state.get("status") == "ok":
                        market_state = refreshed_market_state
                        market_status = str(market_state.get("order_status") or "").strip().upper()
                    else:
                        market_state = refreshed_market_state
                        market_status = ""
                terminal_confirmed = market_status in terminal_states
                try:
                    market_filled_qty = float(market_state.get("executed_qty")) if isinstance(market_state, dict) and market_state.get("executed_qty") is not None else None
                except (TypeError, ValueError, OverflowError):
                    market_filled_qty = None
                if market_filled_qty is not None and (not math.isfinite(market_filled_qty) or market_filled_qty < 0):
                    market_filled_qty = None
                qty_tolerance = max(1e-10, float(tp_qty) * 1e-6)
                fully_filled = (
                    terminal_confirmed and market_status == "FILLED"
                    and market_filled_qty is not None
                    and market_filled_qty + qty_tolerance >= float(tp_qty)
                )
                attempt = {
                    "leg": leg, "order_id": market_order_id,
                    "order_status": market_status or "UNKNOWN",
                    "executed_qty": market_filled_qty,
                    "terminal_confirmed": terminal_confirmed,
                    "unresolved": not terminal_confirmed,
                }
                market_tp_attempts.append(attempt)
                if not terminal_confirmed:
                    market_tp_unresolved = True
                    tp_results.append({
                        "leg": leg, "status": "error", "order_type": "MARKET",
                        "immediate_market": True, "order_id": market_order_id,
                        "client_order_id": order.get("clientOrderId") or None,
                        "price": current_price, "qty": tp_qty, "pnl_pct": pnl_pct,
                        "order_status": market_status or "UNKNOWN", "executed_qty": market_filled_qty,
                        "order_lookup": market_state, "protection_state_unknown": True,
                        "error": "market_tp_terminal_state_unconfirmed",
                    })
                    break
                if fully_filled:
                    tp_results.append({
                        "leg": leg, "status": "executed", "order_type": "MARKET",
                        "immediate_market": True, "order_id": market_order_id,
                        "client_order_id": order.get("clientOrderId") or None,
                        "price": float(market_state.get("avg_price") or current_price),
                        "qty": market_filled_qty, "pnl_pct": pnl_pct,
                        "order_status": market_status, "order_lookup": market_state,
                    })
                else:
                    tp_results.append({
                        "leg": leg, "status": "error", "order_type": "MARKET",
                        "immediate_market": True, "order_id": market_order_id,
                        "client_order_id": order.get("clientOrderId") or None,
                        "price": float(market_state.get("avg_price") or current_price),
                        "qty": tp_qty, "pnl_pct": pnl_pct,
                        "order_status": market_status, "executed_qty": market_filled_qty,
                        "order_lookup": market_state,
                        "protection_state_unknown": False,
                        "error": "market_tp_partially_filled_or_terminal_without_full_fill",
                    })
            continue

        client_order_id = build_tp_client_order_id(leg, trade_id)
        params = {
            "symbol": bx_symbol,
            "side": "SELL" if direction == "LONG" else "BUY",
            "positionSide": direction,
            "type": "TAKE_PROFIT_MARKET",
            "stopPrice": _format_price(tp_price, price_precision),
            "quantity": _format_qty(tp_qty, precision),
        }

        resp = _post_protection_order_verified(symbol, direction, params, client_order_id)
        if resp.get("code") not in (0, "0"):
            log.error("[BINGX] TP order failed: %s code=%s msg=%s", leg, resp.get("code"), resp.get("msg"))
            tp_results.append({"leg": leg, "status": "error", "error": f"code={resp.get('code')} msg={resp.get('msg')}", "protection_state_unknown": bool(resp.get("protection_state_unknown")), "qty": tp_qty, "pnl_pct": pnl_pct})
            continue

        order = (resp.get("data") or {}).get("order") or resp.get("data") or {}
        tp_results.append({
            "leg": leg,
            "status": "created",
            "order_id": str(order.get("orderId", "")),
            "client_order_id": order.get("clientOrderId") or None,
            "price": tp_price,
            "submitted_trigger": params["stopPrice"],
            "qty": tp_qty,
            "pnl_pct": pnl_pct,
        })

    # Every acknowledged immediate MARKET TP, including a partial fill, changes
    # or may change the live position. Reconcile only after its order is terminal.
    if market_tp_attempts:
        if market_tp_unresolved or any(item.get("unresolved") for item in market_tp_attempts):
            verified_sl_valid = False
            protection_audit = {
                **(protection_audit if isinstance(protection_audit, dict) else {}),
                "audit_reason": "MARKET_TP_ORDER_TERMINAL_UNCONFIRMED",
                "market_tp_attempts": market_tp_attempts,
            }
        else:
            try:
                live_position = get_position_directional(symbol, direction, close_connection=True)
            except Exception as exc:
                live_position = {"status": "error", "error": f"post_market_tp_position_lookup:{type(exc).__name__}:{exc}"}
            live_status = str(live_position.get("status", "")).lower() if isinstance(live_position, dict) else "error"
            live_qty = abs(_safe_float(live_position.get("positionAmt"), 0.0)) if isinstance(live_position, dict) else 0.0
            qty_tolerance = max(1e-8, position_qty * 0.001)
            position_flat = (
                live_status == "not_found"
                or (live_status == "found" and math.isfinite(live_qty) and live_qty <= qty_tolerance)
            )
            if position_flat:
                try:
                    flat_confirmation = get_position_directional(symbol, direction, close_connection=True)
                except Exception as exc:
                    flat_confirmation = {"status": "error", "error": f"post_market_tp_flat_confirmation:{type(exc).__name__}:{exc}"}
                confirm_status = str(flat_confirmation.get("status") or "").lower() if isinstance(flat_confirmation, dict) else "error"
                confirm_qty = abs(_safe_float(flat_confirmation.get("positionAmt"), 0.0)) if isinstance(flat_confirmation, dict) else float("inf")
                confirmed_flat = (
                    confirm_status == "not_found"
                    or (confirm_status == "found" and math.isfinite(confirm_qty) and confirm_qty <= qty_tolerance)
                )
                if confirmed_flat:
                    total_market_executed_qty = sum(
                        max(0.0, _safe_float(item.get("executed_qty"), 0.0))
                        for item in market_tp_attempts
                    )
                    flat_audit = {
                        "first_flat_confirmation": live_position,
                        "second_flat_confirmation": flat_confirmation,
                        "market_tp_attempts": market_tp_attempts,
                        "market_tp_executed_qty": total_market_executed_qty,
                        "original_position_qty": position_qty,
                    }
                    if total_market_executed_qty + qty_tolerance < position_qty:
                        # Flatness is verified, but the immediate MARKET TP
                        # orders do not account for the full position reduction.
                        # Never attribute an external/manual close to the TP ladder.
                        return {
                            "status": "POSITION_CLOSED_UNATTRIBUTED", "symbol": symbol,
                            "bx_symbol": bx_symbol, "direction": direction,
                            "avg_price": avg_price, "qty": position_qty,
                            "tp_mode": tp_mode, "tp_orders": tp_results,
                            "tp_repair_state": "attempted", "stale_tp_cancellations": stale_tp_cancellations,
                            "sl_result": sl_result,
                            "protection_audit": {
                                **flat_audit,
                                "audit_reason": "POSITION_FLAT_WITHOUT_FULL_MARKET_TP_EXECUTION_EVIDENCE",
                            },
                        }
                    effective_levels = [
                        {
                            "leg": str(level["leg"]),
                            "pnl_pct": float(level["pnl_pct"]),
                            "close_fraction": float(target_qty / position_qty) if position_qty > 0 else 0.0,
                            "qty": float(target_qty),
                        }
                        for level, target_qty in zip(tp_levels_norm, desired_qtys)
                    ]
                    effective_weighted_rr = _effective_weighted_rr(effective_levels, stop_loss_pct)
                    return {
                        "status": "CLOSED_BY_IMMEDIATE_TP", "symbol": symbol,
                        "bx_symbol": bx_symbol, "direction": direction,
                        "avg_price": avg_price, "qty": position_qty, "tp_mode": tp_mode,
                        "effective_tp_levels": effective_levels,
                        "effective_weighted_rr": effective_weighted_rr,
                        "tp_orders": tp_results, "tp_repair_state": "attempted",
                        "stale_tp_cancellations": stale_tp_cancellations,
                        "sl_result": sl_result,
                        "protection_audit": {
                            **flat_audit,
                            "audit_reason": "POSITION_CLOSED_BY_IMMEDIATE_MARKET_TPS",
                        },
                    }
                if confirm_status == "found" and math.isfinite(confirm_qty) and confirm_qty > qty_tolerance:
                    live_position = flat_confirmation
                    live_status = "found"
                    live_qty = confirm_qty
                else:
                    verified_sl_valid = False
                    protection_audit = {
                        "audit_reason": "POST_MARKET_TP_POSITION_QTY_UNVERIFIED",
                        "first_position_snapshot": live_position,
                        "second_position_snapshot": flat_confirmation,
                        "market_tp_attempts": market_tp_attempts,
                    }
            if live_status == "found" and math.isfinite(live_qty) and live_qty > qty_tolerance:
                expected_residual_qty = _round_qty(live_qty, precision)
                try:
                    residual_protection = get_open_protection_directional(symbol, direction)
                except Exception as exc:
                    residual_protection = {"status": "error", "error": f"post_market_tp_sl_lookup:{type(exc).__name__}:{exc}"}
                residual_sl_valid, residual_sl_audit = _audit_exact_single_sl(
                    residual_protection, direction=direction, avg_price=avg_price,
                    expected_price=desired_sl_price, expected_qty=expected_residual_qty,
                )
                if not residual_sl_valid and residual_sl_audit.get("audit_reason") == "SL_QTY_MISMATCH":
                    replacement, replacement_audit = _replace_sl_for_residual_position(
                        symbol=symbol, direction=direction,
                        existing_protection=residual_protection,
                        avg_price=avg_price, desired_sl_price=desired_sl_price,
                        expected_qty=expected_residual_qty, precision=precision,
                        price_precision=price_precision, trade_id=trade_id,
                    )
                    residual_sl_audit = replacement_audit
                    if replacement is not None:
                        sl_result = replacement
                        residual_sl_valid = True
                    else:
                        # The guarded emergency-close helper performs a fresh,
                        # exact SL/position audit immediately before deciding
                        # whether a MARKET close is allowed. A "protected"
                        # result is therefore positive evidence that the
                        # residual position already has the required SL, even
                        # though the resize operation itself did not succeed.
                        emergency_result = (
                            replacement_audit.get("emergency_close")
                            if isinstance(replacement_audit, dict) else None
                        )
                        if (
                            isinstance(emergency_result, dict)
                            and str(emergency_result.get("status", "")).lower() == "protected"
                        ):
                            residual_sl_valid = True
                            sl_result = {
                                "status": "verified_after_resize_reconciliation",
                                "qty": expected_residual_qty,
                                "verification": emergency_result.get("verification"),
                            }
                verified_sl_valid = bool(residual_sl_valid)
                protection_audit = {
                    **(residual_sl_audit if isinstance(residual_sl_audit, dict) else {}),
                    "post_market_tp_position_qty": live_qty,
                    "post_market_tp_expected_qty": expected_residual_qty,
                    "post_market_tp_position_snapshot": live_position,
                    "market_tp_attempts": market_tp_attempts,
                }
            elif not position_flat:
                verified_sl_valid = False
                protection_audit = {
                    "audit_reason": "POST_MARKET_TP_POSITION_QTY_UNVERIFIED",
                    "position_snapshot": live_position,
                    "market_tp_attempts": market_tp_attempts,
                }

    # Reconcile the complete desired TP set, not only its members. When a
    # position changes profile (e.g. two TPs -> single TP), any live conditional
    # order that was not consumed by the current desired set is stale and must
    # be cancelled and verified. This deliberately runs after desired orders
    # are healthy so there is no intentional protection gap.
    stale_tps = [
        order for order in existing_tp
        if str(order.get("orderId", "")) and str(order.get("orderId", "")) not in handled_existing_tp_ids
    ]
    for stale in stale_tps:
        order_id = str(stale.get("orderId", ""))
        ok, note = _cancel_protection_order_verified(symbol, direction, stale)
        stale_tp_cancellations.append({
            "order_id": order_id,
            "status": "cancelled" if ok else "error",
            "error": None if ok else note,
        })
        if not ok:
            stale_tp_cleanup_failed = True

    successful_tps = [t for t in tp_results if t.get("status") in {"created", "already_exists", "executed"}]
    if not verified_sl_valid or stale_tp_cleanup_failed:
        final_status = "PROTECTION_FAILED"
    elif len(successful_tps) == len(tp_levels_norm):
        final_status = "PROTECTED"
    else:
        final_status = "SL_ONLY"

    effective_levels = [
        {
            "leg": str(level["leg"]),
            "pnl_pct": float(level["pnl_pct"]),
            "close_fraction": float(qty / position_qty) if position_qty > 0 else 0.0,
            "qty": float(qty),
        }
        for level, qty in zip(tp_levels_norm, desired_qtys)
    ]
    effective_weighted_rr = _effective_weighted_rr(effective_levels, stop_loss_pct)

    return {
        "status": final_status,
        "symbol": symbol,
        "bx_symbol": bx_symbol,
        "direction": direction,
        "avg_price": avg_price,
        "qty": position_qty,
        "tp_mode": tp_mode,
        "effective_tp_levels": effective_levels,
        "effective_weighted_rr": effective_weighted_rr,
        "tp_orders": tp_results,
        "tp_repair_state": "attempted",
        "stale_tp_cancellations": stale_tp_cancellations,
        "sl_result": sl_result,
        "protection_audit": protection_audit,
        **(
            {
                "emergency_close": protection_audit.get("emergency_close"),
                "rolled_back": str(protection_audit.get("emergency_close", {}).get("status", "")).lower() == "closed",
            }
            if isinstance(protection_audit, dict) and isinstance(protection_audit.get("emergency_close"), dict)
            else {}
        ),
    }


def _replace_sl_for_residual_position(
    *,
    symbol: str,
    direction: str,
    existing_protection: dict,
    avg_price: float,
    desired_sl_price: float,
    expected_qty: float,
    precision: int,
    price_precision: int,
    trade_id: str | None,
) -> tuple[dict | None, dict[str, Any]]:
    sl_orders = existing_protection.get("sl_orders") if isinstance(existing_protection, dict) else None
    if (
        not isinstance(existing_protection, dict)
        or existing_protection.get("status") != "ok"
        or not isinstance(sl_orders, list)
        or len(sl_orders) != 1
        or not isinstance(sl_orders[0], dict)
    ):
        return None, {"audit_reason": "SL_RESIZE_REQUIRES_ONE_VERIFIED_ORDER"}

    old_sl = sl_orders[0]
    if not _validate_sl_order_for_position(
        old_sl, direction, avg_price, expected_price=desired_sl_price,
    ):
        return None, {"audit_reason": "SL_RESIZE_EXISTING_ORDER_INVALID"}

    old_order_id = str(old_sl.get("orderId") or "")
    # Resolve the exchange symbol before any failure handler can need it.
    # The guarded emergency-close path is also used when the first position
    # read fails, which occurs before the replacement-order block below.
    bx_symbol = to_bx_symbol(symbol)
    cancelled, cancel_note = _cancel_protection_order_verified(symbol, direction, old_sl)
    if not cancelled:
        return None, {
            "audit_reason": "SL_RESIZE_CANCEL_FAILED",
            "old_sl_order_id": old_order_id,
            "cancel_error": cancel_note,
        }

    def _fail_after_old_sl_cancel(audit: dict[str, Any]) -> tuple[None, dict[str, Any]]:
        """Do not leave a confirmed-open position without its old SL.

        After the old stop has been cancelled, every replacement failure must
        either prove a new valid stop exists or attempt a guarded emergency close.
        The close helper independently re-reads position and protection and will
        refuse to submit a MARKET order when either state is unavailable or a
        valid replacement SL is visible.
        """
        try:
            emergency = emergency_close_position(
                symbol, direction, expected_qty,
                reason_token=f"SLRESIZEFAIL:{trade_id or bx_symbol or symbol}:{old_order_id}",
                require_live_position=True,
                require_unprotected_position=True,
                expected_sl_price=desired_sl_price,
            )
        except Exception as exc:
            emergency = {
                "status": "error",
                "error": f"emergency_close_exception:{type(exc).__name__}:{exc}",
                "escalation_required": True,
            }
        return None, {
            **audit,
            "old_sl_order_id": old_order_id,
            "sl_resize_cancel_note": cancel_note,
            "emergency_close": emergency,
            "escalation_required": str(emergency.get("status", "")).lower() not in {"closed", "protected"},
        }

    try:
        live_position = get_position_directional(symbol, direction, close_connection=True)
    except Exception as exc:
        return _fail_after_old_sl_cancel({
            "audit_reason": "SL_RESIZE_POSITION_LOOKUP_FAILED",
            "error": f"{type(exc).__name__}:{exc}",
        })

    live_status = str(live_position.get("status", "")).lower() if isinstance(live_position, dict) else "error"
    live_qty = abs(_safe_float(live_position.get("positionAmt"), 0.0)) if isinstance(live_position, dict) else 0.0
    qty_tolerance = max(1e-8, expected_qty * 0.001)
    if (
        live_status != "found"
        or not math.isfinite(live_qty)
        or live_qty <= 0
        or abs(live_qty - expected_qty) > qty_tolerance
    ):
        return _fail_after_old_sl_cancel({
            "audit_reason": "SL_RESIZE_POSITION_CHANGED",
            "expected_qty": expected_qty,
            "observed_qty": live_qty,
            "position_snapshot": live_position,
        })

    replacement_qty = _round_qty(live_qty, precision)
    if replacement_qty <= 0 or not _qty_matches_position(replacement_qty, live_qty):
        return _fail_after_old_sl_cancel({
            "audit_reason": "SL_RESIZE_QUANTITY_INVALID",
            "expected_qty": expected_qty,
            "observed_qty": live_qty,
            "replacement_qty": replacement_qty,
        })

    params = {
        "symbol": bx_symbol,
        "side": "SELL" if direction == "LONG" else "BUY",
        "positionSide": direction,
        "type": "STOP_MARKET",
        "workingType": "MARK_PRICE",
        "stopPrice": _format_price(desired_sl_price, price_precision),
        "quantity": _format_qty(replacement_qty, precision),
    }
    response = _post_protection_order_verified(
        symbol, direction, params, build_sl_client_order_id(trade_id),
    )
    if not isinstance(response, dict) or response.get("code") not in (0, "0"):
        return _fail_after_old_sl_cancel({
            "audit_reason": "SL_RESIZE_REPLACEMENT_FAILED",
            "replacement_error": (
                response.get("msg", "malformed response")
                if isinstance(response, dict) else "malformed response"
            ),
            "replacement_response": response,
        })

    try:
        verified_protection = get_open_protection_directional(symbol, direction)
    except Exception as exc:
        return _fail_after_old_sl_cancel({
            "audit_reason": "SL_RESIZE_READBACK_FAILED",
            "replacement_error": f"{type(exc).__name__}:{exc}",
        })
    valid, audit = _audit_exact_single_sl(
        verified_protection,
        direction=direction,
        avg_price=avg_price,
        expected_price=desired_sl_price,
        expected_qty=replacement_qty,
    )
    audit = {
        **audit,
        "sl_resize_old_order_id": old_order_id,
        "sl_resize_cancel_note": cancel_note,
        "sl_resize_position_qty": live_qty,
        "sl_resize_expected_qty": expected_qty,
    }
    if not valid:
        return _fail_after_old_sl_cancel({
            **audit,
            "audit_reason": "SL_RESIZE_REPLACEMENT_NOT_VERIFIED",
        })

    data = response.get("data") if isinstance(response.get("data"), dict) else {}
    order = data.get("order") if isinstance(data.get("order"), dict) else data
    return {
        "status": "resized",
        "order_id": str(order.get("orderId") or ""),
        "client_order_id": order.get("clientOrderId") or None,
        "stop_price": desired_sl_price,
        "qty": replacement_qty,
    }, audit


def _validate_sl_order_for_position(
    order: dict, direction: str, avg_price: float,
    *, expected_price: float | None = None, expected_qty: float | None = None,
) -> bool:
    order_type = str(order.get("type", "")).upper()
    if order_type not in {"STOP", "STOP_MARKET"}:
        return False

    try:
        sl_price = float(order.get("stopPrice", 0) or order.get("price", 0) or 0)
        qty = float(order.get("origQty", 0) or order.get("quantity", 0) or 0)
    except (TypeError, ValueError):
        return False

    if not all(math.isfinite(value) for value in (sl_price, qty, avg_price)) or sl_price <= 0 or qty <= 0 or avg_price <= 0:
        return False
    working_type = str(order.get("workingType") or "").strip().upper()
    if working_type and working_type != "MARK_PRICE":
        return False

    direction = str(direction).upper()
    expected_side = "SELL" if direction == "LONG" else "BUY" if direction == "SHORT" else None
    actual_side = str(order.get("side") or "").strip().upper()
    if expected_side is None or actual_side != expected_side:
        return False
    if direction == "LONG":
        protective = sl_price < avg_price
    elif direction == "SHORT":
        protective = sl_price > avg_price
    else:
        return False

    # A break-even stop at the exact entry price is a valid protection state,
    # but only when the caller explicitly expects that entry price. Do not
    # globally relax the directional check for arbitrary equal-price stops.
    if not protective and expected_price is not None:
        expected = float(expected_price)
        be_expected = _sl_price_matches(expected, avg_price) and _sl_price_matches(sl_price, avg_price)
        profit_lock_expected = (
            _sl_price_matches(sl_price, expected)
            and (
                (direction == "LONG" and avg_price < expected <= avg_price * 1.003)
                or (direction == "SHORT" and avg_price * 0.997 <= expected < avg_price)
            )
        )
        protective = be_expected or profit_lock_expected

    if not protective:
        return False
    if expected_price is not None and not _sl_price_matches(sl_price, float(expected_price)):
        return False
    if expected_qty is not None and not _qty_matches_position(qty, float(expected_qty)):
        return False
    return True


def _audit_exact_single_sl(
    protection_response: dict,
    *,
    direction: str,
    avg_price: float,
    expected_price: float | None,
    expected_qty: float,
) -> tuple[bool, dict[str, Any]]:
    """Require exactly one exchange-visible SL whose price and qty protect the residual."""
    response = protection_response if isinstance(protection_response, dict) else {}
    orders = response.get("sl_orders", [])
    orders = list(orders) if response.get("status") == "ok" and isinstance(orders, list) else []

    def _num(order: dict, *keys: str) -> float:
        for key in keys:
            try:
                value = float(order.get(key, 0) or 0)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(value):
                return value
        return 0.0

    valid = [
        order for order in orders
        if isinstance(order, dict) and _validate_sl_order_for_position(
            order, direction, avg_price,
            expected_price=expected_price, expected_qty=expected_qty,
        )
    ]
    passed = response.get("status") == "ok" and len(orders) == 1 and len(valid) == 1
    if response.get("status") != "ok":
        reason = "OPEN_ORDERS_UNVERIFIABLE"
    elif not orders:
        reason = "SL_MISSING"
    elif len(orders) > 1:
        reason = "SL_MULTIPLE_ORDERS"
    elif not valid:
        observed = orders[0] if isinstance(orders[0], dict) else {}
        observed_qty = _num(observed, "origQty", "quantity")
        observed_price = _num(observed, "stopPrice", "price")
        if expected_qty > 0 and not _qty_matches_position(observed_qty, expected_qty):
            reason = "SL_QTY_MISMATCH"
        elif expected_price is not None and expected_price > 0 and not _sl_price_matches(observed_price, expected_price):
            reason = "SL_PRICE_MISMATCH"
        elif str(observed.get("type", "")).upper() not in {"STOP", "STOP_MARKET"}:
            reason = "SL_ORDER_TYPE_INVALID"
        else:
            reason = "SL_NOT_PROTECTIVE_OR_INVALID"
    else:
        reason = "OK"
    audit = {
        "open_orders_status": response.get("status"),
        "open_orders_error": response.get("error"),
        "sl_count": len(orders),
        "valid_sl_count": len(valid),
        "sl_order_ids": [str(order.get("orderId") or order.get("order_id") or "") for order in orders if isinstance(order, dict)],
        "sl_order_qty": [_num(order, "origQty", "quantity") for order in orders if isinstance(order, dict)],
        "sl_order_prices": [_num(order, "stopPrice", "price") for order in orders if isinstance(order, dict)],
        "expected_position_qty": float(expected_qty),
        "expected_sl_price": float(expected_price) if expected_price is not None else None,
        "audit_reason": reason,
    }
    return bool(passed), audit
