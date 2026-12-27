"""Frozen new-entry policy. Never applied to existing positions or protective orders."""
import math
from .version import APP_VERSION

def finite_number(raw):
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def short_reversal(event_type):
    kind = str(event_type or "").upper().strip()
    return (kind in {"SUPPLY_REJECTION_SHORT_4H", "BREAKER_BLOCK_BEARISH", "CRT_BEARISH",
                     "LIQUIDITY_SWEEP_RECLAIM", "SFP_BEARISH"}
            or kind.startswith(("REGULAR_BEARISH_", "HIDDEN_BEARISH_"))
            or (kind.startswith("HARMONIC_") and kind.endswith("_SHORT")))


def evaluate_entry(direction, setup):
    setup = setup if isinstance(setup, dict) else {}
    ctx = setup.get("entry_context")
    trig = setup.get("trigger")
    ctx = ctx if isinstance(ctx, dict) else {}
    trig = trig if isinstance(trig, dict) else {}
    ls = finite_number(ctx.get("ls_accounts"))
    oi = finite_number(ctx.get("oi_chg4h_pct"))
    delay = finite_number(trig.get("trigger_delay_min"))
    volume = finite_number(trig.get("volume_ratio"))
    c1 = None if ls is None or oi is None else 1.32 <= ls <= 2.045 and -100 <= oi <= 1.56
    c6 = None if delay is None or volume is None else 0 < delay <= 15 and 0 < volume <= 1.9175
    if direction not in {"LONG", "SHORT"}:
        reason = "INVALID_DIRECTION"
    elif direction == "LONG" or not short_reversal(setup.get("event_type")):
        reason = "NOT_APPLICABLE"
        c1 = c6 = None
    elif c1 and c6:
        reason = "C1_AND_C6"
    elif c1:
        reason = "C1_ONLY"
    elif c6:
        reason = "C6_ONLY"
    else:
        reason = "INPUT_UNKNOWN" if c1 is None or c6 is None else "NEITHER"
    return dict(policy="SHORT_REVERSAL_C1_OR_C6", version=APP_VERSION,
                allowed=reason in {"C1_AND_C6", "C1_ONLY", "C6_ONLY", "NOT_APPLICABLE"},
                reason=reason, c1=c1, c6=c6, ls_accounts=ls, oi_chg4h_pct=oi,
                trigger_delay_min=delay, volume_ratio=volume)
