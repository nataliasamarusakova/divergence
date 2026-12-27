"""Independent 4h Ajay setups, confirmed by a single closed 15m bar after contact."""
from .admission import finite_number
from .signals import _make_event
from .sr_context import _build_zones

SHORT = "SUPPLY_REJECTION_SHORT_4H"
LONG = "DEMAND_RECLAIM_LONG_4H"
SIDES = {SHORT: "SHORT", LONG: "LONG"}
M15 = 900_000
H4 = 16 * M15


def _distance(side, zone, price):
    edge = zone["upper"] if side == "LONG" else zone["lower"]
    return (price - edge if side == "LONG" else edge - price) * 100 / price


def _active(snapshot, ts):
    if (snapshot.get("timeframe") != "4h" or snapshot.get("source") != "binance_usds_m_futures"
            or snapshot.get("latest_closed_timestamp") != ((ts + 1) // H4 - 1) * H4):
        return []
    return [z for z in _build_zones(snapshot) if not z.get("broken")
            and not z.get("bos_timestamp") and isinstance(z.get("created_timestamp"), int)
            and z["created_timestamp"] > 0 and z["created_timestamp"] + H4 <= ts + 1 - 2*M15]


def detect(symbol, rows, expected, snapshot_loader):
    """Check price/volume before requesting a snapshot. All times are Binance close ms."""
    if len(rows) < 21 or (expected + 1) % M15:
        return None, "INSUFFICIENT_OR_UNALIGNED_15M"
    bars = []
    for i, row in enumerate(rows[-21:]):
        if row.get("close_time") != expected - (20-i)*M15:
            return None, "STALE_OR_GAPPED_15M"
        values = [finite_number(row.get(k)) for k in ("open","high","low","close","volume")]
        if None in values:
            return None, "INVALID_15M"
        o, h, low, close, volume = values
        if not (0 < low <= min(o, close) <= max(o, close) <= h and volume >= 0):
            return None, "INVALID_15M"
        bars.append(values)
    prev, touch, current = bars[-3:]
    o, _, _, price, volume = current
    avg = sum(b[4] for b in bars[:-1])/20
    if avg <= 0 or volume < avg*1.05:
        return None, "VOLUME_BELOW_1_05"
    if price > max(o, touch[1]):
        typ, kind = LONG, "L"
        if rows[-1].get("taker_flow_valid") is not True or (finite_number(rows[-1].get("bar_delta_usdt")) or 0) <= 0:
            return None, "DEMAND_BUY_DELTA_MISSING_OR_NEGATIVE"
    elif price < min(o, touch[2]):
        typ, kind = SHORT, "H"
    else:
        return None, "NO_15M_STRUCTURE_BREAK"
    side = SIDES[typ]
    snapshot = snapshot_loader(symbol)
    matches = []
    for z in _active(snapshot, expected):
        if z["kind"] != kind:
            continue
        lo, hi = z["lower"], z["upper"]
        if touch[2] > hi or touch[1] < lo:
            continue
        # A wick may sweep the distal edge. A close through that edge invalidates the touch.
        if side == "LONG":
            valid = prev[2] > hi and touch[3] >= lo and price > hi and current[2] >= lo
        else:
            valid = prev[1] < lo and touch[3] <= hi and price < lo and current[1] <= hi
        if valid:
            matches.append((_distance(side, z, price), z))
    if not matches:
        return None, "NO_VALID_DEMAND_TOUCH" if side == "LONG" else "NO_VALID_SUPPLY_TOUCH"
    distance, z = min(matches, key=lambda x: x[0])
    if distance > (1.0 if side == "LONG" else 1.75) + 1e-9:
        return None, "ZONE_DISTANCE_EXCEEDED"
    origin = {k: z[k] for k in ("kind","created_timestamp","lower","upper")}
    origin.update(touch_close=expected-M15, confirmation_close=expected,
                  distance_pct=distance, source_symbol=snapshot["source_symbol"])
    fact = dict(engine="ZONE_REACTION_4H", detection_close_price=price, zone_origin=origin,
                volume_ratio=volume/avg, bar_delta_usdt=finite_number(rows[-1].get("bar_delta_usdt")))
    return _make_event(symbol, "4h", typ, side, expected, expected-M15, fact), "CONFIRMED"


def validate(typ, side, origin, price, snapshot, expected):
    if (SIDES.get(typ) != side or not isinstance(origin, dict) or not isinstance(snapshot, dict)
            or not origin.get("source_symbol") or origin.get("source_symbol") != snapshot.get("source_symbol")
            or origin.get("confirmation_close") != expected or origin.get("touch_close") != expected-M15
            or not (finite_number(price) or 0) > 0):
        return "ZONE_SIGNAL_STALE_OR_INVALID"
    for z in _active(snapshot, expected):
        if z["kind"] != ("L" if side == "LONG" else "H"):
            continue
        if all(z[k] == origin.get(k) for k in ("kind","created_timestamp","lower","upper")):
            distance = _distance(side, z, float(price))
            if 0 < distance <= (1.0 if side == "LONG" else 1.75) + 1e-9:
                return None
            return "ZONE_PRICE_OUTSIDE_ENTRY_RANGE"
    return "ZONE_NO_LONGER_ACTIVE"


def recheck(event, rows, expected, snapshot_loader):
    """The short and full kline requests may disagree even at identical close."""
    try:
        fresh, reason = detect(event["symbol"], rows, expected, snapshot_loader)
        if not fresh:
            return reason
        if fresh["event_id"] != event["event_id"] or fresh["direction"] != event["direction"]:
            return "ZONE_SIGNAL_CHANGED"
        for key in ("zone_origin", "volume_ratio", "bar_delta_usdt", "detection_close_price"):
            if fresh["event_fact"].get(key) != event["event_fact"].get(key):
                return "ZONE_CONFIRMATION_CHANGED"
    except Exception as exc:
        return "ZONE_RECHECK_FAILED_" + type(exc).__name__
    return None
