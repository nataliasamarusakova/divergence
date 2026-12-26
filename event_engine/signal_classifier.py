"""Annotations for new entries. Never authorizes an order."""
from .admission import finite_number
from .version import APP_VERSION


def classify_signal(direction, ctx, admission, now_ms):
    ls = finite_number(admission.get("ls_accounts"))
    c6 = admission.get("c6") is True
    if not admission.get("allowed") or direction not in ("LONG", "SHORT"):
        name = "REJECTED"
    elif direction == "LONG":
        name = "LONG_STANDARD"
    elif c6 and ls is not None and ls > 1.58:
        name = "CROWD_EXHAUSTION_SHORT"
    elif c6 or admission.get("c1") is True:
        name = "DERIVATIVES_REVERSAL_SHORT"
    else:
        name = "SHORT_STANDARD"
    crowd = name == "CROWD_EXHAUSTION_SHORT"
    price = finite_number(ctx.get("price_chg24"))
    oi = finite_number(ctx.get("oi_chg4h_pct"))
    prev = finite_number(ctx.get("previous_funding_time_ms"))
    nxt = finite_number(ctx.get("next_funding_time_ms"))
    minutes = None
    if prev is not None and nxt is not None and 0 < prev <= now_ms < nxt:
        minutes = min(now_ms - prev, nxt - now_ms) / 60000
    return dict(signal_class=name, signal_priority=0 if name == "REJECTED" else 2 if crowd else 1,
                admission_branch=admission.get("reason"), crowd_exhaustion=crowd,
                c1=admission.get("c1"), c6=admission.get("c6"),
                price_oi_up=None if None in (price, oi) else price > 0 and oi > 0,
                funding_window=None if minutes is None else minutes <= 60,
                minutes_to_nearest_funding=minutes, features_asof_ts=now_ms, policy_version=APP_VERSION)


def prioritize_vst(rows, mode):
    """Stable partition within the same closed trigger bar, without moving LONG slots."""
    if mode != "vst":
        return
    groups = {}
    for i, row in enumerate(rows):
        setup = row.get("setup") or {}
        ts = finite_number((setup.get("trigger") or {}).get("trigger_bar_close_ts"))
        if row.get("direction") == "SHORT" and ts is not None and ts > 0:
            groups.setdefault(ts, []).append(i)
    for indices in groups.values():
        ranked = sorted((rows[i] for i in indices),
                        key=lambda r: (r["setup"].get("signal_profile") or {}).get("crowd_exhaustion") is not True)
        for i, row in zip(indices, ranked):
            rows[i] = row
