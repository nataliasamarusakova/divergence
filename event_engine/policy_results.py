"""Read-only, version-specific report. No guessed costs or exchange requests."""
from collections import Counter
import json
from .admission import finite_number
from .paths import DATA_DIR
from .version import APP_VERSION

CONFIRMED = "BINGX_ORDER_LINKED_FILLS_AND_INCOME_CONFIRMED"


def summarize(records):
    branches = {k: Counter() for k in ("C1_ONLY", "C6_ONLY", "C1_AND_C6")}
    seen_trades = set()
    seen_events = set()
    for rec in records:
        if rec.get("record_type") != "TRADE_CLOSE":
            continue
        admission = (rec.get("setup") or {}).get("admission") or {}
        branch = admission.get("reason")
        if admission.get("version") != APP_VERSION or branch not in branches:
            continue
        trade_id = str(rec.get("trade_id") or "").strip()
        event_id = str(rec.get("event_id") or "").strip()
        if not trade_id and not event_id:
            raise ValueError("Missing policy close identity. Reconcile before summing PnL.")
        if (trade_id and trade_id in seen_trades) or (event_id and event_id in seen_events):
            raise ValueError("Duplicate policy close. Reconcile before summing PnL.")
        if trade_id:
            seen_trades.add(trade_id)
        if event_id:
            seen_events.add(event_id)
        group = branches[branch]
        group["closed"] += 1
        net = finite_number(rec.get("net_pnl_usdt"))
        if net is None or rec.get("pnl_costs_status") != CONFIRMED:
            group["unverified"] += 1
            continue
        group["verified"] += 1
        group["net"] += net
        group["wins"] += int(net > 0)
    return branches


if __name__ == "__main__":
    path = DATA_DIR / "trades.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            results = summarize(json.loads(line) for line in stream if line.strip())
        for branch, c in results.items():
            value = format(c["net"], ".8f") if c["verified"] else "UNKNOWN"
            print(f"[POLICY_NET] {APP_VERSION} {branch} closed={c['closed']} "
                  f"verified={c['verified']} unverified={c['unverified']} "
                  f"wins_verified={c['wins']} verified_subset_usdt={value}")
