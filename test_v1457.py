import pandas as pd
import pytest
import run_once as ro

H = 3600000
END = 500000*H-1


def bars(end, step, count):
    return [dict(close_time=end-(count-i-1)*step, close=100+i*.01) for i in range(count)]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("offset", [-H, 0, H])
def test_btc_age(monkeypatch, side, offset):
    monkeypatch.setattr(ro, "_latest_btc_close", lambda: END)
    frame = pd.DataFrame(bars(END+offset, H, 10))
    assert ro._btc_entry_check(frame, side)[0] == (offset == 0)


@pytest.mark.parametrize("recovers", [False, True])
def test_btc_retry(monkeypatch, recovers):
    monkeypatch.setattr(ro, "_latest_btc_close", lambda: END)
    monkeypatch.setattr(ro.time, "sleep", lambda _: None)
    monkeypatch.setattr(ro, "_kline_request_cache_key", lambda *a: "btc")
    cache = {"btc": True, "other": 1}
    monkeypatch.setattr(ro, "_KLINE_REQUEST_CACHE", cache)
    calls = []
    def fetch(*args, **kwargs):
        calls.append(1)
        return bars(END if recovers and "btc" not in cache else END-H, H, 10)
    monkeypatch.setattr(ro, "_fetch_market_klines_scan", fetch)
    if recovers:
        assert ro._fresh_btc_rows()[-1]["close_time"] == END
    else:
        with pytest.raises(ValueError, match="BTC_1H_CLOSE_MISMATCH"):
            ro._fresh_btc_rows()
    assert len(calls) == 2 and cache == {"other": 1}


@pytest.mark.parametrize("recovers", [False, True])
def test_full_but_lagging_4h(monkeypatch, recovers):
    old = bars(END-4*H, 4*H, 400)
    calls = []
    def fetch(*args):
        calls.append(args)
        return bars(END, 4*H, 412) if recovers else old
    monkeypatch.setattr(ro, "_fetch_market_klines_scan", fetch)
    result = ro._guard_4h_snapshot("TEST", "LONG", "DEMAND_RECLAIM_LONG_4H",
                                     END, {("TEST","4h"):old}, {})
    assert len(calls) == 1
    assert result["trend_4h"] == ("BULL" if recovers else "UNKNOWN")


@pytest.mark.parametrize("tf,width",[("1h",H),("4h",4*H)])
def test_no_lookahead(tf,width):
    frame = pd.DataFrame(bars(END-width,width,400)+[dict(close_time=END+width,close=1)])
    assert ro._trend_tail_current(frame, tf, END-1)
    assert not ro._trend_tail_current(frame, tf, END)
