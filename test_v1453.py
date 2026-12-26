import pandas as pd
import pytest
import run_once as ro
from event_engine.signals import diagnose_15m_retest_trigger as diagnose

@pytest.mark.parametrize("final",[899999,1799999])
def test_refresh(monkeypatch,final):
    monkeypatch.setattr(ro,"_latest_15m_close",lambda:1799999)
    seq=iter([899999,final])
    monkeypatch.setattr(ro,"_fetch_market_klines_scan",lambda *a:[dict(close_time=next(seq))])
    if final==899999:
        with pytest.raises(ValueError,match="15M_CLOSE_MISMATCH"):
            ro._fresh_trigger_rows("BTC",250)
    else:
        assert ro._fresh_trigger_rows("BTC",250)[0]["close_time"]==final

@pytest.mark.parametrize("side",["LONG","SHORT"])
def test_retest_details(side):
    bars=[dict(open=100,close=101 if side=="LONG" else 99,high=102,low=98,volume=100,close_time=(i+1)*900000-1) for i in range(25)]
    def check(i):
        return diagnose(pd.DataFrame(bars),side,100,bars[i]["close_time"],max_delay_min=60,volume_mult=1.1,zone_low=97,zone_high=103)
    assert check(24)["reason"]=="no_retest_window"
    assert check(22)["reason"]=="volume_failed"
    bars[23]["volume"]=200
    assert check(22)["ok"]
    bars[24]["low" if side=="LONG" else "high"]=96 if side=="LONG" else 104
    assert check(22)["reason"]=="retest_invalidated"

@pytest.mark.parametrize("tf,width",[("4h",14400000),("1d",86400000)])
def test_htf_close(tf,width):
    assert ro._htf_close_at_event(tf,10*width-2)==9*width-1
    assert ro._htf_close_at_event(tf,10*width-1)==10*width-1
    assert ro._htf_close_at_event(tf,10*width+1)==10*width-1


def test_pine_details(monkeypatch,capsys):
    import pine_sr_diagnostic as diag
    from pine_r541_sr import Candle,compute_current_sr
    import math
    bars=[Candle(i*14400000,100,103+math.sin(i/5),97+math.sin(i/5),100,1) for i in range(500)]
    state=compute_current_sr(bars,include_horizontal_sr=True)
    state.update(source_symbol="BTCUSDT",timeframe="4h",closed_candle_count_4h=500,last_closed_ohlc=(100,104,96,100))
    monkeypatch.setattr(diag,"resolve_futures_symbol",lambda s:state)
    monkeypatch.setattr(diag,"get_cached_sr_snapshot",lambda *a,**k:state)
    monkeypatch.setattr(diag.sys,"argv",["diag","--symbol","BTCUSDT.P","--details"])
    assert diag.main()==0
    text=capsys.readouterr().out
    assert "BTCUSDT.P" in text and "ATR(50)" in text and "pivot_open=" in text
