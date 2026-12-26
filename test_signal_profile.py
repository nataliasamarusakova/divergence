import pytest
from event_engine.admission import evaluate_entry
from event_engine.signal_classifier import classify_signal, prioritize_vst


@pytest.mark.parametrize("side,kind,ls,delay,expected", [
    ("LONG","CRT_BULLISH",2,15,"LONG_STANDARD"),
    ("SHORT","DONCHIAN_RETEST_BREAKOUT",2,15,"SHORT_STANDARD"),
    ("SHORT","CRT_BEARISH",1.58,15,"DERIVATIVES_REVERSAL_SHORT"),
    ("SHORT","CRT_BEARISH",1.5801,15,"CROWD_EXHAUSTION_SHORT"),
    ("SHORT","CRT_BEARISH",2.5,15,"CROWD_EXHAUSTION_SHORT"),
    ("SHORT","CRT_BEARISH",2,30,"DERIVATIVES_REVERSAL_SHORT"),
    ("SHORT","CRT_BEARISH",2.5,30,"REJECTED"),
    ("SHORT","CRT_BEARISH",float("inf"),15,"DERIVATIVES_REVERSAL_SHORT"),
    ("SHORT","CRT_BEARISH",None,15,"DERIVATIVES_REVERSAL_SHORT"),
    ("BAD","CRT_BEARISH",2,15,"REJECTED")])
def test_profile(side,kind,ls,delay,expected):
    ctx=dict(ls_accounts=ls,oi_chg4h_pct=1,price_chg24=3)
    setup=dict(event_type=kind,entry_context=ctx,trigger=dict(trigger_delay_min=delay,volume_ratio=1.9175))
    a=evaluate_entry(side,setup)
    p=classify_signal(side,ctx,a,100)
    assert p["signal_class"]==expected
    assert p["price_oi_up"] and p["funding_window"] is None
    assert a["allowed"]==(expected!="REJECTED")
    assert a==evaluate_entry(side,dict(setup,signal_profile=p))


@pytest.mark.parametrize("mode",["live","vst","off"])
def test_order(mode):
    rows=[dict(i=i,direction="LONG" if i==2 else "SHORT",
               setup=dict(trigger=dict(trigger_bar_close_ts=200 if i==0 else 100),
                          signal_profile=dict(crowd_exhaustion=i in (3,5)))) for i in range(6)]
    prioritize_vst(rows,mode)
    assert [r["i"] for r in rows]==([0,3,2,5,1,4] if mode=="vst" else list(range(6)))


@pytest.mark.parametrize("prev,nxt,w",[(1,10000000,True),(1,0,None),(None,None,None),(1,9000000,False)])
def test_schedule(prev,nxt,w):
    now=3600001 if nxt==10000000 else 4000000
    p=classify_signal("LONG",dict(previous_funding_time_ms=prev,next_funding_time_ms=nxt),
                      dict(allowed=True),now)
    assert p["funding_window"] is w and p["price_oi_up"] is None
