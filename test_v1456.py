import pytest
import run_once as ro
from event_engine import zone_entries as z
from event_engine.admission import evaluate_entry

T = 125000*z.H4 + 5*z.M15 - 1


def sample(side):
    long = side == "LONG"
    q = 1 if long else -1
    zone = dict(kind="L" if long else "H", center=100-q,
                bottom=99.5-q, top=100.5-q, created_timestamp=T+1-5*z.M15-2*z.H4)
    snap = dict(timeframe="4h",source="binance_usds_m_futures",source_symbol="TESTUSDT",
                latest_closed_timestamp=T+1-5*z.M15-z.H4, active_zones=[zone])
    rows = [dict(open=100.,close=100.,high=100.1,low=99.9,volume=100,
                 close_time=T-(20-i)*z.M15) for i in range(21)]
    rows[-2].update(open=100-q*.3,close=100-q*.4,
                    high=99.9 if long else 100.9,low=99.1 if long else 100.1)
    rows[-1].update(open=100-q*.4,close=100.,high=100.1 if long else 100.45,
                    low=99.55 if long else 99.9,volume=130,taker_flow_valid=True,bar_delta_usdt=q*20)
    return rows,snap


@pytest.mark.parametrize("side",["LONG","SHORT"])
@pytest.mark.parametrize("issue",["ok","stale","new","broken","bad","gap","no_touch","volume",
                                  "no_break","invalid","wrong_kind","far","sweep"])
def test_zone(side,issue):
    rows,s = sample(side)
    zone=s["active_zones"][0]
    if issue=="stale": s["latest_closed_timestamp"]-=z.H4
    if issue=="new": zone["created_timestamp"]=T
    if issue=="broken": zone["broken"]=True
    if issue=="bad": rows[-1]["close"]=float("nan")
    if issue=="gap": rows[-4]["close_time"]-=2
    if issue=="no_touch": rows[-2]=dict(rows[-3],close_time=T-z.M15)
    if issue=="volume": rows[-1]["volume"]=101
    if issue=="no_break": rows[-1]["close"]=rows[-1]["open"]
    if issue=="invalid": rows[-2]["close"]=rows[-2]["low" if side=="LONG" else "high"]=97 if side=="LONG" else 103
    if issue=="wrong_kind":zone["kind"]="H" if side=="LONG" else "L"
    if issue=="far":rows[-1]["close"]=rows[-1]["high" if side=="LONG" else "low"]=103 if side=="LONG" else 97
    if issue=="sweep":rows[-2]["low" if side=="LONG" else "high"]=98 if side=="LONG" else 102
    ev,reason=z.detect("TEST",rows,T,lambda _:s)
    if issue not in ("ok","sweep"):
        assert not ev, reason
        return
    typ=z.LONG if side=="LONG" else z.SHORT
    assert ev["direction"]==side and ev["event_type"]==typ
    origin=ev["event_fact"]["zone_origin"]
    assert not z.validate(typ,side,origin,100,s,T)
    assert z.validate(typ,side,origin,103,s,T)
    assert z.validate(typ,side,origin,100,s,T+z.M15)
    zone["broken"]=True
    assert z.validate(typ,side,origin,100,s,T)


@pytest.mark.parametrize("delta",[None,0,-1,float("nan")])
def test_long_buy_flow(delta):
    rows,s=sample("LONG")
    rows[-1]["bar_delta_usdt"]=delta
    assert z.detect("TEST",rows,T,lambda _:s)[0] is None


@pytest.mark.parametrize("side",["LONG","SHORT"])
@pytest.mark.parametrize("invalid_origin",[True,False,"slip"])
def test_zone_execution(monkeypatch,side,invalid_origin):
    rows,s=sample(side)
    calls=[]
    def patch(**kwargs):
        for k,v in kwargs.items():
            monkeypatch.setattr(ro,k,v)
    patch(to_bx_symbol=lambda s:"TEST-USDT",ZONE_ENTRIES_ENABLED=True,EXECUTION_MODE="vst",AJAY_SR_ROOM_ENABLED=True,
          AJAY_SR_ROOM_MODE="enforce",AJAY_SR_REQUIRE_DATA=True,REQUIRE_MULTI_TP=True,
          MARKET_DATA_SOURCE="binance",REQUIRE_TRIGGER=True,SR_4H_DIRECTIONAL_GATE_ENABLED=False,
          _latest_15m_close=lambda:T,_fresh_trigger_rows=lambda *a:rows,
          get_cached_sr_snapshot=lambda symbol:s,emit_event=lambda ev:calls.append("event") or True,
          _current_close_price=lambda symbol:100.,fetch_binance_price=lambda symbol:100.,
          record_action=lambda *a,**kw:None,preflight_market_entry=lambda *a,**kw:dict(status="ok"),
          open_market=lambda *a,**kw:calls.append("entry") or dict(status="opened",order_id="1",order_reference_price=100,leverage=10),
          wait_for_position_fill_directional=lambda **kw:dict(status="found",positionAmt="1",avgPrice=("99.4" if side=="LONG" else "100.6") if invalid_origin=="slip" else "100",entryPrice="100"),
          install_protection=lambda **kw:calls.append(kw["tp_levels"]) or dict(status="PROTECTED",
               tp_mode="two_tp",effective_tp_levels=kw["tp_levels"],effective_weighted_rr=.75))
    monkeypatch.setattr(ro.time,"time",lambda:(T+3000)/1000)
    assert ro._zone_enabled()
    seen=set()
    ev=ro._scan_zone_event("TEST",T+3000,seen)
    assert ro._scan_zone_event("TEST",T+3000,seen)==ev and calls==["event"]
    assert ro._scan_zone_event("TEST",T+600000,seen) is None
    setup=dict(event_type=ev["event_type"],zone_origin=ev["event_fact"]["zone_origin"],
               risk_pct=7.,signal_price=100.,trigger=dict(trigger_bar_close_ts=T,trigger_price=100.,
               trigger_delay_min=15.,volume_ratio=1.3))
    assert evaluate_entry(side,setup)["reason"]==("C6_ONLY" if side=="SHORT" else "NOT_APPLICABLE")
    if invalid_origin is True:setup["zone_origin"]["lower"]=80
    patch(emergency_close_position=lambda *a,**kw:calls.append("rollback") or dict(status="closed"),
          _finalize_rollback_protection_cleanup=lambda *a,**kw:dict(status="ok"))
    result=ro.execute_new_position("TEST",side,100.,setup,ev["event_id"])
    if invalid_origin=="slip":
        assert result["entry_failure_status"]=="SR_ROOM_POST_FILL_REJECTED", result
        assert calls==["event","entry","rollback"]
    elif invalid_origin:
        assert result["status"]=="SR_ROOM_REJECTED", result
        assert calls==["event"]
    else:
        assert result["status"]=="opened_protected",result
        assert calls[1]=="entry" and [x["pnl_pct"] for x in calls[2]]==[3.5,6.]


def test_zone_only_vst(monkeypatch):
    monkeypatch.setattr(ro,"EXECUTION_MODE","live")
    monkeypatch.setattr(ro,"ZONE_ENTRIES_ENABLED",True)
    assert not ro._zone_enabled()


@pytest.mark.parametrize("side",["LONG","SHORT"])
def test_continuous_contact_not_new(side):
    bars,s=sample(side)
    bars[-3].update(high=101,low=99)
    assert not z.detect("TEST",bars,T,lambda _:s)[0]


@pytest.mark.parametrize("side,edge,blocked",[
    ("LONG",104.1,True),("LONG",104.3,False),("SHORT",95.9,True),("SHORT",95.7,False)])
def test_tp1_room(side,edge,blocked):
    _,s=sample(side)
    is_long=side=="LONG"
    lo=edge if is_long else edge-.4
    s["active_zones"].append(dict(kind="H" if is_long else "L",bottom=lo,top=lo+.4,center=lo+.2))
    room=ro.evaluate_sr_room(s,entry_price=100,direction=side,risk_pct=7,target_rrs=ro.NORMAL_TP_RR)
    assert room["reject"] is blocked
