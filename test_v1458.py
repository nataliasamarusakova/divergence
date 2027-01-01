import json
import pytest
from event_engine import bingx as b, reconcile_daily as r, telegram

NOW=1798382518379

@pytest.mark.parametrize("asset,host,accepted",[
    ("VST","open-api-vst",True),("USDT","open-api-vst",True),("USDT","open-api",True),
    ("VST","open-api",False),("VST","open-api-vst.fake",False),
    ("USDC","open-api-vst",False),("","open-api-vst",False),(None,"open-api-vst",False)])
def test_income(tmp_path, monkeypatch, asset, host, accepted):
    monkeypatch.setattr(b,"BASE_URL","https://"+host+".bingx.com")
    monkeypatch.setattr(b,"get_positions",lambda **kw:[])
    monkeypatch.setattr(b,"to_bx_symbol",lambda s:"UNI-USDT")
    monkeypatch.setattr(b,"_request",lambda *a,**kw:dict(code=0,data=[dict(
        tranId="INCOME-FIXTURE-1",symbol="UNI-USDT",incomeType="TRADING_FEE",asset=asset,income="-0.012",time=NOW-1)]))
    (tmp_path/"active_trades.json").write_text("{}")
    (tmp_path/"trades.jsonl").write_text(json.dumps(dict(symbol="UNI",direction="LONG",
        ts=NOW-500,record_type="TRADE_OPEN",event_id="T"))+"\n")
    report=r.run_reconciliation(now_ms=NOW,data_dir=tmp_path,notify=False)
    row=report["checks"]["daily_exchange_income_aggregates"]["symbols_checked"]["UNI-USDT"]
    if accepted:
        assert row["aggregate_net"]==pytest.approx(-.012)
        assert row["reported_assets"]==[asset]
    else:
        assert row["accounting_value"]=="UNKNOWN_NOT_ZERO" and "aggregate_net" not in row
        assert row["response_diagnostics"]["reported_asset"]==(asset or "MISSING")


def test_no_virtual_currency_in_live(monkeypatch):
    monkeypatch.setenv("EXECUTION_MODE","live")
    assert not b.is_settlement_asset("VST")


def test_rotating_notifications(tmp_path,monkeypatch):
    path=tmp_path/"alert.json"
    monkeypatch.setattr(r,"ALERT_REPEAT_SUPPRESSION_SEC",3600)
    def item(sym):
        return dict(symbol=sym,level="WARNING",code="DAILY_INCOME_QUERY_INCOMPLETE",detail="income_asset_unrecognized")
    a,b1,c=map(item,["UNI","XLM","VVV"])
    r._mark_alert_sent([a,b1],path,NOW)
    assert r._due_alerts([b1,c],path,NOW+1,{"XLM","VVV"})==[c]
    assert not r._due_alerts([a],path,NOW+2,{"UNI"})
    assert r._due_alerts([dict(a,detail="timeout")],path,NOW+3,{"UNI"})
    assert r._due_alerts([b1],path,NOW+3600000,{"XLM"})==[b1]
    r._mark_alert_sent([a],path,NOW)
    r._due_alerts([],path,NOW+60000,{"UNI"})
    assert r._due_alerts([a],path,NOW+120000,{"UNI"})==[a]


@pytest.mark.parametrize("precision,price",[(3,4.641),(0,1000.)])
def test_submitted_protection_prices(monkeypatch, precision,price):
    monkeypatch.setattr(b,"get_contract",lambda s:dict(quantityPrecision=0,pricePrecision=precision,tradeMinQuantity=1))
    monkeypatch.setattr(b,"to_bx_symbol",lambda s:"UNI-USDT")
    monkeypatch.setattr(b,"get_open_protection_directional",lambda *a,**kw:dict(status="ok",sl_orders=([dict(orderId="1",type="STOP_MARKET",side="SELL",positionSide="LONG",origQty=4,stopPrice=sent[0])] if sent else []),tp_orders=[]))
    monkeypatch.setattr(b,"_current_close_price",lambda s:price)
    sent=[]
    def create(sym,side,params,*a,**kw):
        sent.append(params["stopPrice"])
        return dict(code=0,data=dict(order=dict(orderId=str(len(sent)))))
    monkeypatch.setattr(b,"_post_protection_order_verified",create)
    levels=[dict(leg="tp1",pnl_pct=3.5,close_fraction=.3),dict(leg="tp2",pnl_pct=6.,close_fraction=.7)]
    p=b.ensure_directional_protection("UNI","LONG",price,4.,7.,levels,trade_id="T")
    assert p["status"]=="PROTECTED"
    assert sent==(["4.316","4.803","4.919"] if precision else ["930","1035","1060"])
    msg=telegram.format_signal(dict(symbol="UNI",direction="LONG"),
        setup=dict(entry_reference=price,invalidation_price=price*.93,risk_pct=7,effective_tp_levels=p["effective_tp_levels"]),
        execution=dict(status="opened_protected",protection=p))
    for value in sent:
        assert ">" + value + "<" in msg
