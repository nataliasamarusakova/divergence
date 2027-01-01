#!/usr/bin/env python3
"""Read-only, explicitly scoped BingX VST order/fill/income evidence export.

No trading or account mutation. An incomplete result remains incomplete;
this is evidence, not attribution of account-wide cashflow to a position.
"""
from __future__ import annotations
import argparse, datetime as dt, json, os, re, sys, tempfile
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
VST="https://open-api-vst.bingx.com"
GET_PATHS={
    "/openApi/swap/v2/quote/contracts",
    "/openApi/swap/v2/trade/order",
    "/openApi/swap/v2/trade/fillHistory",
    "/openApi/swap/v2/user/income",
    "/openApi/swap/v2/user/positions",
    "/openApi/swap/v1/positionSide/dual",
}
SYMBOL=re.compile(r"^[A-Z0-9][A-Z0-9_-]{0,40}-USDT$")
SENSITIVE=re.compile(r"(api.?key|secret.?key|signature|authorization|cookie|token|password)",re.I)

def utc_ms(s):
    v=dt.datetime.fromisoformat(s.replace("Z","+00:00"))
    if v.tzinfo is None:
        raise ValueError("use explicit UTC offset or Z")
    return int(v.timestamp()*1000)

def normalize_symbol(s):
    v=str(s).strip().upper()
    if not SYMBOL.fullmatch(v):
        raise ValueError("use exact exchange contract symbol, e.g. MEME-USDT")
    return v

def sanitize(obj):
    if isinstance(obj,dict):
        return {k:sanitize(v) for k,v in obj.items() if isinstance(k,str) and not SENSITIVE.search(k)}
    if isinstance(obj,list):
        return [sanitize(v) for v in obj]
    return obj

def export_evidence(bx,symbols,lo,hi,orders,max_pages=8):
    if str(bx.BASE_URL).rstrip("/")!=VST:
        raise ValueError("VST origin required; no live access")
    if len(symbols)>64 or not symbols or not 1<=max_pages<=20:
        raise ValueError("scope must contain 1..64 symbols and 1..20 pages")
    if not 0<lo<hi or hi-lo>31*86_400_000:
        raise ValueError("scope must be at most 31 days")
    symbols=tuple(sorted(set(normalize_symbol(s) for s in symbols)))
    if any(normalize_symbol(s) not in symbols or not re.fullmatch(r"[0-9]{1,30}",oid) for s,oid in orders):
        raise ValueError("order identities must be exact and within requested symbols")
    original=bx._request
    def read_only(method,path,*args,**kwargs):
        if str(method).upper()!="GET" or path not in GET_PATHS or str(bx.BASE_URL).rstrip("/")!=VST:
            raise RuntimeError("non-read-only or non-VST operation forbidden")
        return original(method,path,*args,**kwargs)
    out={"source":"BINGX_VST_READ_ONLY","start_ms":lo,"end_ms":hi,
         "scope":list(symbols),"positions":{},"symbols":{},"orders":[],"notes":[
             "Successful transport is not position-level financial attribution.",
             "An empty or incomplete response is not proof of no fills, fees, or funding.",
             "Position snapshot is current, not a reconstruction of historical exposure."]}
    def safe_call(fn,*args,**kwargs):
        try:return sanitize(fn(*args,**kwargs))
        except Exception as e:return {"status":"error","error_type":type(e).__name__}
    with patch.object(bx,"_request",read_only):
        pos=safe_call(bx.get_positions,timeout_sec=10,retryable=False)
        if isinstance(pos,list):
            out["positions"]={"status":"ok","rows":[r for r in pos if isinstance(r,dict) and str(r.get("symbol","")).upper() in symbols]}
        else:out["positions"]=pos
        for sym in symbols:
            pages=[];complete=False
            for page in range(1,max_pages+1):
                ans=safe_call(bx.get_fill_history,sym,lo,hi,page_index=page,page_size=1000,currency="VST",timeout_sec=10)
                if not isinstance(ans,dict):
                    pages.append({"status":"error","error":"unexpected_response"});break
                # Avoid attaching another contract's fills if a gateway ignores the filter.
                rows=ans.get("fills")
                if isinstance(rows,list):
                    invalid=sum(not isinstance(r,dict) or str(r.get("symbol","")).upper()!=sym for r in rows)
                    if invalid:
                        ans=dict(ans, fills=[r for r in rows if isinstance(r,dict) and str(r.get("symbol","")).upper()==sym],
                                 status="error",error="fill_symbol_missing_or_mismatch",rejected_rows=invalid)
                pages.append(ans)
                if ans.get("status")!="ok" or not isinstance(ans.get("fills"),list):break
                if ans.get("has_more") is False:
                    complete=True;break
                if ans.get("has_more") is not True:break
            inc=safe_call(bx.get_income_history,sym,lo,hi,timeout_sec=10,max_range_requests=16)
            if isinstance(inc,dict) and isinstance(inc.get("records"),list):
                rows=inc["records"];bad=sum(not isinstance(r,dict) or str(r.get("symbol","")).upper()!=sym for r in rows)
                if bad:inc=dict(inc,records=[r for r in rows if isinstance(r,dict) and str(r.get("symbol","")).upper()==sym],
                                status="error",complete=False,error="income_symbol_missing_or_mismatch",rejected_rows=bad)
            out["symbols"][sym]={"fill_pages":pages,"fill_pagination_complete":complete,"income":inc}
        for sym,oid in orders:
            out["orders"].append({"symbol":sym,"order_id":oid,"response":safe_call(bx.get_order,sym,oid,timeout_sec=10)})
    return out

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbols",required=True,help="comma-separated exact VST exchange symbols")
    p.add_argument("--start",required=True,help="UTC ISO timestamp")
    p.add_argument("--end",required=True,help="UTC ISO timestamp")
    p.add_argument("--orders",default="",help="optional SYMBOL:ORDER_ID pairs, comma separated")
    p.add_argument("--output",default="audit-vst-evidence.json")
    p.add_argument("--max-pages",type=int,default=8)
    a=p.parse_args(argv)
    syms=[normalize_symbol(s) for s in a.symbols.split(",")]
    ids=[]
    for part in filter(None,a.orders.split(",")):
        sym,sep,oid=part.strip().partition(":")
        if not sep or not re.fullmatch(r"[0-9]{1,30}",oid):
            raise ValueError("orders must use SYMBOL:ORDER_ID")
        ids.append((normalize_symbol(sym),oid))
    lo,hi=utc_ms(a.start),utc_ms(a.end)
    if not 0<lo<hi or hi-lo>31*86_400_000 or not 1<=len(syms)<=64 or not 1<=a.max_pages<=20 or any(s not in syms for s,_ in ids):
        raise ValueError("invalid scope")
    if hi>int(dt.datetime.now(dt.timezone.utc).timestamp()*1000)+60_000:
        raise ValueError("end must not be in the future")
    if os.getenv("BINGX_ENV","vst").lower()!="vst" or os.getenv("BINGX_BASE_URL",VST).rstrip("/")!=VST:
        raise ValueError("VST only")
    if not os.getenv("BINGX_API_KEY") or not os.getenv("BINGX_SECRET_KEY"):
        raise ValueError("VST read-only credentials missing")
    # Adapter runtime caches in isolated temp directory, never repository data.
    with tempfile.TemporaryDirectory(prefix="vst-audit-") as tmp:
        os.environ["DIVERGENCE_DATA_DIR"]=tmp
        os.environ["BINGX_BASE_URL"]=VST
        os.environ["EXECUTION_ENABLED"]="false"
        from event_engine import bingx
        if str(bingx.DATA_DIR)!=tmp:
            raise RuntimeError("audit must run in a fresh process with isolated data")
        evidence=export_evidence(bingx,syms,lo,hi,ids,a.max_pages)
        Path(a.output).write_text(json.dumps(evidence,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("VST READ-ONLY evidence written; check scope/completeness in JSON")
    return 0
if __name__=="__main__":
    raise SystemExit(main())
