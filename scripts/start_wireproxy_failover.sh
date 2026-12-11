#!/usr/bin/env bash
set -euo pipefail
STATE_PATH="${VPN_STATE_PATH:-data/vpn_state.json}"
VPN_DIR="$(mktemp -d)"
mkdir -p "$(dirname "$STATE_PATH")"
echo "VPN_DIR=$VPN_DIR" >> "${GITHUB_ENV:-/dev/null}"
read_active_slot() {
  python - "$STATE_PATH" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
try: obj = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
except (OSError, ValueError): obj = {}
slot = obj.get("active_slot") if isinstance(obj, dict) else None
print(slot if slot in {"WIREGUARD_CONF", "WIREGUARD_CONF1", "WIREGUARD_CONF2"} else "WIREGUARD_CONF")
PY
}
cleanup_wireproxy() {
  if [[ -f "$VPN_DIR/wireproxy.pid" ]]; then
    pid="$(cat "$VPN_DIR/wireproxy.pid" 2>/dev/null || true)"
    if [[ -n "$pid" ]]; then
      kill "$pid" >/dev/null 2>&1 || true
      for _ in 1 2 3; do kill -0 "$pid" >/dev/null 2>&1 || break; sleep 0.2; done
      kill -9 "$pid" >/dev/null 2>&1 || true
    fi
    rm -f "$VPN_DIR/wireproxy.pid"
  fi
}
old_slot="$(read_active_slot)"
slots=(WIREGUARD_CONF WIREGUARD_CONF1 WIREGUARD_CONF2)
start_index=0
for i in 0 1 2; do [[ "${slots[$i]}" == "$old_slot" ]] && start_index=$i; done
selected_slot=""
for offset in 0 1 2; do
  idx=$(((start_index + offset) % 3))
  slot="${slots[$idx]}"
  config="${!slot:-}"
  if [[ -z "$config" ]]; then echo "[VPN] slot=$slot empty; skipping"; continue; fi
  cleanup_wireproxy
  rm -f "$VPN_DIR/wg.conf" "$VPN_DIR/wireproxy.conf" "$VPN_DIR/country.json"
  printf '%s\n' "$config" > "$VPN_DIR/wg.conf"
  chmod 600 "$VPN_DIR/wg.conf"
  cat > "$VPN_DIR/wireproxy.conf" <<CFG
WGConfig = $VPN_DIR/wg.conf

[http]
BindAddress = 127.0.0.1:18080
CFG
  chmod 600 "$VPN_DIR/wireproxy.conf"
  echo "[VPN] testing slot=$slot"
  if ! timeout 3s "$HOME/.local/bin/wireproxy" --configtest -c "$VPN_DIR/wireproxy.conf" >/dev/null 2>&1; then
    echo "[VPN] slot=$slot configtest failed"; continue
  fi
  "$HOME/.local/bin/wireproxy" -c "$VPN_DIR/wireproxy.conf" >"$VPN_DIR/wireproxy.log" 2>&1 &
  echo $! > "$VPN_DIR/wireproxy.pid"
  ping_ok=false
  for attempt in 1 2 3; do
    code="$(curl -sS --noproxy "" --proxy http://127.0.0.1:18080 --connect-timeout 2 --max-time 5 -o /dev/null -w '%{http_code}' https://fapi.binance.com/fapi/v1/ping 2>/dev/null || true)"
    if [[ "$code" == "200" ]]; then ping_ok=true; break; fi
    sleep 1
  done
  if [[ "$ping_ok" != true ]]; then echo "[VPN] slot=$slot Binance ping failed (HTTP=${code:-unknown})"; cleanup_wireproxy; continue; fi
  country=""
  for endpoint in "https://ipinfo.io/json|country" "https://api.country.is/|country" "https://ifconfig.co/json|country_iso"; do
    url="${endpoint%%|*}"; field="${endpoint##*|}"
    http="$(curl -sS --noproxy "" --proxy http://127.0.0.1:18080 --connect-timeout 2 --max-time 4 -o "$VPN_DIR/country.json" -w '%{http_code}' "$url" 2>/dev/null || true)"
    if [[ "$http" == "200" && -s "$VPN_DIR/country.json" ]]; then
      country="$(python - "$VPN_DIR/country.json" "$field" <<'PY'
import json, sys
try:
    obj=json.load(open(sys.argv[1], encoding="utf-8")); print(str(obj.get(sys.argv[2]) or obj.get("country") or "").upper())
except Exception: print("")
PY
)"
      [[ -n "$country" ]] && break
    fi
    echo "[VPN] country source unavailable: $url (HTTP ${http:-unknown})"
  done
  expected="${VPN_EXPECTED_COUNTRY:-}"
  if [[ -n "$expected" && "$country" != "${expected^^}" ]]; then
    echo "[VPN] slot=$slot country mismatch: expected=$expected actual=${country:-unknown}"; cleanup_wireproxy; continue
  fi
  selected_slot="$slot"
  echo "[VPN] selected slot=$selected_slot country=${country:-not-requested}; Binance ping HTTP 200"
  break
done
if [[ -z "$selected_slot" ]]; then
  cleanup_wireproxy
  echo '[VPN] ERROR: all configured WireGuard slots failed validation' >&2
  cat "$VPN_DIR/wireproxy.log" >&2 2>/dev/null || true
  exit 1
fi
python - "$STATE_PATH" "$old_slot" "$selected_slot" <<'PY'
import json, os, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path
path=Path(sys.argv[1]); old, selected=sys.argv[2], sys.argv[3]
try: prior=json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
except (OSError, ValueError): prior={}
if not isinstance(prior, dict): prior={}
switched=selected != old
if switched or not path.exists():
    now=datetime.now(timezone.utc).isoformat(timespec="seconds")
    state={"active_slot":selected,"last_switch_at":now if switched else prior.get("last_switch_at"),"last_success_at":now,"switch_count":max(0,int(prior.get("switch_count",0) or 0))+(1 if switched else 0)}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",dir=str(path.parent))
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f: json.dump(state,f,indent=2); f.write("\n"); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    print(json.dumps(state,indent=2))
else:
    print(f"[VPN] slot unchanged ({selected}); preserving vpn_state.json timestamps")
PY
echo "BINANCE_VPN_ENABLED=true" >> "${GITHUB_ENV:-/dev/null}"
echo "BINANCE_HTTP_PROXY=http://127.0.0.1:18080" >> "${GITHUB_ENV:-/dev/null}"
if ip link show wg0 >/dev/null 2>&1; then echo 'ERROR: global wg0 interface exists; Binance VPN must remain userspace-only' >&2; cleanup_wireproxy; exit 1; fi
