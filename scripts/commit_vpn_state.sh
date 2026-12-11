#!/usr/bin/env bash
set -euo pipefail
STATE_PATH="data/vpn_state.json"
[[ -f "$STATE_PATH" ]] || { echo "[VPN_STATE] no state file to commit"; exit 0; }
local_copy="$(mktemp)"
cp "$STATE_PATH" "$local_copy"
git config user.name "actions-user"
git config user.email "actions@github.com"
for attempt in 1 2 3; do
  git fetch --prune --no-tags origin main
  git checkout -B main origin/main
  python - "$STATE_PATH" "$local_copy" <<'PY'
import json, sys
from pathlib import Path
path, local_path = map(Path, sys.argv[1:])
def read(p):
    try:
        obj=json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj,dict) else {}
    except (OSError,ValueError):
        return {}
remote, local = read(path), read(local_path)
allowed={"WIREGUARD_CONF","WIREGUARD_CONF1","WIREGUARD_CONF2"}
if remote.get("active_slot") not in allowed: remote={}
if local.get("active_slot") not in allowed: local={}
chosen = local if str(local.get("last_success_at") or "") >= str(remote.get("last_success_at") or "") else remote
state={key:chosen[key] for key in ("active_slot","last_switch_at","last_success_at","switch_count") if key in chosen}
if state:
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(state,indent=2)+"\n",encoding="utf-8")
PY
  git add -f -- "$STATE_PATH"
  if git diff --cached --quiet; then
    echo "[VPN_STATE] no repository change"
    rm -f "$local_copy"
    exit 0
  fi
  git commit -m "Persist WireProxy slot state" || true
  if git push origin HEAD:main; then
    rm -f "$local_copy"
    echo "[VPN_STATE] committed"
    exit 0
  fi
done
rm -f "$local_copy"
echo "[VPN_STATE] unable to push state after retries" >&2
exit 1
