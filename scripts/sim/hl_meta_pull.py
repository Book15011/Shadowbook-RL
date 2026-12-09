"""Pillar 3 metadata pull from the public Hyperliquid info API (approved by the user 2026-12-09).

Metadata only (account roles, vault details, sub-account lists, TWAP intent records); no market data.
Address list, ordered by BTC two-sided volume over Apr-Aug 2026:
  union of the top addresses covering 95% of two-sided BTC volume and the top taker addresses (crossed,
  non-liquidation) covering 90% of taker BTC volume.
Phases (all resumable; finished items are skipped on restart):
  1. userRole for each address (weight 60). Vaults: vaultDetails (weight 20, portfolio/followers dropped).
  2. subAccounts for every master found in phase 1 (weight 20): maps that master's other sub-accounts too.
  3. twapHistory for every address with a BTC TWAP fill in Apr-Aug (weight 20 + about 1 per 20 records).
Rate limit: the documented 1200 weight per minute per IP; this script keeps a rolling budget of BUDGET per 60 s.
Outputs (gitignored data dir): roles.jsonl, vaults.jsonl, subaccounts.jsonl, twap/<address>.json, progress.log.
usage: hl_meta_pull.py <hl_btc_dir> <out_dir> [limit_addresses] [limit_twap_users]
"""
import collections
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

import duckdb

URL = "https://api.hyperliquid.xyz/info"
BUDGET = 1000
_hist = collections.deque()


def spend(w):
    while True:
        now = time.time()
        while _hist and now - _hist[0][0] > 60:
            _hist.popleft()
        if sum(x[1] for x in _hist) + w <= BUDGET:
            _hist.append((now, w))
            return
        time.sleep(1.0)


def info(body, weight):
    for k in range(12):
        spend(weight)
        try:
            req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(300, 30 * (k + 1)))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(min(300, 30 * (k + 1)))
    raise RuntimeError(f"gave up on {body.get('type')}")


def done_set(path, key):
    s = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                s.add(json.loads(line)[key])
    return s


def log(out, msg):
    with open(out / "progress.log", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def main(hl_dir, out_dir, lim_a=None, lim_t=None):
    out = pathlib.Path(out_dir)
    (out / "twap").mkdir(parents=True, exist_ok=True)
    F = f"{hl_dir}/fills/*.parquet"
    con = duckdb.connect()
    addrs = [r[0] for r in con.execute(f"""
        WITH a AS (SELECT address, sum(size::DOUBLE) v,
                          sum(CASE WHEN crossed AND NOT is_liquidation THEN size::DOUBLE ELSE 0 END) tv
                   FROM read_parquet('{F}') GROUP BY 1),
        s AS (SELECT address, v,
                     sum(v) OVER (ORDER BY v DESC, address ROWS UNBOUNDED PRECEDING) / sum(v) OVER () cs,
                     sum(tv) OVER (ORDER BY tv DESC, address ROWS UNBOUNDED PRECEDING) / sum(tv) OVER () ct,
                     tv FROM a)
        SELECT address FROM s WHERE (cs - v / (SELECT sum(v) FROM a)) < 0.95
                                 OR (tv > 0 AND (ct - tv / (SELECT sum(tv) FROM a)) < 0.90)
        ORDER BY v DESC, address""").fetchall()]
    twap_users = [r[0] for r in con.execute(f"""
        SELECT address FROM read_parquet('{F}') WHERE twap_id IS NOT NULL AND twap_id > 0
        GROUP BY 1 ORDER BY count(DISTINCT twap_id) DESC, address""").fetchall()]
    if lim_a is not None:
        addrs, twap_users = addrs[:int(lim_a)], twap_users[:int(lim_t)]
    log(out, f"start: {len(addrs)} addresses, {len(twap_users)} TWAP users")

    # phase 1
    roles_p, vaults_p = out / "roles.jsonl", out / "vaults.jsonl"
    done = done_set(roles_p, "address")
    for i, a in enumerate(addrs):
        if a in done:
            continue
        r = info({"type": "userRole", "user": a}, 60)
        with open(roles_p, "a") as f:
            f.write(json.dumps({"address": a, "rank": i, "role": r}) + "\n")
        if isinstance(r, dict) and r.get("role") == "vault":
            v = info({"type": "vaultDetails", "vaultAddress": a}, 20)
            if isinstance(v, dict):
                v = {k: x for k, x in v.items() if k not in ("portfolio", "followers")}
            with open(vaults_p, "a") as f:
                f.write(json.dumps({"address": a, "details": v}) + "\n")
        if i % 200 == 0:
            log(out, f"phase1 {i}/{len(addrs)}")
    log(out, "phase1 done")

    # phase 2
    masters = set()
    for line in roles_p.read_text().splitlines():
        r = json.loads(line)["role"]
        if isinstance(r, dict) and r.get("role") == "subAccount":
            masters.add(r["data"]["master"])
    subs_p = out / "subaccounts.jsonl"
    done = done_set(subs_p, "master")
    for m in sorted(masters - done):
        s = info({"type": "subAccounts", "user": m}, 20)
        slim = [{"name": x.get("name"), "subAccountUser": x.get("subAccountUser"), "master": x.get("master")}
                for x in (s or [])]
        with open(subs_p, "a") as f:
            f.write(json.dumps({"master": m, "subs": slim}) + "\n")
    log(out, f"phase2 done: {len(masters)} masters")

    # phase 3
    for i, a in enumerate(twap_users):
        p = out / "twap" / f"{a}.json"
        if p.exists():
            continue
        h = info({"type": "twapHistory", "user": a}, 20)
        spend(len(h or []) // 20)
        p.write_text(json.dumps(h))
        if i % 100 == 0:
            log(out, f"phase3 {i}/{len(twap_users)}")
    log(out, "phase3 done")
    print("DONE")


if __name__ == "__main__":
    main(*sys.argv[1:5])
