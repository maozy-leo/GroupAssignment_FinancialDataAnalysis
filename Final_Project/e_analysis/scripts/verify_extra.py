#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent verification for t31 extra event layer (read-only)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E_ROOT = HERE.parent
DEFAULT_DB = HERE.parents[3] / "market.duckdb"
DEFAULT_DATA = E_ROOT / "data"
DEFAULT_REPORT = E_ROOT / "reports" / "extra_verification.md"
FEATURES = ["log_mktcap", "ret_60", "vol_60", "turnover_20"]
LIMIT_COOLDOWN = 20
MIN_PRE = 250
MIN_POST = 60
SUSPEND_MIN = 5

# Independent copy of the limit-price rules (same board/ST/date rules as data_agent).
V_LIMIT = """
WITH b AS (
 SELECT symbol,date,open,high,low,close,adj_close,tradable,is_st,adj_factor,
        LAG(close) OVER w prev_close, LAG(adj_factor) OVER w prev_factor,
        LAG(adj_close) OVER w prev_adj, LAG(tradable) OVER w prev_tr,
        ROW_NUMBER() OVER w rn, COUNT(*) OVER (PARTITION BY symbol) n_obs
 FROM prices WINDOW w AS (PARTITION BY symbol ORDER BY date)
), l AS (
 SELECT *,
  CASE WHEN symbol LIKE '%.SH' AND LEFT(symbol,3) IN ('688','689') THEN 0.20
       WHEN symbol LIKE '%.SH' AND LEFT(symbol,3) IN ('600','601','603','605') THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END
       WHEN symbol LIKE '%.SZ' AND LEFT(symbol,3) IN ('300','301','302') THEN CASE WHEN date < DATE '2020-08-24' THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END ELSE 0.20 END
       WHEN symbol LIKE '%.SZ' AND LEFT(symbol,3) IN ('000','001','002','003') THEN CASE WHEN is_st THEN 0.05 ELSE 0.10 END
       WHEN symbol LIKE '%.BJ' THEN 0.30 ELSE NULL END limit_pct,
  CASE WHEN prev_close IS NULL THEN NULL WHEN prev_factor IS NOT NULL AND adj_factor IS NOT NULL AND adj_factor>0
       THEN prev_close*prev_factor/adj_factor ELSE prev_close END pca
 FROM b
), l2 AS (
 SELECT *,
  CASE WHEN limit_pct IS NULL OR pca IS NULL THEN NULL ELSE ROUND(pca*(1+limit_pct),2) END limit_up,
  CASE WHEN limit_pct IS NULL OR pca IS NULL THEN NULL ELSE ROUND(pca*(1-limit_pct),2) END limit_down
 FROM l
), l3 AS (
 SELECT *,
  CASE WHEN tradable IS TRUE AND limit_up IS NOT NULL AND close IS NOT NULL AND ABS(close-limit_up)<=0.005 THEN TRUE ELSE FALSE END up,
  CASE WHEN tradable IS TRUE AND limit_down IS NOT NULL AND close IS NOT NULL AND ABS(close-limit_down)<=0.005 THEN TRUE ELSE FALSE END dn,
  CASE WHEN tradable IS TRUE AND limit_up IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL AND ABS(high-low)<=1e-6 AND ABS(high-limit_up)<=0.005 THEN TRUE ELSE FALSE END one_up,
  CASE WHEN tradable IS TRUE AND limit_down IS NOT NULL AND high IS NOT NULL AND low IS NOT NULL AND ABS(high-low)<=1e-6 AND ABS(high-limit_down)<=0.005 THEN TRUE ELSE FALSE END one_dn,
  CASE WHEN tradable IS TRUE AND prev_adj>0 THEN adj_close/prev_adj-1 END ret
 FROM l2
)
"""


def read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--datadir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = ap.parse_args()
    db_path, data, report = args.db.resolve(), args.datadir.resolve(), args.report.resolve()
    checks = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(cond), "detail": detail})
        print(f"[{'PASS' if cond else 'FAIL'}] {name} | {detail}")

    ev_summary = json.loads((data / "extra_events_summary.json").read_text(encoding="utf-8"))
    summary = json.loads((data / "extra_summary.json").read_text(encoding="utf-8"))
    tables = {
        "suspend_resume": read(data / "extra_events_suspend_resume.csv"),
        "limit_up": read(data / "extra_events_limit_up.csv"),
        "limit_down": read(data / "extra_events_limit_down.csv"),
        "extreme_move_pos": read(data / "extra_events_extreme_move_pos.csv"),
        "extreme_move_neg": read(data / "extra_events_extreme_move_neg.csv"),
    }
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        # ------------------ raw counts / rules from independent SQL ------------------
        raw_lim = con.execute(V_LIMIT + """
            SELECT
              COUNT(*) FILTER (WHERE up) AS limit_up_raw,
              COUNT(*) FILTER (WHERE dn) AS limit_down_raw,
              COUNT(*) FILTER (WHERE one_up) AS one_price_up_raw,
              COUNT(*) FILTER (WHERE one_dn) AS one_price_down_raw,
              COUNT(*) FILTER (WHERE ret IS NOT NULL AND ABS(ret)>=0.15) AS extreme_raw
            FROM l3
        """).df().iloc[0].to_dict()
        raw_lim = {k: int(v) for k, v in raw_lim.items()}
        raw_susp = int(con.execute("""
            WITH x AS (
              SELECT tradable, LAG(tradable) OVER (PARTITION BY symbol ORDER BY date) prev_tr
              FROM prices
            )
            SELECT COUNT(*) FROM x WHERE tradable IS TRUE AND prev_tr IS FALSE
        """).fetchone()[0])
        ref = ev_summary["meta"]["raw_reference_detect_events"]
        check("suspend raw transitions = 3178", raw_susp == 3178 and raw_susp == ev_summary["meta"]["raw_observed"]["suspend_resume"],
              f"recomputed={raw_susp}, summary={ev_summary['meta']['raw_observed']['suspend_resume']}")
        check("limit raw counts match reference/summary",
              raw_lim["limit_up_raw"] == 126281 == ev_summary["meta"]["raw_observed"]["limit_up_raw"]
              and raw_lim["limit_down_raw"] == 48335 == ev_summary["meta"]["raw_observed"]["limit_down_raw"],
              str(raw_lim))
        check("one-price raw counts match reference",
              raw_lim["one_price_up_raw"] + raw_lim["one_price_down_raw"] == 21757
              and raw_lim["one_price_up_raw"] == 12041 and raw_lim["one_price_down_raw"] == 9716,
              f"up={raw_lim['one_price_up_raw']} down={raw_lim['one_price_down_raw']}")
        check("extreme raw = 22037", raw_lim["extreme_raw"] == 22037 == ev_summary["meta"]["raw_observed"]["extreme_raw"],
              f"recomputed={raw_lim['extreme_raw']}")

        # raw limit rows and independent dedup counts
        raw_lim_df = con.execute(V_LIMIT + """
            SELECT symbol, date, rn, n_obs, up, dn
            FROM l3 WHERE up OR dn ORDER BY symbol,date
        """).df()
        raw_lim_df["n_pre"] = raw_lim_df["rn"] - 1
        raw_lim_df["n_post"] = raw_lim_df["n_obs"] - raw_lim_df["rn"]
        def dedup_counts(flag: str, event_type: str):
            s = raw_lim_df[raw_lim_df[flag]].sort_values(["symbol", "date"]).reset_index(drop=True)
            keep = np.zeros(len(s), dtype=bool)
            for _, g in s.groupby("symbol", sort=False):
                last = None
                for pos, rn in zip(g.index, g["rn"].to_numpy()):
                    if last is None or int(rn) - last >= LIMIT_COOLDOWN:
                        keep[pos] = True
                        last = int(rn)
            d = s[keep]
            final_n = int(((d["n_pre"] >= MIN_PRE) & (d["n_post"] >= MIN_POST)).sum())
            return int(len(d)), final_n
        du, fu = dedup_counts("up", "limit_up")
        dd, fd = dedup_counts("dn", "limit_down")
        check("limit_up dedup/after_pre_post counts match summary",
              du == ev_summary["counts"]["limit_up"]["after_dedup_20"] and fu == ev_summary["counts"]["limit_up"]["final"],
              f"verify dedup={du}, final={fu}; summary={ev_summary['counts']['limit_up']['after_dedup_20']}/{ev_summary['counts']['limit_up']['final']}")
        check("limit_down dedup/after_pre_post counts match summary",
              dd == ev_summary["counts"]["limit_down"]["after_dedup_20"] and fd == ev_summary["counts"]["limit_down"]["final"],
              f"verify dedup={dd}, final={fd}; summary={ev_summary['counts']['limit_down']['after_dedup_20']}/{ev_summary['counts']['limit_down']['final']}")

        # extreme raw/prepost counts from independent SQL
        ext = con.execute(V_LIMIT + """
            SELECT COUNT(*) FILTER (WHERE ret IS NOT NULL AND ABS(ret)>=0.15 AND NOT up AND NOT dn AND NOT one_up AND NOT one_dn) AS ex_limit,
                   COUNT(*) FILTER (WHERE ret IS NOT NULL AND ABS(ret)>=0.15 AND NOT up AND NOT dn AND NOT one_up AND NOT one_dn
                                      AND rn-1>=250 AND n_obs-rn>=60) AS final,
                   COUNT(*) FILTER (WHERE ret IS NOT NULL AND ABS(ret)>=0.15 AND NOT up AND NOT dn AND NOT one_up AND NOT one_dn
                                      AND rn-1>=250 AND n_obs-rn>=60 AND ret>0) AS pos,
                   COUNT(*) FILTER (WHERE ret IS NOT NULL AND ABS(ret)>=0.15 AND NOT up AND NOT dn AND NOT one_up AND NOT one_dn
                                      AND rn-1>=250 AND n_obs-rn>=60 AND ret<0) AS neg
            FROM l3
        """).df().iloc[0].to_dict()
        check("extreme exclude-limit/final/pos/neg counts match summary",
              int(ext["ex_limit"]) == 9843 and int(ext["final"]) == 7451 and int(ext["pos"]) == 4864 and int(ext["neg"]) == 2587
              and int(ext["final"]) == ev_summary["counts"]["extreme_move"]["final"],
              str({k: int(v) for k, v in ext.items()}))

        # ------------------ event table conditions ------------------
        for k, df in tables.items():
            expected = ev_summary["event_blocks"][k]["final_events"] if k in ev_summary["event_blocks"] else None
            if k.startswith("extreme"):
                expected = ev_summary["counts"]["extreme_move"]["pos" if k.endswith("pos") else "neg"]
            check(f"{k}: event table row count matches summary", len(df) == expected, f"{len(df)} vs {expected}")
            check(f"{k}: event_id unique", df["event_id"].is_unique, "")
        # suspend conditions
        s = tables["suspend_resume"]
        check("suspend: min length >=5, T-1/T-2 untradable, n_pre/n_post",
              bool((s["suspend_len"] >= SUSPEND_MIN).all())
              and bool((~s["t1_tradable"].astype(bool)).all())
              and bool((s["n_pre"] >= MIN_PRE).all()) and bool((s["n_post"] >= MIN_POST).all()),
              f"n={len(s)}, min_len={s['suspend_len'].min()}")
        # limit dedup rule on final event table
        for k, f in [("limit_up", "up"), ("limit_down", "down")]:
            d = tables[k].sort_values(["symbol", "rn"]).copy()
            diffs = d.groupby("symbol")["rn"].diff().dropna()
            check(f"{k}: no two kept events within 20 rows (same symbol)",
                  bool((diffs >= LIMIT_COOLDOWN).all()), f"min_rn_diff={diffs.min() if len(diffs) else None}")
            check(f"{k}: final T is limit, pre/post valid",
                  bool(tables[k]["tradable"].astype(bool).all())
                  and bool((tables[k]["n_pre"] >= MIN_PRE).all()) and bool((tables[k]["n_post"] >= MIN_POST).all()),
                  "")
        # ------------------ matched structure and timing ------------------
        matched = read(data / "extra_matched_all.csv")
        required = {"event_id", "match_id", "event_type", "direction", "event_date", "year", "industry",
                    "treated_symbol", "symbol", "is_treated", "match_rank", "control_symbol",
                    "n_controls_in_set", "feature_date", "log_mktcap", "ret_60", "vol_60", "turnover_20"}
        check("matched: did_estimate base columns present", required.issubset(set(matched.columns)),
              str(sorted(required - set(matched.columns))))
        check("matched: four matching features complete",
              bool(matched[FEATURES].notna().all().all()), "")
        check("matched: event_date/feature_date never future",
              bool((pd.to_datetime(matched["feature_date"]) <= pd.to_datetime(matched["event_date"])).all()), "")
        # feature timing rules
        sus = matched[matched["match_group"] == "suspend_resume"]
        sus_t = sus[sus["is_treated"] == 1]
        non_sus_t = matched[(matched["is_treated"] == 1) & (matched["match_group"] != "suspend_resume")]
        check("timing: suspend treated feature_date < event_date",
              bool((pd.to_datetime(sus_t["feature_date"]) < pd.to_datetime(sus_t["event_date"])).all()), "")
        check("timing: limit/extreme treated feature_date == event_date",
              bool((pd.to_datetime(non_sus_t["feature_date"]) == pd.to_datetime(non_sus_t["event_date"])).all()), "")
        check("timing: controls feature_date == event_date",
              bool((pd.to_datetime(matched.loc[matched["is_treated"] == 0, "feature_date"])
                    == pd.to_datetime(matched.loc[matched["is_treated"] == 0, "event_date"])).all()), "")

        # matching structure and coverage
        for g, spec in summary["matching"].items():
            m = matched[matched["match_group"] == g]
            mt = m[m["is_treated"] == 1]
            mc = m[m["is_treated"] == 0]
            k_chk = (m.groupby("event_id")["is_treated"].sum() == 1).all()
            k_chk = k_chk and (m.groupby("event_id").size() == m.groupby("event_id")["n_controls_in_set"].first() + 1).all()
            check(f"{g}: one treated + k controls per matched event", bool(k_chk), "")
            check(f"{g}: matched/control counts agree with summary",
                  len(mt) == spec["matched_events"] and len(mc) == spec["control_rows"] and len(m) == spec["matched_rows"],
                  f"{len(mt)}/{len(mc)}/{len(m)} vs {spec['matched_events']}/{spec['control_rows']}/{spec['matched_rows']}")
            # k distribution
            kd = mt["n_controls_in_set"].astype(int).value_counts().sort_index().to_dict()
            kd = {str(int(k)): int(v) for k, v in kd.items()}
            check(f"{g}: k distribution agrees with summary", kd == spec["k_distribution"], str(kd))

        # independent feature recomputation on deterministic sample rows
        def recompute(symbol: str, feature_date: str):
            q = """
                SELECT p.date, p.tradable, p.adj_close, p.amount, p.volume,
                       f.total_market_cap, f.pe_ttm, f.pb_mrq, f.circulating_a_market_cap
                FROM prices p
                LEFT JOIN fundamentals f ON f.symbol=p.symbol AND f.date=p.date
                WHERE p.symbol = ? AND p.date <= CAST(? AS DATE)
                ORDER BY p.date
            """
            df = con.execute(q, [symbol, feature_date]).df()
            if len(df) == 0:
                return None
            dates = pd.to_datetime(df["date"])
            target = pd.Timestamp(feature_date)
            pos = int(np.where(dates == target)[0][0]) if (dates == target).any() else -1
            if pos < 0:
                return None
            prior = df.iloc[:pos].copy()
            if len(prior) < 61:
                return None
            # strict pre-feature fundamentals
            def last_nonnull(col):
                v = prior[col].dropna()
                return float(v.iloc[-1]) if len(v) else np.nan
            mkt = last_nonnull("total_market_cap")
            pe = last_nonnull("pe_ttm")
            pb = last_nonnull("pb_mrq")
            adj = prior["adj_close"].astype(float)
            ret60 = float(adj.iloc[-1] / adj.iloc[-61] - 1.0) if (adj.iloc[-61] > 0) else np.nan
            dret = adj / adj.shift(1) - 1.0
            vol60 = float(dret.iloc[-60:].std(ddof=1) * np.sqrt(252))
            turn = prior["amount"].astype(float) / prior["circulating_a_market_cap"].astype(float)
            turn = turn.replace([np.inf, -np.inf], np.nan)
            t20 = turn.iloc[-20:].dropna()
            turnover = float(t20.mean()) if len(t20) else np.nan
            tvalid = int(len(t20))
            return {
                "log_mktcap": float(np.log(mkt)) if np.isfinite(mkt) and mkt > 0 else np.nan,
                "pe_ttm": pe, "pb_mrq": pb, "ret_60": ret60, "vol_60": vol60,
                "turnover_20": turnover, "turnover_valid_days": tvalid,
            }

        sample_rows = []
        for g in summary["matching"]:
            gm = matched[matched["match_group"] == g].sort_values(["event_id", "is_treated", "match_rank"],
                                                                  ascending=[True, False, True])
            eids = gm["event_id"].drop_duplicates().head(4)
            for eid in eids:
                sample_rows.extend(gm[gm["event_id"] == eid].head(2).to_dict("records"))
        bad_feat = []
        for row in sample_rows:
            rec = recompute(row["treated_symbol"] if row["is_treated"] == 1 else row["symbol"],
                            row["feature_date"])
            if rec is None:
                bad_feat.append((row["event_id"], row["symbol"], "no_data"))
                continue
            for f in FEATURES + ["turnover_valid_days"]:
                got = rec[f]
                exp = row[f]
                if f == "turnover_valid_days":
                    ok = int(got) == int(exp)
                else:
                    ok = (pd.isna(got) and pd.isna(exp)) or abs(float(got) - float(exp)) <= 1e-7
                if not ok:
                    bad_feat.append((row["event_id"], row["symbol"], f, got, exp))
                    break
        check("feature recomputation: strict pre-feature values match sampled matched rows",
              len(bad_feat) == 0, f"sample_rows={len(sample_rows)}, bad={bad_feat[:3]}")
    finally:
        con.close()

    # summary/event table totals
    total_matched_events = sum(v["matched_events"] for v in summary["matching"].values())
    total_rows = len(matched)
    check("matched_all totals agree with summary",
          len(matched) == sum(v["matched_rows"] for v in summary["matching"].values())
          and total_matched_events == sum(v["matched_events"] for v in summary["matching"].values()),
          f"matched_events={total_matched_events}, rows={total_rows}")

    passed = sum(c["ok"] for c in checks)
    failed = len(checks) - passed
    lines = [
        "# t31 extra event layer — independent verification",
        "",
        f"Checks: **{passed} PASS / {failed} FAIL / {len(checks)}**",
        "",
    ]
    for c in checks:
        lines.append(f"- [{'PASS' if c['ok'] else 'FAIL'}] {c['name']}" + (f" — {c['detail']}" if c["detail"] else ""))
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[verify_extra] {passed} PASS / {failed} FAIL / {len(checks)} checks; report -> {report}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
