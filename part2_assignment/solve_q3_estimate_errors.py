#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET_SECTOR = "IT서비스"
EXCLUDE_PREFERRED = True
PRICE_DIR = Path("/home/s202423331/parquet")
FIN_DIR = Path("/home/s202423331/fin_parquet")
OUT_DIR = Path("/home/s202423331/output_part2")
OUT_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams["axes.unicode_minus"] = False

def corr_p(x, y, rank=False):
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(d)
    if n < 3:
        return np.nan, np.nan
    xv = d["x"].rank().to_numpy(float) if rank else d["x"].to_numpy(float)
    yv = d["y"].rank().to_numpy(float) if rank else d["y"].to_numpy(float)
    r = float(np.corrcoef(xv, yv)[0, 1])
    if abs(r) >= 1.0:
        return r, 0.0
    t = r * math.sqrt((n - 2) / (1.0 - r * r))
    df = n - 2
    z = abs(t) * math.sqrt((df - 2 / 3) / (df - 1 / 6)) if df > 2 else abs(t)
    return r, float(min(max(math.erfc(z / math.sqrt(2)), 0.0), 1.0))

def welch_t(s1, s2):
    a = pd.to_numeric(s1, errors="coerce").dropna().to_numpy(float)
    b = pd.to_numeric(s2, errors="coerce").dropna().to_numpy(float)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    v1, v2 = np.var(a, ddof=1), np.var(b, ddof=1)
    se = math.sqrt(v1 / len(a) + v2 / len(b))
    if se == 0:
        return np.nan, np.nan
    t = (np.mean(a) - np.mean(b)) / se
    df = ((v1 / len(a) + v2 / len(b)) ** 2) / (((v1 / len(a)) ** 2) / (len(a) - 1) + ((v2 / len(b)) ** 2) / (len(b) - 1))
    z = abs(t) * math.sqrt((df - 2 / 3) / (df - 1 / 6)) if df > 2 else abs(t)
    return float(t), float(min(max(math.erfc(z / math.sqrt(2)), 0.0), 1.0))

def load_sector_data():
    p_files = sorted(PRICE_DIR.glob("*.parquet"))
    p_cols_all = pd.read_parquet(p_files[0]).columns.tolist()
    pbr_col = next((c for c in p_cols_all if c.lower() == "pbr"), None)
    use_cols = [c for c in ["date", "code", "name", "sector", "close", "mktcap_100mn"] if c in p_cols_all] + ([pbr_col] if pbr_col else [])
    px = pd.concat([pd.read_parquet(f, columns=use_cols) for f in p_files], ignore_index=True)
    px["date"] = pd.to_datetime(px["date"])
    px["code"] = px["code"].astype(str).str.strip()
    px["close"] = pd.to_numeric(px["close"], errors="coerce")
    if "mktcap_100mn" in px.columns:
        px["mktcap_100mn"] = pd.to_numeric(px["mktcap_100mn"], errors="coerce")
    if pbr_col:
        px["pbr_price"] = pd.to_numeric(px[pbr_col], errors="coerce")
    px = px.dropna(subset=["close"]).query("close > 0").sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
    mmdd = px["date"].dt.month * 100 + px["date"].dt.day
    px = px[~((px["close"] >= 1010000) & (px["close"] <= 12312359) & ((px["close"] // 10000) == mmdd))].copy()
    px["ret"] = px.groupby("code")["close"].pct_change()
    px = px[px["ret"].abs().fillna(0) <= 0.35].sort_values(["code", "date"]).reset_index(drop=True)
    px["ret"] = px.groupby("code")["close"].pct_change()
    px.loc[px["ret"].abs() > 0.35, "ret"] = np.nan

    mkt_src = px.dropna(subset=["ret"]).copy()
    mkt_src["w"] = mkt_src["mktcap_100mn"].fillna(0).clip(lower=0) if "mktcap_100mn" in mkt_src.columns else 1.0
    mkt = mkt_src.groupby("date", as_index=False).apply(lambda g: pd.Series({"mkt_ret_vw": np.average(g["ret"], weights=g["w"]) if g["w"].sum() > 0 else g["ret"].mean()}), include_groups=False).sort_values("date")
    mkt["regime"] = np.where(mkt["mkt_ret_vw"] <= mkt["mkt_ret_vw"].quantile(0.05), "Crash", "Normal")

    sec_ret = px.dropna(subset=["sector", "ret"]).groupby(["sector", "date"], as_index=False).agg(sec_ret=("ret", "mean"))
    px = px.merge(sec_ret, on=["sector", "date"], how="left").merge(mkt, on="date", how="left")
    px["abn_ret"] = px["ret"] - px["sec_ret"]

    sec_px = px[px["sector"] == TARGET_SECTOR].copy()
    if EXCLUDE_PREFERRED:
        sec_px = sec_px[sec_px["code"].str.endswith("0")].copy()
    sec_px = sec_px.sort_values(["code", "date"]).reset_index(drop=True)
    sec_px["t_idx"] = sec_px.groupby("code").cumcount()

    codes = set(sec_px["code"].unique())
    fin = pd.concat([pd.read_parquet(f, columns=["date", "code", "name", "period", "metric", "value"]) for f in sorted(FIN_DIR.glob("*.parquet"))], ignore_index=True)
    fin["code"] = fin["code"].astype(str).str.strip()
    fin = fin[fin["code"].isin(codes)].copy()
    fin["date"] = pd.to_datetime(fin["date"])
    fin["m"] = fin["metric"].astype(str).str.strip()
    fin["v"] = pd.to_numeric(fin["value"], errors="coerce")
    best_p = fin.assign(_r=fin["period"].map({"IFRS연결": 0, "IFRS별도": 1}).fillna(9)).sort_values(["code", "_r"]).drop_duplicates("code")[["code", "period"]]
    fin = fin.merge(best_p, on=["code", "period"], how="inner")
    fin["slot"] = fin.groupby(["code", "m", "date"]).cumcount()
    fin["n_slot"] = fin.groupby(["code", "m", "date"])["slot"].transform("count")
    return sec_px, fin

if __name__ == "__main__":
    sec_px, fin = load_sector_data()
    op_w = fin[(fin["m"] == "영업이익") & (fin["n_slot"] == 10)].pivot(index=["code", "date"], columns="slot", values="v").reset_index().sort_values(["code", "date"])
    for k in range(4, 10):
        op_w[f"p{k}"] = op_w.groupby("code")[k].shift(1)
    sh = op_w[4].notna() & op_w["p5"].notna() & np.isclose(op_w[4], op_w["p5"], rtol=1e-6, atol=0.1) & np.isclose(op_w[5], op_w["p6"], rtol=1e-6, atol=0.1) & np.isclose(op_w[6], op_w["p7"], rtol=1e-6, atol=0.1) & (~np.isclose(op_w[4], op_w["p4"], rtol=1e-6, atol=0.1)) & op_w[8].notna() & op_w["p9"].notna()
    ip = (~sh) & op_w[4].notna() & op_w["p4"].notna() & np.isclose(op_w[4], op_w["p4"], rtol=1e-6, atol=0.1) & op_w[8].notna() & op_w["p8"].notna() & (~np.isclose(op_w[8], op_w["p8"], rtol=1e-6, atol=0.1))
    ev = pd.concat([
        op_w[sh][["code", "date", "p9", 8]].rename(columns={"date": "ev_date", "p9": "est", 8: "act"}).assign(tp="shift"),
        op_w[ip][["code", "date", "p8", 8]].rename(columns={"date": "ev_date", "p8": "est", 8: "act"}).assign(tp="inplace"),
    ], ignore_index=True).sort_values(["code", "ev_date"]).drop_duplicates(["code", "ev_date"], keep="first")
    ev = ev.merge(sec_px[["code", "name"]].dropna().drop_duplicates("code", keep="last"), on="code", how="left")
    ev["fe"] = ev["act"] - ev["est"]
    ev["afe"] = ev["fe"].abs()
    ev["fe_pct"] = np.where(ev["est"].abs() >= 10.0, ev["fe"] / ev["est"].abs(), np.nan)
    ev["afe_pct"] = ev["fe_pct"].abs()
    ev["grp"] = np.where(ev["fe"] > 0, "Beat", np.where(ev["fe"] < 0, "Miss", "Exact"))

    print(f"=== [Q3] {TARGET_SECTOR} 추정치 오차 분석 (총 {len(ev)}건) ===")
    rank_df = ev.groupby(["code", "name"], as_index=False).agg(n=("afe", "count"), mean_afe=("afe", "mean"), med_afe_pct=("afe_pct", lambda s: s.median() * 100), miss_pct=("fe", lambda s: (s < 0).mean() * 100)).sort_values("mean_afe", ascending=False)
    print("[1] 종목별 추정 오차 상위 10개")
    print(rank_df.head(10).round(2).to_string(index=False))

    ev_s = ev.sort_values(["code", "ev_date"]).reset_index(drop=True)
    ev_s["prev_ev"] = ev_s.groupby("code")["ev_date"].shift(1)
    hist = op_w[["code", "date", 8, 9]].merge(ev_s[["code", "ev_date", "prev_ev", "tp", "act"]], on="code")
    hist = hist[(hist["date"] < hist["ev_date"]) & ((hist["prev_ev"].isna()) | (hist["date"] >= hist["prev_ev"]))].copy()
    hist["db"] = (hist["ev_date"] - hist["date"]).dt.days
    hist = hist[(hist["db"] >= 1) & (hist["db"] <= 90) & (hist["act"].abs() >= 10.0)].copy()
    hist["trk"] = np.where(hist["tp"] == "shift", hist[9], hist[8])
    hist = hist.dropna(subset=["trk"])
    hist["gap_pct"] = (hist["trk"] - hist["act"]) / hist["act"].abs() * 100
    hist["bin"] = pd.cut(hist["db"], [0, 3, 7, 14, 30, 60, 90], labels=["D-3~1", "D-7~4", "D-14~8", "D-30~15", "D-60~31", "D-90~61"])
    print("\n[2] 발표 전 3개월 추정치 수정 경로")
    print(hist.groupby("bin", observed=False).agg(n=("gap_pct", "count"), med_bias=("gap_pct", "median"), med_abs_err=("gap_pct", lambda s: s.abs().median()), over_est_pct=("gap_pct", lambda s: (s > 0).mean() * 100)).iloc[::-1].round(2).to_string())

    print("\n[3] 빗나간 방향 쏠림")
    print(ev["grp"].value_counts())
