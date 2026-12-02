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
    c_min, c_max = sec_px["date"].min() + pd.Timedelta(days=30), sec_px["date"].max() - pd.Timedelta(days=30)
    s_px = sec_px[sec_px["date"] <= c_min].sort_values(["code", "date"]).drop_duplicates("code", keep="first").rename(columns={"close": "s_close", "pbr_price": "s_pbr_p"})
    e_px = sec_px[sec_px["date"] >= c_max].sort_values(["code", "date"]).drop_duplicates("code", keep="last").rename(columns={"close": "e_close", "pbr_price": "e_pbr_p"})

    pbr_m = next((x for x in fin["m"].unique() if "PBR" in x.upper()), None)
    roe_m = next((x for x in fin["m"].unique() if "ROE" in x.upper()), None)
    fin_l = fin[((fin["n_slot"] == 10) & (fin["slot"] == 8)) | ((fin["n_slot"] < 10) & (fin["slot"] == fin["n_slot"] - 1))]

    def pt(m_name, cut, col, first=True):
        if not m_name:
            return pd.DataFrame(columns=["code", col])
        sub = fin_l[fin_l["m"] == m_name].dropna(subset=["v"])
        sub = sub[sub["date"] <= cut].sort_values(["code", "date"]).drop_duplicates("code", keep="first") if first else sub[sub["date"] >= cut].sort_values(["code", "date"]).drop_duplicates("code", keep="last")
        return sub[["code", "v"]].rename(columns={"v": col})

    df = s_px[["code", "name", "s_close"] + (["s_pbr_p"] if "s_pbr_p" in s_px.columns else [])].merge(e_px[["code", "e_close"] + (["e_pbr_p"] if "e_pbr_p" in e_px.columns else [])], on="code")
    df["ret_25y"] = (df["e_close"] / df["s_close"] - 1.0) * 100.0
    df = df.merge(pt(pbr_m, c_min, "p_s", True), on="code", how="left").merge(pt(pbr_m, c_max, "p_e", False), on="code", how="left").merge(pt(roe_m, c_min, "r_s", True), on="code", how="left")
    df["pbr0"] = df["s_pbr_p"].fillna(df["p_s"]) if "s_pbr_p" in df.columns else df["p_s"]
    df["pbr1"] = df["e_pbr_p"].fillna(df["p_e"]) if "e_pbr_p" in df.columns else df["p_e"]

    vp = df[(df["pbr0"] > 0) & (df["pbr0"] <= 50)].copy()
    lp = vp[vp["pbr0"] < 1.0].copy()
    print(f"=== [Q5] {TARGET_SECTOR} 저PBR(<1.0) 2년 반 뒤 성과 ===")
    print(f"1) 저PBR 종목 수 및 비중: {len(lp)}/{len(vp)}개 ({len(lp)/max(len(vp),1)*100:.1f}%) | 평균 수익률 {lp['ret_25y'].mean():+.2f}% (중앙값 {lp['ret_25y'].median():+.2f}%)")

    lr = lp.dropna(subset=["r_s"]).copy()
    if len(lr) > 0:
        lr["rg"] = np.where(lr["r_s"] > 0, "ROE > 0", "ROE <= 0")
        t_r, p_r = welch_t(lr[lr["r_s"] > 0]["ret_25y"], lr[lr["r_s"] <= 0]["ret_25y"])
        print("\n2) 저PBR 내 ROE > 0 vs ROE <= 0 이후 수익률")
        print(lr.groupby("rg", as_index=False).agg(n=("code", "count"), start_pbr=("pbr0", "mean"), start_roe=("r_s", "mean"), mean_ret=("ret_25y", "mean"), med_ret=("ret_25y", "median")).round(2).to_string(index=False))
        print(f"Welch t={t_r:.2f}, p={p_r:.4f}")

    le = lp[(lp["pbr1"] > 0) & (lp["pbr1"] <= 50)].copy()
    if len(le) > 0:
        le["st"] = np.where(le["pbr1"] >= 1.0, "Resolved (End PBR >= 1.0)", "Remained Low (End PBR < 1.0)")
        print("\n3) 저PBR 해소 종목 vs 잔류 종목")
        print(le.groupby("st", as_index=False).agg(n=("code", "count"), share_pct=("code", lambda s: len(s)/len(le)*100), start_pbr=("pbr0", "mean"), end_pbr=("pbr1", "mean"), mean_ret=("ret_25y", "mean"), med_ret=("ret_25y", "median")).round(2).to_string(index=False))
