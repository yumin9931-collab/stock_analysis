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
    opm_m = next((x for x in fin["m"].unique() if "영업이익률" in x), None)
    if opm_m:
        w = fin[(fin["m"] == opm_m) & (fin["n_slot"] == 10)].pivot(index=["code", "date"], columns="slot", values="v").reset_index().sort_values(["code", "date"])
        w = w[(w[8] > -200) & (w[8] < 200)]
        opm_s = w.groupby("code", as_index=False).agg(opm_start=(8, "first"), opm_end=(8, "last"), opm_mean=(8, "mean"))
    else:
        op = fin[(fin["m"] == "영업이익") & (fin["n_slot"] == 10) & (fin["slot"] == 8)][["code", "date", "v"]].rename(columns={"v": "op"})
        rv = fin[(fin["m"] == "매출액") & (fin["n_slot"] == 10) & (fin["slot"] == 8)][["code", "date", "v"]].rename(columns={"v": "rev"})
        m = op.merge(rv, on=["code", "date"]).query("rev > 0").copy()
        m["opm"] = m["op"] / m["rev"] * 100.0
        opm_s = m[(m["opm"] > -200) & (m["opm"] < 200)].sort_values(["code", "date"]).groupby("code", as_index=False).agg(opm_start=("opm", "first"), opm_end=("opm", "last"), opm_mean=("opm", "mean"))
    opm_s["opm_chg"] = opm_s["opm_end"] - opm_s["opm_start"]
    r25 = sec_px.sort_values(["code", "date"]).groupby("code", as_index=False).agg(name=("name", "last"), c0=("close", "first"), c1=("close", "last"), n=("close", "count")).query("n >= 120")
    r25["ret_25y"] = (r25["c1"] / r25["c0"] - 1.0) * 100.0
    df = opm_s.merge(r25[["code", "name", "ret_25y"]], on="code")

    r_lvl, p_lvl = corr_p(df["opm_start"], df["ret_25y"])
    rho_lvl, sp_lvl = corr_p(df["opm_start"], df["ret_25y"], rank=True)
    r_chg, p_chg = corr_p(df["opm_chg"], df["ret_25y"])
    rho_chg, sp_chg = corr_p(df["opm_chg"], df["ret_25y"], rank=True)

    print(f"=== [Q1] {TARGET_SECTOR} 영업이익률(OPM)과 주가 수익률 (n={len(df)}) ===")
    print(f"1) 초기 높은 OPM vs 수익률: Pearson r={r_lvl:.3f} (p={p_lvl:.4f}) | Spearman rho={rho_lvl:.3f} (p={sp_lvl:.4f})")
    print(f"2) OPM 상승폭(%p) vs 수익률: Pearson r={r_chg:.3f} (p={p_chg:.4f}) | Spearman rho={rho_chg:.3f} (p={sp_chg:.4f})")

    df["high_init"] = np.where(df["opm_start"] >= df["opm_start"].median(), "High Init OPM", "Low Init OPM")
    df["up_opm"] = np.where(df["opm_chg"] > 0, "OPM Up (+)", "OPM Down (-)")
    print("\n[초기 OPM 수준 vs OPM 상승 여부 2x2 수익률 비교]")
    print(df.groupby(["high_init", "up_opm"], as_index=False).agg(n=("code", "count"), mean_ret=("ret_25y", "mean"), med_ret=("ret_25y", "median")).round(2).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    axes[0].scatter(df["opm_start"], df["ret_25y"], alpha=0.75, color="#4c72b0")
    axes[0].set_title(f"Initial OPM vs Return (rho={rho_lvl:.2f}, p={sp_lvl:.3f})")
    axes[0].set_xlabel("Initial OPM (%)"); axes[0].set_ylabel("2.5Y Return (%)"); axes[0].grid(True, alpha=0.3)
    axes[1].scatter(df["opm_chg"], df["ret_25y"], alpha=0.75, color="#dd8452")
    axes[1].axvline(0, color="gray", ls=":"); axes[1].axhline(0, color="gray", ls=":")
    axes[1].set_title(f"OPM Change vs Return (rho={rho_chg:.2f}, p={sp_chg:.3f})")
    axes[1].set_xlabel("OPM Change (%p)"); axes[1].grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT_DIR / "q1_opm.png", dpi=200)
